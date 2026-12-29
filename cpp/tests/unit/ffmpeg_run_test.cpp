// Scoring decisions and FFmpeg's commands and logs, without decoding a video.
#include "vml/ffmpeg_run.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <exception>
#include <filesystem>
#include <map>
#include <new>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "ffmpeg_run_parts.h"
#include "reference.h"
#include "test_data.h"
#include "test_scopes.h"
#include "vml/crop_detect.h"
#include "vml/ffprobe.h"
#include "vml/gpu_cpu_metrics.h"
#include "vml/gpu_decoders.h"
#include "vml/gpu_frames.h"
#include "vml/gpu_vmaf.h"
#include "vml/metric_places.h"
#include "vml/pair_job.h"
#include "vml/platform/system.h"
#include "vml/run_json.h"
#include "vml/size_changes.h"
#include "watched_ffmpeg.h"

namespace vml {
namespace {

using Json = nlohmann::json;
using Command = std::vector<std::string>;
using run_parts::ParsedScores;

VideoInfo video(const char* name, int width, int height, double fps = 24, std::string format = "yuv420p") {
    auto info = test::video(width, height, std::filesystem::path("/") / name);
    info.fps = fps;
    info.pix_fmt = format;
    info.duration = 10;
    info.codec_name = "hevc";
    return info;
}

class ScorePass : public ::testing::Test {
protected:
    // No packet timestamp probe or picture feeder. Interrupt each attempt before decoding starts.
    const test::ScopedVariable feed{"VML_FEED", ""}, filters{"VML_CPU_METRICS", "ffmpeg"};
    VideoInfo input = video("input.hevc", 256, 144);
    const RunEnvironment environment{};
    const std::optional<CropBox> crop;
    const HardwareDecoding decoding{};
    const CancelToken cancel;
    run_parts::RunFrames run{environment, input, input, crop, crop, input.width, input.height, 8, 240,
                             decoding, cancel, EnginePlace{}};
    std::vector<Restart> events;
    std::exception_ptr first_error = std::make_exception_ptr(MemoryShort({false, "test shortage"}));
    const StatusCallback interrupt = [this](const RunStatus& report) {
        if (report.restart != Restart::none || report.decoding) events.push_back(report.restart);
        if (!report.decoding) return;
        if (events.size() == 1) std::rethrow_exception(first_error);
        throw Cancelled();
    };

    void SetUp() override { input.timed_raw = true; }
};

TEST_F(ScorePass, ChildCancellationSuppressesLateProgressAndConvertsToGpuShortage) {
    std::vector<long long> progress;
    std::vector<Restart> notifications;
    int probes = 0;
    auto memory = [&] {
        ++probes;
        return GpuMemory{7, 8, 1};
    };
    auto score = [&](const run_parts::RunFrames& active, const ProgressCallback& report) {
        report(1, 8);
        EXPECT_FALSE(active.cancel.cancelled());
        report(2, 8);
        EXPECT_TRUE(active.cancel.cancelled_itself());
        report(3, 8);
        active.cancel.throw_if_cancelled();
        return ParsedScores{};
    };
    try {
        score_watched(run, {"vmaf", "psnr"}, memory, [&](auto done, auto) { progress.push_back(done); },
                      [&](const RunStatus& event) { notifications.push_back(event.restart); }, score);
        FAIL() << "child cancellation was swallowed";
    } catch (const MemoryShort& error) {
        EXPECT_TRUE(error.gpu());
    }
    EXPECT_EQ(probes, 1);
    EXPECT_EQ(progress, std::vector<long long>{1});
    EXPECT_EQ(notifications, std::vector<Restart>{Restart::low_memory});
    EXPECT_FALSE(cancel.cancelled());
}

TEST_F(ScorePass, QueryFailureDoesNotDiscardScoresOrCancelTheParent) {
    int reads = 0;
    auto memory = [&]() -> std::optional<GpuMemory> {
        ++reads;
        throw std::runtime_error("counter gone");
    };
    std::vector<long long> progress;
    auto score = [](const run_parts::RunFrames& active, const ProgressCallback& report) {
        report(1, 8);
        report(8, 8);
        active.cancel.throw_if_cancelled();
        ParsedScores out;
        out.frame = {0, 7};
        return out;
    };
    auto record = [&](auto done, auto) { progress.push_back(done); };
    EXPECT_EQ(score_watched(run, {"vmaf", "psnr"}, memory, record, {}, score).frame, (std::vector<int>{0, 7}));
    EXPECT_EQ(reads, 1);
    EXPECT_EQ(score_watched(run, {"vmaf"}, memory, record, {}, score).frame, (std::vector<int>{0, 7}));
    EXPECT_EQ(reads, 1);
    EXPECT_EQ(progress, (std::vector<long long>{1, 8, 1, 8}));
}

TEST_F(ScorePass, SplitOnlyRecoverableErrorsAndPreserveMoreSpecificFailures) {
    const auto fail = [&](auto error) {
        score_watched(run, {"vmaf", "psnr"}, {}, {}, {}, [&](const auto&, const auto&) -> ParsedScores { throw error; });
    };
    try {
        fail(std::bad_alloc{});
        FAIL();
    } catch (const MemoryShort& error) {
        EXPECT_FALSE(error.gpu());
    }
    EXPECT_THROW(fail(std::runtime_error("out of GPU memory")), MemoryShort);
    EXPECT_THROW(fail(GpuMetricsFailed("out of GPU memory")), GpuMetricsFailed);
    EXPECT_THROW(fail(GpuDecodingWrong("out of GPU memory")), GpuDecodingWrong);
    EXPECT_THROW(fail(std::logic_error("shape mismatch")), std::logic_error);
    auto parent = cancel;
    parent.cancel();
    EXPECT_THROW(fail(std::bad_alloc{}), std::bad_alloc);
}

TEST_F(ScorePass, ShortMemorySplitsOnceAndCancellationStopsThePrimaryRetry) {
    run_parts::SideWish side{{"3ssim"}, {}};
    run.structural = &side;
    GpuPlan plan;
    plan.backend = PlanRoute::cpu;
    plan.models.emplace_back("psnr", "psnr");
    plan.structural.push_back({side.keys, false});
    EXPECT_THROW(run_parts::score_pass(run, VmafOptions{}, plan, {}, interrupt), Cancelled);
    EXPECT_EQ(events, (std::vector{Restart::none, Restart::low_memory, Restart::none}));
    EXPECT_TRUE(side.refused());
}

TEST_F(ScorePass, CancellationStopsTheFirstHalfAfterAMemorySplit) {
    auto options = options_for_metrics({}, {"psnr", "ssim"});
    options.devices.set_all(MetricDevice::cpu);
    for (const auto& error : {first_error, std::make_exception_ptr(std::bad_alloc{})}) {
        events.clear();
        first_error = error;
        EXPECT_THROW(run_parts::score_fitting(run, options, "", {}, interrupt), Cancelled);
        EXPECT_EQ(events, (std::vector{Restart::none, Restart::low_memory, Restart::none}));
    }
}

TEST_F(ScorePass, GpuFailureMovesOnlyCambiToCpuAndCancellationStopsTheRetry) {
    const test::ScopedVariable in_app{"VML_CPU_METRICS", ""};
    if (!cpu_metrics_in_app()) {
        GTEST_SKIP() << "No bundled libvmaf on this system";
    }
    run.engine = EnginePlace{true, 0};
    auto options = options_for_metrics({}, {"psnr", "cambi"});
    options.devices.set("psnr", MetricDevice::cpu);
    options.devices.set("cambi", MetricDevice::gpu);
    first_error = std::make_exception_ptr(GpuMetricsFailed("CAMBI failed"));
    const auto stop = [&](const RunStatus& report) {
        if (report.restart == Restart::gpu_error) {
            EXPECT_EQ(report.to_cpu, std::vector<std::string>{"cambi"});
        }
        interrupt(report);
    };
    EXPECT_THROW(run_parts::score_fitting(run, options, "", {}, stop), Cancelled);
    EXPECT_EQ(events, (std::vector{Restart::none, Restart::gpu_error, Restart::none}));
}

TEST_F(ScorePass, GpuSpillCancelsOnlyThePassAndStopsProgress) {
    std::vector<long long> reported;
    const auto keep = [&](long long done, long long) { reported.push_back(done); };
    const auto spill = [] { return GpuMemory{.used = 1, .budget = 2, .spilled = 1}; };
    const auto score = [](const run_parts::RunFrames& pass, const ProgressCallback& progress) {
        for (int done : {1, 2, 3}) progress(done, 3);
        pass.cancel.throw_if_cancelled();
        return ParsedScores{};
    };
    try {
        run_parts::score_watched(run, {"vmaf", "psnr"}, spill, keep, interrupt, score);
        FAIL() << "The pass continued after spilling GPU memory";
    } catch (const MemoryShort& shortage) {
        EXPECT_TRUE(shortage.gpu());
    }
    EXPECT_FALSE(cancel.cancelled());
    EXPECT_EQ(events, std::vector{Restart::low_memory});
    EXPECT_EQ(reported, std::vector<long long>{1});
}

TEST_F(ScorePass, HdrFailureKeepsTheV1RefusalButCancellationStopsTheRun) {
    auto options = options_for_metrics({}, {"vmaf_v1", "vmaf_hdr"});
    options.devices.set_all(MetricDevice::cpu);
    options.gpu_decode = false;
    options.crop_mode = CropMode::none;
    first_error = std::make_exception_ptr(VmafRunError("test failure"));
    const auto compare = [&](const char* transfer) {
        input.color_transfer = transfer;
        const auto result = run_vmaf(environment, input, input, options, {}, interrupt, cancel);
        EXPECT_TRUE(result.metric_results.empty());
        EXPECT_TRUE(result.model_hdr.empty() && !result.model_choice_hdr);
        EXPECT_EQ(result.metric_failures.size(), 2u);
        EXPECT_NE(result.metric_failures.at("vmaf_v1").find("256x144"), std::string::npos);
        return result.metric_failures.at("vmaf_hdr");
    };
    EXPECT_NE(compare("bt709").find("bt709"), std::string::npos);
    EXPECT_TRUE(events.empty());
    EXPECT_EQ(compare("smpte2084"), "HDR VMAF failed: test failure");
    EXPECT_THROW(compare("smpte2084"), Cancelled);
    EXPECT_EQ(events, (std::vector{Restart::none, Restart::none}));
}

TEST(FfmpegRun, TenBitFallbackKeepsPsnrAndReportsEveryRefusal) {
    int calls = 0;
    const auto score = [&](const VmafOptions& remaining) {
        ++calls;
        EXPECT_EQ(remaining.requested_metrics(), std::vector<std::string>{"psnr"});
        return ParsedScores{{0}, {0}, {{"psnr", {42.5f}}}, {"psnr"}, {}, {}, {}};
    };
    auto options = options_for_metrics({}, {"xpsnr", "psnr_yuv", "psnr"});
    const auto scores = run_parts::without_app_only(options, 10, score);
    EXPECT_EQ(scores.frame, std::vector{0});
    EXPECT_EQ(scores.metrics.at("psnr"), std::vector{42.5f});
    EXPECT_EQ(scores.failed.size(), 2u);
    EXPECT_NE(scores.failed.at("xpsnr").find("more than 8 bits"), std::string::npos);
    EXPECT_NE(scores.failed.at("psnr_yuv").find("6:1:1"), std::string::npos);
    options.switches.set("psnr", false);
    EXPECT_THROW(run_parts::without_app_only(options, 10, score), run_parts::AppOnlyUnavailable);
    EXPECT_EQ(calls, 1);
}

TEST(FfmpegRun, TrimsBothPrecisionsAndCountsTheLongestScoredSpan) {
    run_parts::RunScores scores;
    scores.cpu_keys = {"psnr", "ssim", "vmaf_yuv_u"};
    scores.parts.resize(2);
    const auto span = [&](int estimate) {
        ComparisonResult result;
        result.compared_frame_count = estimate;
        run_parts::count_scored_frames(result, scores.parts, 3);
        return result.compared_frame_count;
    };
    EXPECT_EQ(span(8), 8);
    auto& sampled = scores.parts.back();
    sampled.frame = {30};
    EXPECT_EQ(span(8), 3);
    const FrameRange range{30, 39, 27, 40};
    const PairScores pairs{{0, 3, 6, 9, 12}, {{"psnr", {20, 31.1, 32.2, 33.3, 40}}}, {"psnr"},
                           {{"psnr", {20, 31.101, 32.202, 33.303, 40}}}};
    auto options = options_for_metrics({}, {"psnr"});
    sampled = run_parts::gpu_scores(pairs, 24, options, range);
    EXPECT_EQ(sampled.frame, (std::vector{30, 33, 36}));
    EXPECT_EQ(sampled.time, (std::vector{1.25, 1.375, 1.5}));
    EXPECT_EQ(sampled.metrics.at("psnr"), (std::vector{31.1f, 32.2f, 33.3f}));
    EXPECT_EQ(sampled.exact.at("psnr"), (std::vector{31.101, 32.202, 33.303}));
    options.switches.set("ssim", true);
    EXPECT_THROW(run_parts::gpu_scores(pairs, 24, options, range), VmafRunError);
    EXPECT_EQ(span(1), 7);
    EXPECT_EQ(span(8), 8);
    EXPECT_EQ(span(20), 9);
    scores.parts.front().frame = {30, 31, 32, 33, 34, 35, 36, 37, 38, 39};
    EXPECT_EQ(span(20), 10);
    scores.parts.front().features_on_gpu = {"vmaf_yuv_u", "vmaf_hdr"};
    run_parts::file_gpu_metrics(scores);
    EXPECT_EQ(scores.cpu_keys, decltype(scores.cpu_keys){"ssim"});
    EXPECT_EQ(scores.gpu_keys, (decltype(scores.gpu_keys){"psnr", "vmaf_yuv_u"}));

    // Repeated keys append in arrival order. Missing values follow the last available sample.
    const PairScores sparse{{0, 9, 12, 3, 9}, {{"psnr", {10, 21}}, {"psnr", {30, 41}}},
                            {"psnr"}, {{"psnr", {11, 22.125}}}};
    options.switches.set("ssim", false);
    auto trimmed = run_parts::gpu_scores(sparse, 24, options, range);
    EXPECT_EQ(trimmed.frame, (std::vector{36, 30, 36}));
    EXPECT_EQ(trimmed.time, (std::vector{1.5, 1.25, 1.5}));
    const auto& rounded = trimmed.metrics.at("psnr");
    const auto& exact = trimmed.exact.at("psnr");
    ASSERT_EQ(rounded.size(), 3u);
    ASSERT_EQ(exact.size(), 3u);
    EXPECT_EQ(rounded[0], 21.f);
    EXPECT_EQ(rounded[1], 41.f);
    EXPECT_TRUE(std::isnan(rounded[2]));
    EXPECT_EQ(exact[0], 22.125);
    EXPECT_TRUE(std::isnan(exact[1]));
    EXPECT_TRUE(std::isnan(exact[2]));
    trimmed.failed["ssim"] = "unavailable";
    run_parts::keep_range(trimmed, FrameRange{37, 39, 0, 40}, 24);
    EXPECT_TRUE(trimmed.frame.empty());
    EXPECT_TRUE(trimmed.time.empty());
    EXPECT_TRUE(trimmed.metrics.empty());
    EXPECT_TRUE(trimmed.exact.empty());
    EXPECT_TRUE(trimmed.failed.empty());
    EXPECT_EQ(trimmed.order, std::vector<std::string>{"psnr"});
    EXPECT_EQ(trimmed.features_on_gpu, sparse.features_on_gpu);
}

const Json& runs() {
    static const auto reference = test::load_reference("runs.json");
    return reference;
}

const VideoInfo uhd = video("source.mp4", 3840, 2160, 120, "yuv420p10le");

void check_commands(const Json& item) {
    static const std::map<std::string, int> widths{{"1080p", 1920}, {"720p", 1280}, {"480p", 854}};
    static const std::map<std::string, HardwareDecoding> plans{
        {"software", {}}, {"cuda", {"cuda", "cuda"}}, {"cuda source", {"cuda", {}}},
        {"qsv", {"qsv", "qsv"}}, {"d3d11va test", {{}, "d3d11va"}}};
    static const std::map<std::string, std::vector<std::string>> choices{
        {"vmaf", {"vmaf"}}, {"vmaf, neg", {"vmaf", "vmaf_neg"}}, {"vmaf, v1", {"vmaf", "vmaf_v1"}},
        {"vmaf, psnr, ssim", {"vmaf", "psnr", "ssim"}}, {"vmaf, xpsnr", {"vmaf", "xpsnr"}},
        {"all", {"vmaf", "vmaf_neg", "psnr", "ssim", "xpsnr"}}, {"psnr, xpsnr", {"psnr", "xpsnr"}},
        {"xpsnr", {"xpsnr"}}, {"neg alone", {"vmaf_neg"}}};
    static const std::map<std::string, int> threads{
        {"plain", 12}, {"limit", 24}, {"subsample, lanczos, upscale", 8}, {"auto threads", 0}};
    const auto source = item.at("pair") == "4k against 1080p" ? uhd : video("source.mkv", 1920, 1080, 24000.0 / 1001);
    const auto test = video("test.mkv", 1920, 1080, source.fps, "yuv420p10le");
    const auto& plan = plans.at(item.at("plan").get<std::string>());
    const CropPair bars{CropBox{3840, 1608, 0, 276}, CropBox{1920, 804, 0, 138}};
    const auto [crop, test_crop] = item.at("crop") == "letterbox" ? bars : CropPair{};
    auto options = options_for_metrics({}, choices.at(item.value("choice", std::string("vmaf, neg"))));
    const auto& setting = item.at("setting");
    options.n_threads = threads.at(setting.get<std::string>());
    if (setting == "limit") options.range_end = 1;
    if (setting == "subsample, lanczos, upscale") {
        options.n_subsample = 3;
        options.scale_algorithm = "lanczos";
        options.scale_direction = ScaleDirection::distorted_to_source;
    }
    const auto normalize = [&](Command& args) {
        std::ranges::replace(args, platform::path_text(std::filesystem::absolute(source.path)), "<source>");
        std::ranges::replace(args, platform::path_text(std::filesystem::absolute(test.path)), "<test>");
    };
    if (item.contains("commands")) {
        const auto graphs = build_stream_graphs(source, test, options, crop, test_crop, plan);
        auto commands = build_stream_commands("<ffmpeg>", test.path, source.path, graphs, plan,
                                              gpu_output_args("<test pipe>", "<source pipe>"));
        for (auto& command : commands) normalize(command);
        EXPECT_EQ(commands, item.at("commands").get<std::vector<Command>>());
        return;
    }
    if (options.switches.on("vmaf_v1")) options.model_v1 = "path=models/vmaf_v1.0.16_3d0h.json";
    std::optional<std::string> log;
    if (options.switches.on("xpsnr")) log = "xpsnr_log.txt";
    const auto model = item.at("model").get<std::string>();
    const auto cores = item.at("cores").get<unsigned>();
    Command command;
    if (item.contains("target")) {
        const auto target = item.at("target").get<std::string>();
        options.resample_test = ResampleTarget{widths.at(target), target, options.scale_algorithm};
        const auto graph = build_resample_filtergraph(source, options, crop, plan.source, "vmaf_log.json", model,
                                                      log, cores);
        command = build_resample_command("<ffmpeg>", source.path, graph, plan.source);
    } else {
        const auto graph = build_filtergraph(source, test, options, crop, test_crop, plan, "vmaf_log.json", model,
                                             log, cores);
        command = build_ffmpeg_command("<ffmpeg>", test.path, source.path, graph, plan);
    }
    normalize(command);
    EXPECT_EQ(command, item.at("command").get<Command>());
}

// These snapshots exercise the command builder directly. The scoring path filters out
// 10-bit XPSNR before reaching it (TenBitFallbackKeepsPsnrAndReportsEveryRefusal).
TEST(FfmpegRun, BuildsTheReferencePairCommands) {
    const test::ScopedVariable gpu{"VML_GPU", ""};
    test::check_rows(runs(), "commands", 540, check_commands);
}

TEST(FfmpegRun, BuildsTheReferenceGpuAndResampleCommands) {
    const test::ScopedVariable gpu{"VML_GPU", ""};
    test::check_rows(runs(), "resample_commands", 324, check_commands);
    test::check_rows(runs(), "gpu_commands", 45, check_commands);
}

TEST(FfmpegRun, ReadsLibvmafsLogAsThePythonAppDoes) {
    const test::Folder files;
    const double fps = test::reference_number(runs().at("log_fps"));
    test::check_rows(runs(), "logs", 10, [&](const nlohmann::json& item) {
        std::optional<std::filesystem::path> extra;
        if (const auto& text = item.at("xpsnr_log"); !text.is_null())
            extra = files.write("xpsnr.txt", text.get<std::string>());
        const auto log = files.write("log.json", item.at("log").get<std::string>());
        const auto scores = run_parts::parse_log(log, fps, extra);
        EXPECT_EQ(scores.frame, item.at("frames").get<std::vector<int>>());
        EXPECT_EQ(scores.time, test::reference_numbers(item.at("times")));
        ASSERT_EQ(scores.metrics.size(), item.at("metrics").size());
        for (const auto& [key, values] : item.at("metrics").items()) {
            const auto expected = test::reference_numbers(values);
            EXPECT_TRUE(std::ranges::equal(expected, scores.metrics.at(key), test::same_number)) << key;
        }
    });
}

TEST(FfmpegRun, MotionMetricsDecodeExtraFramesOnBothSidesOfARange) {
    const auto test = video("test.mkv", 1920, 1080, 120, "yuv420p10le");
    VmafOptions options;
    options.set_compared_range({5, 6, RangeUnit::seconds});
    const auto graph = build_filtergraph(uhd, test, options, {}, {}, {}, "log.json", options.model, {}, 12);
    for (const std::string side : {"[0:V:0]", "[1:V:0]"})
        EXPECT_NE(graph.find(side + "trim=start_frame=480:end_frame=721,"), std::string::npos) << graph;
    EXPECT_EQ(std::ranges::count(build_ffmpeg_command("ffmpeg", test.path, uhd.path, graph, {}), "-t"), 0);
    EXPECT_EQ(run_range(options_for_metrics(options, {"vmaf_yuv_u", "vmaf_yuv_v"}), uhd),
              (FrameRange{600, 720, 480, 721}));
    EXPECT_EQ(run_range(options_for_metrics(options, {"cambi"}), uhd), (FrameRange{600, 720, 600, 720}));
}

TEST(FfmpegRun, ChildScalesOnlyTheResolutionTestPictureDownAndBackBeforeNumbering) {
    DirectMetricRequest child;
    child.source = child.distorted = uhd;
    EXPECT_FALSE(options_from(options_json(child.options)).resample_test);
    child.options.resample_test = ResampleTarget{1920, "1080p", "lanczos"};
    child.options = options_from(options_json(child.options));
    ASSERT_EQ(child.options.resample_test, (ResampleTarget{1920, "1080p", "lanczos"}));
    const auto test = video_from(video_json(with_resample_test_video(child, {}).distorted));
    const auto [scaled, source] = build_stream_graphs(uhd, test, child.options, {}, {}, {});
    const auto down = scaled.find("scale=1920:1080:flags="), up = scaled.find("scale=3840:2160:flags=");
    EXPECT_LT(scaled.find("format="), down);
    EXPECT_LT(down, up);
    EXPECT_LT(up, scaled.find("settb="));
    EXPECT_NE(scaled.find("settb="), std::string::npos);
    EXPECT_EQ(source.find("scale="), std::string::npos);
}

TEST(FfmpegRun, VideoToolboxDownloadsOnceForMultipleGraphs) {
    for (bool xpsnr : {false, true}) {
        const HardwareDecoding mac{"videotoolbox", "videotoolbox"};
        VmafOptions options;
        options.switches.set("xpsnr", xpsnr);
        const auto graph = build_filtergraph(uhd, uhd, options, {}, {}, mac, "log.json", options.model, "x.txt", 1);
        const auto args = build_ffmpeg_command("ffmpeg", "/test.mp4", "/ref.mp4", graph, mac);
        EXPECT_EQ(std::ranges::count(args, "-filter_complex"), xpsnr ? 2 : 0);
        EXPECT_EQ(std::ranges::count(args, "-hwaccel_output_format"), xpsnr ? 0 : 2);
        EXPECT_EQ(std::ranges::count(args, xpsnr ? "videotoolbox" : "videotoolbox_vld"), 2);
    }
}

TEST(FfmpegRun, UsesTheContainerOriginAndLastPacketToTellGapsFromTruncation) {
    EXPECT_EQ(latest_packet_end("299.875,0.041667\n299.958,0.041667\nN/A,0.041667\n299.916,0.041667\n"),
              299.958 + 0.041667);
    EXPECT_FALSE(latest_packet_end(""));
    EXPECT_TRUE(runs_to_its_length(299.6, 300, 24));
    EXPECT_TRUE(runs_to_its_length(299, 300, 1));
    EXPECT_FALSE(runs_to_its_length(std::nullopt, 300, 24));
    EXPECT_FALSE(runs_to_its_length(300, 0, 24));
    VideoInfo info;
    info.format_name = "mov,mp4,m4a,3gp,3g2,mj2";
    info.duration = 20;
    ASSERT_EQ(length_counts_from(info, 5), 5.0);
    EXPECT_FALSE(runs_to_its_length(22.2, length_counts_from(info, 5).value() + info.length_seconds(), 24));
    EXPECT_FALSE(length_counts_from(info, std::nullopt));
    info.format_name = "matroska,webm";
    info.lead_in = 0.125;
    EXPECT_EQ(length_counts_from(info, 0.125), 0.125);
    EXPECT_EQ(length_counts_from(info, std::nullopt).value() + info.length_seconds(), 20.0);
}

TEST(FfmpegRun, MissingPicturesOverrideTheEndProbeButUnknownCountsAllowGaps) {
    const auto reason = [](std::optional<long long> frames, std::optional<bool> end, bool whole = true) {
        ShortRunChecks checks{[=](bool) { return frames; }, [=](bool) { return end; }};
        return short_run_reason(240, 187, 0, 24, 1, {}, whole, true, checks).value_or("");
    };
    for (auto end : {std::optional(true), std::optional(false), std::optional<bool>()})
        EXPECT_NE(reason(240, end).find("frames the videos hold"), std::string::npos);
    EXPECT_TRUE(reason({}, true).empty());
    EXPECT_TRUE(reason({}, {}).empty());
    EXPECT_NE(reason({}, false).find("cut short"), std::string::npos);
    EXPECT_NE(reason(240, true, false).find("cut short"), std::string::npos);
    EXPECT_FALSE(short_comparison(1000, 990, 0, 24, 1));
    EXPECT_NE(short_comparison(1000, 500, 0, 24, 1).value().find("ends after 0:00:20.8,"), std::string::npos);
    EXPECT_NE(short_comparison(1000, 500, 1440, 24, 1).value().find("ends after 0:01:20.8,"), std::string::npos);
    EXPECT_FALSE(short_run_reason(240, 240, 0, 24, 1, {}, true, true, {}));
    EXPECT_FALSE(short_of_its_frames(200, 0, 24, 1, {}, 200, 240, true));
    EXPECT_FALSE(short_of_its_frames(187, 0, 24, 1, {}, {}, 240, true));
    EXPECT_FALSE(short_of_its_frames(187, 0, 24, 1, {}, 240, {}, true));
    EXPECT_TRUE(short_of_its_frames(187, 0, 24, 1, {}, 240, {}, false));
    EXPECT_FALSE(short_of_its_frames(200, 0, 24, 50, {}, 240, 240, true));
}

TEST(FfmpegRun, CountsTheCommonTailAfterALead) {
    auto source = video("source", 640, 360), cut = source;
    cut.duration = 9;
    VmafOptions options;
    EXPECT_TRUE(compares_to_the_end(options, source, cut));
    options.leads.source = 20;
    EXPECT_TRUE(compares_to_the_end(options, source, cut));
    options.set_compared_range({20, 236, RangeUnit::frames});
    EXPECT_TRUE(compares_to_the_end(options, source, cut));
    options.range_end = 200;
    EXPECT_FALSE(compares_to_the_end(options, source, cut));
    EXPECT_FALSE(short_of_its_frames(180, 20, 24, 1, options.leads, 200, 180, true));
    EXPECT_TRUE(short_of_its_frames(150, 20, 24, 1, options.leads, 200, 180, true));
}

TEST(FfmpegRun, OnlyRetriesWriteFailuresAtTheOutput) {
    const std::string mux = "Error submitting a packet to the muxer: Invalid argument\nError muxing a packet\n";
    EXPECT_FALSE(refused_frame_write(-22, mux));
    EXPECT_FALSE(refused_frame_write(-22, "[Parsed_scale_0] Impossible to convert between the formats"));
    for (const auto* message : {"Error writing trailer: Invalid argument", "Error closing file: Invalid argument"}) {
        EXPECT_TRUE(refused_frame_write(-22, mux + message));
        EXPECT_FALSE(refused_frame_write(1, mux + message));
        EXPECT_FALSE(refused_frame_write(static_cast<int>(0xC0000005), mux + message));
    }
    EXPECT_TRUE(refused_frame_write(201, "Error submitting a packet to the muxer: No buffer space available"));
    EXPECT_FALSE(refused_frame_write(201, "Error during demuxing: No buffer space available"));
}

TEST(SizeChanges, OnlyAChangedPictureSizeScalesToTheSourceInThisAndLaterRuns) {
    const test::Folder folder;
    auto source = test::video(1280, 720, folder / "source.mkv");
    FilterRebuild depth;
    depth.note("[info] Reconfiguring filter graph because hwaccel changed");
    ASSERT_EQ(depth.size(), same_size);
    for (const auto& size : {same_size, std::pair(640, 360), std::pair(320, 180)}) {
        const bool changed = size.first == 320;
        const auto original = test::video(640, 360, folder / (std::to_string(size.first) + "_change.ts"));
        auto current = original;
        SizeChangeMarks marks(source, current);
        EXPECT_EQ(marks.after(VideoSizeChanged(current.path, size), "bicubic"),
                  changed ? "a video's picture size changes partway" : "a video's format changes partway");
        EXPECT_EQ(software_decoding_rule(current, true),
                  changed ? "its picture size changes partway through"
                          : "its format changes partway through, such as its bit depth or color tags");
        EXPECT_EQ(current.scaled_to, changed ? std::pair(1280, 720) : std::pair(640, 360));
        EXPECT_EQ(current.keeps_its_size, !changed);
        marks.finished();
        auto later = original;
        mark_size_changes(source, later);
        EXPECT_EQ(later, current);
    }
    auto coded = test::video(640, 360, "coded_smaller.mkv");
    coded.coded_at_another_size = true;
    mark_size_changes(source, coded);
    EXPECT_EQ(coded.scaled_to, std::pair(1280, 720));
    EXPECT_EQ(what_changes(coded), "its pictures are not of the size its header says");
}

TEST(SizeChanges, MarksBothDecodersWhenComparingAVideoToItself) {
    auto source = test::video(640, 360, "grows_against_itself.266"), test = source;
    SizeChangeMarks marks(source, test);
    const VideoSizeChanged changed(source.path, std::pair(1280, 720));
    EXPECT_TRUE(marks.after(changed, "bicubic") && test.scaled_to);
    EXPECT_TRUE(marks.after(changed, "bicubic") && source.scaled_to);
    EXPECT_FALSE(marks.after(changed, "bicubic"));
}

TEST(SizeChanges, ReadsRebuiltDimensionsAndKeepsOnlyErrorDiagnostics) {
    const std::string line = "[info] Reconfiguring filter graph because video parameters changed to yuv420p(tv), ";
    EXPECT_FALSE(filters_rebuilt("[info] Stream mapping:"));
    EXPECT_EQ(rebuilt_size(line + "640x360, unspecified alpha\nother, 2x2,\n"), std::pair(640, 360));
    EXPECT_FALSE(rebuilt_size("other, 2x2,\n"));
    EXPECT_EQ(error_lines_of("before\n[info] input\ncontinued\n[in#0 @ 000002755dd61c00] [error] missing\n"
                             "[warning] ignore\n[error] bad file\n[fatal] failed\ncontinued\n[info] frame=1\n"),
              "before\n[in#0] missing\nbad file\nfailed\ncontinued\n");
}

TEST(WatchedFfmpeg, IsEndedByTheRunsCancelOnlyWhereAttachedToIt) {
    // Each writer produces more than a pipe can hold. Cancel before either pipe drains.
    std::vector<char> bytes(1024 * 1024);
    const Command writer{VML_TEST_CHILD, "data", std::to_string(bytes.size())};
    CancelToken cancel;
    WatchedFfmpeg attached(writer, {}, &cancel);
    WatchedFfmpeg apart(writer, {}, nullptr);
    ASSERT_EQ(attached.process().read(bytes.data(), 1), 1u);
    cancel.cancel();
    EXPECT_LT(attached.process().read_full(bytes.data(), bytes.size()), bytes.size() - 1);
    EXPECT_NE(attached.process().wait(), 0);
    EXPECT_EQ(apart.process().read_full(bytes.data(), bytes.size()), bytes.size());
    EXPECT_EQ(apart.process().wait(), 0);
}

TEST(FfmpegRun, AChildsProResFailureLeavesTheOtherDecoderActive) {
    const test::DecodingTrusted trusted;
    const HardwareDecoding requested{"d3d11va", "vulkan"};
    const auto next = [&] { return decoding_from(decoding_json(requested)); };
    EXPECT_EQ(next(), requested);
    bool used = false;
    std::pair<long long, long long> progress{};
    const auto count = [&](long long done, long long total) { progress = {done, total}; };
    take_child_report({{"progress", {7, 31}}}, count, {}, used);
    take_child_report({{"status", status_json({"unsupported profile", StatusKind::vulkan_prores_off})}},
                      count, {}, used);
    EXPECT_EQ(progress, std::pair(7LL, 31LL));
    EXPECT_EQ(next(), (HardwareDecoding{"d3d11va", {}}));
    EXPECT_FALSE(gpu_decoding_distrusted());
    EXPECT_FALSE(used);
    EXPECT_EQ(decoding_status("Running FFmpeg", next()).text,
              "Running FFmpeg (GPU decode: source AMD GPU, test CPU)...");
}

TEST(FfmpegRun, TheDecodePlanNamesTheGpusMaker) {
    EXPECT_EQ((HardwareDecoding{"videotoolbox", "cuda"}.describe()), "source Apple GPU, test NVIDIA GPU");
    EXPECT_EQ((HardwareDecoding{{}, "some_hwaccel"}.describe()), "source CPU, test some_hwaccel");
    EXPECT_EQ(HardwareDecoding{}.describe(), "off");
}

RunStatus from_child(const RunStatus& status) { return status_from_json(status_json(status)); }

TEST(FfmpegRun, OnlyTheRetryAddsANoteAndItDistinguishesDecoderFromGpuFallback) {
    const test::DecodingTrusted trusted;
    std::vector<RunStatus> sent;
    const auto keep = [&](const RunStatus& status) { sent.push_back(from_child(status)); };
    distrust_failed_decoder(GpuDecodeFailedError("no timestamp"), keep);
    distrust_failed_decoder(GpuDecodeFailedError("VVdeC failed", std::string(software_decoder), false), keep);
    EXPECT_TRUE(sent.empty());
    EXPECT_FALSE(gpu_decoding_distrusted());
    distrust_failed_decoder(GpuDecodeFailedError("bad packet", "nvidia", true), keep);
    ASSERT_EQ(sent.size(), 1u);
    EXPECT_EQ(sent.front().kind, StatusKind::gpu_decoder_failed);
    EXPECT_EQ(sent.front().text, "bad packet");
    EXPECT_FALSE(note_of(sent.front()));
    ASSERT_EQ(gpu_decoding_distrusted(), "bad packet");
    const auto cpu = from_child(gpu_decoding_off_status(*gpu_decoding_distrusted(), Restart::other_decoder));
    EXPECT_EQ(cpu.kind, StatusKind::gpu_decoding_off);
    EXPECT_EQ(cpu.restart, Restart::other_decoder);
    EXPECT_EQ(note_of(cpu), (FallbackNote{"gpu_fallback", "The GPU's video decoding failed (bad packet); "
                                                         "the videos were decoded on the CPU",
                                          {Backup::cpu_decoding, {}, "bad packet"}}));
    const auto fallback = from_child(other_decoder_status(GpuDecodeFailedError("interlaced", "nvidia", false),
                                                         "through FFmpeg"));
    EXPECT_EQ(note_of(fallback), (FallbackNote{"decoder_fallback", "GPU decoding failed (interlaced); "
                                                                   "decoding through FFmpeg instead",
                                               {Backup::other_decoder, {}, "interlaced"}}));
    EXPECT_EQ(fallback_note_code(StatusKind::gpu_vmaf_failed), "gpu_fallback");
    EXPECT_FALSE(fallback_note_code(StatusKind::step));
    EXPECT_EQ(from_child(gpu_retry_alone_status({"vmaf"}, true)).activity, Activity::waiting);
}

TEST(FfmpegRun, VvdecVulkanTurnedOffInAChildIsOffForTheRun) {
    const test::DecodingTrusted trusted;
    VmafOptions options;
    EXPECT_FALSE(vvdec_wanted(options.gpu_decode, options.vvc_on_gpu));
    options.vvc_on_gpu = true;
    EXPECT_TRUE(vvdec_wanted(options.gpu_decode, options.vvc_on_gpu));
    EXPECT_FALSE(vvdec_wanted(false, options.vvc_on_gpu));
    bool used = false;
    std::vector<StatusKind> sent;
    const auto keep = [&](const RunStatus& status) { sent.push_back(status.kind); };
    const auto report = [&](const RunStatus& status) {
        take_child_report({{"status", status_json(status)}}, {}, keep, used);
    };
    report(vvdec_opening_status());  // Attribute a crash even before a successful open.
    EXPECT_TRUE(used);
    EXPECT_TRUE(child_options(options).vvc_on_gpu);
    report({"device lost", StatusKind::vvdec_off});
    EXPECT_EQ(sent, (std::vector{StatusKind::vvdec_used, StatusKind::vvdec_off}));
    EXPECT_FALSE(fallback_note_code(StatusKind::vvdec_off));
    EXPECT_FALSE(vvdec_wanted(options.gpu_decode, options.vvc_on_gpu));
    EXPECT_FALSE(child_options(options).vvc_on_gpu);
    EXPECT_FALSE(gpu_decoding_distrusted());
    trust_gpu_decoding();
    EXPECT_FALSE(vvdec_turned_off());
}

TEST(FfmpegRun, ForgettingAVideosBlackBarsKeepsTheOthers) {
    const test::Folder folder;
    auto info = test::video(1920, 1080, folder.write("video.mkv", "not a video"));
    info.duration = 10;
    const auto file = std::filesystem::weakly_canonical(std::filesystem::absolute(info.path));
    const Json ours = {{platform::path_text(file), std::filesystem::file_size(file),
                        platform::modified_ns(file).value(), info.duration, 0.12549}, {1920, 800, 0, 140}};
    const Json other = {{"E:\\other.mkv", 10, 20, 30.0, 0.12549}, {1920, 816, 0, 132}};
    const auto store = folder.write("black_bars.json", Json{{"version", 6}, {"boxes", {other, ours}}}.dump());
    struct Restore {
        ~Restore() {
            set_crop_store({});
            forget_crop_answers();
        }
    } const restore;
    forget_crop_answers();
    set_crop_store([store] { return store; });
    forget_crop_answer(info);
    const auto after = platform::read_file(store).value();
    ASSERT_EQ(Json::parse(after).at("boxes"), Json::array({other}));
    forget_crop_answer(info);
    EXPECT_EQ(platform::read_file(store), after);
}

}  // namespace
}  // namespace vml
