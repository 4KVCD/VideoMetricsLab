// Direct scoring plans, result metadata and retries, without opening decoders or scorers.
#include "vml/direct_builtin.h"
#include "vml/structural.h"
#include <array>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <new>
#include <optional>
#include <sstream>
#include <utility>
#include <vector>

#include "reference.h"
#include "test_data.h"
#include "test_scopes.h"
#include "vml/butteraugli.h"
#include "vml/colour.h"
#include "vml/ffmpeg_tools.h"
#include "vml/film_grain_scoring.h"
#include "vml/gpu_decoders.h"
#include "vml/gpu_frames.h"
#include "vml/gpu_share.h"
#include "vml/python_text.h"
#include "vml/jxl_linear.h"
#include "vml/range_seek.h"
#include "vml/score_identity.h"
#include "vml/size_changes.h"
#include "vml/ssimulacra2.h"
#include "vml/vship_run.h"

namespace vml {
namespace {

using Json = nlohmann::json;
using Strings = std::vector<std::string>;

std::string filter_graph(const Strings& args) {
    const auto filter = std::ranges::find(args, "-filter_complex");
    if (args.end() - filter < 2) {
        ADD_FAILURE() << "Missing FFmpeg filter graph";
        return {};
    }
    return filter[1];
}

const Strings both{"ssimulacra2", "butteraugli"};
const Strings with_video_score{"ssimulacra2", "cvvdp"};

VideoInfo video(const char* path, long long seconds = 10) {
    auto info = test::video(1920, 1080, path);
    info.fps = 24;
    info.duration = static_cast<double>(seconds);
    info.nb_frames = seconds * 24;
    info.codec_name = "hevc";
    info.pix_fmt = "yuv420p";
    return info;
}

DirectMetricRequest request_for(long long seconds = 60) {
    DirectMetricRequest request;
    request.source = video("source.mkv", seconds);
    request.distorted = video("test.mkv", seconds);
    request.options.crop_mode = CropMode::none;
    return request;
}

TEST(PerceptualCpu, ReferenceGraphsAndButteraugliNorms) {
    const auto reference = test::load_reference("perceptual_cpu.json");
    const auto input = [](const Json& row) {
        auto info = video("video.mkv");
        info.width = row.at("width");
        info.height = row.at("height");
        info.fps = test::reference_number(row.at("fps"));
        row.at("pix_fmt").get_to(info.pix_fmt);
        row.at("color_range").get_to(info.color_range);
        row.at("color_space").get_to(info.color_space);
        row.at("color_transfer").get_to(info.color_transfer);
        row.at("color_primaries").get_to(info.color_primaries);
        row.at("chroma_location").get_to(info.chroma_location);
        return info;
    };
    test::check_rows(reference, "graphs", 7, [&](const nlohmann::json& row) {
        VmafOptions options;
        options.scale_direction = row.at("to_source").get<bool>() ? ScaleDirection::distorted_to_source
                                                                   : ScaleDirection::source_to_distorted;
        row.at("algorithm").get_to(options.scale_algorithm);
        const auto commands = rgb_stream_commands(
            "ffmpeg", input(row.at("source")), input(row.at("test")), options, test::crop_from(row.at("source_crop")),
            test::crop_from(row.at("test_crop")), row.at("step").get<int>(), "out", "ref");
        ASSERT_EQ(commands.size(), 2u);
        // The frozen reference has two inputs. Each live process has its own input 0 and output [frames].
        const auto graph = row.at("graph").get<std::string>();
        const auto split = graph.find(";[1:");
        ASSERT_NE(split, std::string::npos);
        const auto expected = [](std::string chain) {
            chain.replace(0, 3, "[0:").replace(chain.rfind('['), std::string::npos, "[frames]");
            return chain;
        };
        EXPECT_EQ(filter_graph(commands[0]), expected(graph.substr(0, split)));
        EXPECT_EQ(filter_graph(commands[1]), expected(graph.substr(split + 1)));
    });

    // The reference stores little-endian PFM rows in reverse display order.
    int checked = 0;
    test::check_rows(reference, "norms", 13, [&](const nlohmann::json& row) {
        if (!row.contains("norm")) return;
        const auto hex = row.at("bytes").get<std::string>();
        std::string bytes;
        for (std::size_t i = 0; i < hex.size(); i += 2)
            bytes.push_back(static_cast<char>(std::stoi(hex.substr(i, 2), nullptr, 16)));
        std::istringstream stream(bytes);
        std::string kind;
        std::size_t width, height;
        double scale;
        ASSERT_TRUE(stream >> kind >> width >> height >> scale);
        if (kind != "Pf" || scale >= 0) return;
        stream.ignore(2, '\n');
        std::vector<float> values(width * height);
        for (auto y = height; y > 0; --y)
            ASSERT_TRUE(stream.read(reinterpret_cast<char*>(values.data() + (y - 1) * width),
                                    static_cast<std::streamsize>(width * sizeof(float))));
        EXPECT_TRUE(test::same_number(test::reference_number(row.at("norm")),
                                      butteraugli_norm3_top_row_first(values, width)));
        ++checked;
    });
    EXPECT_EQ(checked, 7);
}

TEST(PerceptualCpu, TakesButteraugli3NormTheSameOnAnEnginesThreads) {
    const auto reading = JxlLinearRgb::make(1, 1, Ssimulacra2::fused_multiply_add());
    ASSERT_TRUE(reading.has_value());
    Butteraugli engine(*reading, *reading, 8, 8, 203.0f, 4);
    const std::pair<std::size_t, std::size_t> sizes[] = {{67, 45}, {256, 256}, {257, 256}, {637, 357}, {1921, 1083}};
    for (const auto& [width, height] : sizes) {
        std::vector<float> map(width * height);
        std::uint32_t state = 1;
        for (float& value : map) {
            state = state * 1664525 + 1013904223;
            value = static_cast<float>(state >> 8) / 1e6f;
        }
        const double one_thread = butteraugli_norm3_top_row_first(map, width);
        EXPECT_EQ(one_thread, butteraugli_norm3_top_row_first(map, width, &engine)) << width << "x" << height;
    }
}

TEST(PerceptualCpu, PipesKeepEachInputsFiltersAndRange) {
    const auto source = video("source.mkv");
    auto distorted = video("test.mkv");
    distorted.width = 1280;
    distorted.height = 720;
    VmafOptions options;
    options.range_end = 48;
    const CropBox crop{1920, 800, 0, 140};
    const auto commands = [&](std::optional<Strings> feed = {}, bool gray = false) {
        return rgb_stream_commands("ffmpeg", source, distorted, options, crop, {}, 2, "out", "ref", feed, {}, gray);
    };
    const auto expected = [](const char* path, const std::string& chain, const char* pipe) {
        return Strings{"ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "level+info", "-nostats", "-y",
                       "-threads", "8", "-noautorotate", "-i", input_path(path), "-filter_complex", chain,
                       "-map", "[frames]", "-fps_mode", "passthrough", "-flush_packets", "1", "-thread_queue_size",
                       "1", "-f", "rawvideo", "-pix_fmt", "rgb48le", pipe};
    };
    // 48 seconds at 24 fps. The cropped reference is scaled to the test before RGB conversion.
    const std::string prefix =
        "[0:V:0]trim=start_frame=0:end_frame=1152,settb=AVTB,setpts=N*1000000/24,select=not(mod(n\\,2)),";
    const std::string rgb =
        "setparams=colorspace=bt709:range=tv,scale=flags=bicubic+accurate_rnd,format=rgb48le[frames]";
    const auto left = expected("test.mkv", prefix + rgb, "out");
    const std::string resize = "crop=1920:800:0:140,scale=1280:720:flags=bicubic,format=yuv420p,";
    const auto right = expected("source.mkv", prefix + resize + rgb, "ref");
    EXPECT_EQ(commands(), (std::vector<Strings>{left, right}));
    distorted.color_range = "pc";
    const Strings feed{"-f", "rawvideo", "-i", "feed-pipe"};
    const auto gray = commands(feed, true);
    ASSERT_EQ(gray.size(), 2u);
    ASSERT_GE(gray[0].size(), 11u);
    EXPECT_EQ(Strings(gray[0].begin() + 7, gray[0].begin() + 11), feed);
    for (const auto& [side, range] : {std::pair{0, "pc"}, std::pair{1, "tv"}}) {
        const auto& args = gray[side];
        const auto graph = filter_graph(args);
        const std::string gray_scale = "setparams=colorspace=unknown,scale=flags=bicubic+accurate_rnd:in_range=";
        EXPECT_TRUE(graph.ends_with(gray_scale + range + ":out_range=pc,format=gray16le[frames]"));
        EXPECT_EQ(args[args.size() - 2], "gray16le");
    }
    distorted.pix_fmt = "gbrp10le";
    EXPECT_EQ(own_luma_filter(distorted), "");
}

TEST(PerceptualCpu, RejectsUnsupportedInputsBeforeScoring) {
    auto request = request_for();
    request.options.gpu_decode = false;
    auto& other = request.distorted;
    const auto run = [&](const Strings& keys) { return run_direct_builtin_task(request, keys, {}, {}, {}, {}); };
    EXPECT_THROW(run({"cvvdp"}), std::invalid_argument);
    const auto refused = [&](const Strings& keys, const std::string& reason) {
        const auto message = test::rejection<DirectRunError>([&] { run(keys); });
        EXPECT_NE(message.find(reason), std::string::npos) << reason << " in " << message;
    };
    refused({"hdr_ssim"}, "PU21 requires two PQ videos");
    other.width = 1440;
    EXPECT_THROW(direct_metric_crops(request, {}, {}), DirectRunError);
    other.width = 1918;  // Allow a rounding difference.
    EXPECT_NO_THROW(direct_metric_crops(request, {}, {}));
    other.width = 1920;
    other.color_range = "invalid";
    refused(both, "test.mkv (matrix bt709, transfer untagged, primaries untagged, range invalid)");
    request.source.color_range = "invalid";
    refused(both, "source.mkv (matrix bt709, transfer untagged, primaries untagged, range invalid) and test.mkv");
}

TEST(PerceptualCpu, OnlyScoringFailuresRetryOnCpuOrInSeparatePasses) {
    auto request = request_for();
    request.options.gpu_decode = false;
    // Interrupt each pass at its first decoding status, before any decoder or scorer opens.
    const auto check = [&](const Strings& keys, const auto& first_error, const Strings& expected) {
        Strings events;
        int attempts = 0;
        const auto stop = [&](const RunStatus& status) {
            if (status.kind == StatusKind::metrics_on_gpu) events.push_back(status.text);
            if (status.restart == Restart::low_memory) events.emplace_back("split");
            if (!status.decoding) return;
            events.emplace_back("decode");
            if (++attempts == 1) throw first_error;
            throw Cancelled();
        };
        EXPECT_THROW(run_direct_builtin_task(request, keys, {}, {}, stop, {}), Cancelled);
        EXPECT_EQ(events, expected);
    };
    const Strings three{"3ssim"};
    const auto gpu = metrics_on_gpu_text(three, three);
    check(three, Cancelled(), {gpu, "decode"});
    check(three, DirectRunError("scorer failed"), {gpu, "decode", metrics_on_gpu_text(three, {}), "decode"});
    request.options.devices.set_all(MetricDevice::cpu);
    check(both, std::bad_alloc(), {"decode", "split", "decode"});
}

TEST(PerceptualCpu, ResolutionAndSampleRangeFollowTheScoredPictures) {
    auto request = request_for();
    request.distorted = request.source;
    request.options.resample_test = ResampleTarget{960, "960w"};
    request.options.scale_algorithm = request.options.resample_test->scaler;
    const auto resized = with_resample_test_video(request, {}).distorted;
    const auto commands =
        rgb_stream_commands("ffmpeg", request.source, resized, request.options, {}, {}, 1, "out", "ref");
    ASSERT_EQ(commands.size(), 2u);
    const auto graph = filter_graph(commands[0]);
    const auto down = graph.find("scale=960:540:flags=bicubic");
    const auto up = graph.find("scale=1920:1080:flags=bicubic");
    ASSERT_LT(down, up);
    ASSERT_NE(up, std::string::npos);
    EXPECT_EQ(filter_graph(commands[1]).find("scale=960:540"), std::string::npos);
    EXPECT_EQ(graph.find("scale=960:540", up), std::string::npos);
    const auto range = cpu_range(request.options, request.source, 1);
    const auto results = [&](bool hdr, const std::optional<std::pair<int, int>>& via) {
        DirectScores scores(both);
        scores.keep(0, std::array{80., 1.5});
        return std::move(scores).take_results(1, 24, hdr, range, via);
    };
    const auto scaled = results(false, resized.resample_via);
    const auto plain = results(true, {});
    const std::string via(score_identity::cpu_resample_via);
    for (const auto& key : both) {
        ASSERT_TRUE(scaled.frame(key) && plain.frame(key));
        EXPECT_EQ(scaled.frame(key)->provenance.parameters.at(via), "[960,540]");
        EXPECT_FALSE(plain.frame(key)->provenance.parameters.contains(via));
    }
    EXPECT_EQ(plain.frame("butteraugli")->provenance.parameters.at("intensity_target"), R"("picture's own")");
}

TEST(StructuralScheduling, KeepsAbsoluteTimestampsAndRecordsInputLayout) {
    const FrameRange range{5, 11, 3, 11};
    auto request = request_for();
    EXPECT_EQ(expected_frames(request.source, request.distorted, range), 8);
    const auto check = [&](bool gpu, bool native) {
        SCOPED_TRACE(::testing::Message() << "gpu=" << gpu << ", native=" << native);
        DirectScores scores({"hdr_psnr", "3ssim"});
        scores.keep(2, StructuralScores{.three = .75, .psnr = 41});
        scores.keep(0, StructuralScores{});
        scores.keep(1, StructuralScores{.three = .5, .psnr = 40});
        const auto result = std::move(scores).take_results(3, 24, true, range, {}, gpu, native);
        const auto verify = [&](const char* key, const char* format, const std::vector<float>& values) {
            SCOPED_TRACE(key);
            const auto* metric = result.frame(key);
            ASSERT_NE(metric, nullptr);
            EXPECT_EQ(metric->frame, (std::vector<int>{6, 9}));
            EXPECT_EQ(metric->time, (std::vector<double>{.25, .375}));
            EXPECT_EQ(metric->values, values);
            EXPECT_EQ(metric->provenance.compute_backend, gpu ? "gpu" : "cpu");
            const auto& parameters = metric->provenance.parameters;
            EXPECT_EQ(parameters.at("intermediate"), Json(format).dump());
            EXPECT_EQ(parameters.at("range_frames"), "[5,11]");
            EXPECT_EQ(parameters.at("coverage_step"), "3");
        };
        verify("3ssim", native ? "Y" : "gray16le", {.5f, .75f});
        EXPECT_EQ(result.frame("3ssim")->provenance.implementation_version, native ? "structural-v2" : "structural-v3");
        verify("hdr_psnr", native ? "YUV420" : "rgb48le", {40, 41});
    };
    for (bool gpu : {false, true})
        for (bool native : {false, true}) check(gpu, native);
}

TEST(PerceptualCpu, CapsWorkersByScratchMemoryAndPairs) {
    const Strings butter{"butteraugli"};
    const auto schedule = [](const Strings& keys, unsigned cores, std::optional<unsigned long long> memory = {}) {
        return in_app_schedule(3840, 2160, keys, cores, memory);
    };
#if defined(__APPLE__)
    constexpr unsigned cores = 10;
    const auto& engines = butter;
    EXPECT_EQ(schedule(both, cores).workers, 2u);
    EXPECT_EQ(schedule({"ssimulacra2"}, cores).workers, 1u);
    EXPECT_EQ(schedule({"ssimulacra2"}, cores).threads, 10u);
    EXPECT_EQ(schedule(butter, 8).workers, 1u);
    EXPECT_EQ(schedule(butter, 8).threads, 8u);
#else
    constexpr unsigned cores = 24;
    const auto& engines = both;
#endif
    const auto full = schedule(engines, cores);
    EXPECT_EQ(full.workers, 2u);
    EXPECT_EQ(full.threads, cores / 2);
    auto worker = 3840ULL * 2160 * 12 + Butteraugli::memory_bytes(3840, 2160, cores / 2);
    if (engines.size() == 2) worker += Ssimulacra2::memory_bytes(3840, 2160, cores / 2);
    const auto available = static_cast<unsigned long long>(static_cast<double>(2 * worker) / .6) + 2;
    EXPECT_EQ(schedule(engines, cores, available).workers, 2u);
    const auto capped = schedule(engines, cores, available - 1000);
    EXPECT_EQ(capped.workers, 1u);
    EXPECT_EQ(capped.threads, cores);
    if (engines.size() == 2) {
        EXPECT_EQ(schedule(butter, cores, available - 1000).workers, 2u);
    }
    for (auto pairs : {0u, 1u}) {
        const auto one = in_app_schedule(3840, 2160, butter, 24, {}, pairs);
        EXPECT_EQ(one.workers, 1u);
        EXPECT_EQ(one.threads, 24u);
    }
    const Strings hdr{"hdr_psnr", "hdr_ssim", "hdr_ms_ssim"};
    EXPECT_EQ(schedule(hdr, 8).workers, 8u);
    EXPECT_EQ(schedule(hdr, 8).threads, 1u);
    EXPECT_EQ(schedule(hdr, 16).workers, 12u);
    EXPECT_EQ(schedule(hdr, 24).workers, 18u);
    EXPECT_EQ(schedule(hdr, 8, 1).workers, 1u);
    EXPECT_EQ(in_app_schedule(3840, 2160, {"3ssim"}, 24, {}, 3).workers, 3u);
}

DirectTaskOutput scores(const Strings& keys, const std::string& backend = "gpu") {
    DirectTaskOutput output;
    for (const auto& key : keys) {
        const MetricProvenance made{key, "1", backend, key, {}};
        if (key == "cvvdp") {
            output.metrics.add(SequenceMetricResult{key, 9.4, made, {}, {}, {}});
        } else {
            output.metrics.add(FrameMetricResult{key, {0}, {0.0}, {backend == "gpu" ? 91.f : 80.f}, made});
        }
    }
    output.compared_frame_count = 1;
    return output;
}

DirectTaskOutput partial(const Strings& failed) {
    auto output = scores({"cvvdp"});
    for (const auto& key : failed) output.failures.emplace_back(key, "out of memory");
    return output;
}

// Routes report every call, including failed attempts, in execution order.
struct Routing {
    DirectMetricRequest request = request_for();
    DirectTaskRoutes routes;
    DirectTaskHooks hooks;
    CancelToken cancel;
    std::optional<VshipDevice> device = VshipDevice{"cuda", "test GPU", 0, "5.1.2", GpuVendor::nvidia};
    std::optional<CancelToken> probe;
    std::optional<CropPair> cpu_crops;
    Strings calls, events, passes;
    std::vector<RunStatus> statuses;
    std::vector<Strings> shown;
    using Scorer = std::function<DirectTaskOutput(const Strings&)>;
    Scorer gpu = [](const auto& keys) { return scores(keys); };
    Scorer cpu = [](const auto& keys) { return scores(keys, "cpu"); };

    Routing() {
        routes.find_gpu = [&](VshipBuild build, const CancelToken& token) {
            EXPECT_EQ(build, request.options.devices.vship_build("ssimulacra2"));
            probe = token;
            return std::pair(device, std::string(device ? "" : "no supported GPU"));
        };
        routes.find_crops = [](const auto&...) { return CropPair{}; };
        routes.run_gpu = [&](const auto&, const Strings& keys, const auto&, const auto&, bool,
                             const DirectTaskHooks& report, const auto&) {
            calls.push_back("gpu " + join(keys, " "));
            report.on_pass(1, 1, keys);
            auto result = gpu(keys);
            report.on_progress(1, 1);
            return result;
        };
        routes.run_cpu = [&](const auto&, const Strings& keys, const auto& crops, const auto& progress, const auto&...) {
            calls.push_back("cpu " + join(keys, " "));
            cpu_crops = crops;
            auto result = cpu(keys);
            progress(1, 1);
            return result;
        };
        hooks.on_pass = [&](int number, int count, const Strings& keys) {
            passes.push_back(std::to_string(number) + "/" + std::to_string(count) + " " + join(keys, " "));
        };
        hooks.on_status = [&](const RunStatus& status) { statuses.push_back(status); };
        hooks.on_cpu = [&](const Strings& keys) { events.push_back("cpu " + join(keys, " ")); };
        hooks.on_progress = [&](long long at, long long total) {
            events.push_back(std::to_string(at) + "/" + std::to_string(total));
        };
        hooks.on_pass_done = [&](const auto& output) { shown.push_back(output.metrics.keys()); };
    }

    void stock(Scorer score) {
        routes.run_vship51 = [this, score](const auto&, const Strings& keys, const auto&...) {
            calls.push_back("stock " + join(keys, " "));
            return score(keys);
        };
    }

    DirectTaskOutput run(const Strings& keys = {"ssimulacra2"}) {
        return run_direct_metric_task(request, keys, false, hooks, cancel, routes);
    }
};

TEST(PerceptualRouting, MissingGpuLeavesCvvdpUnscoredAndSharesTheCpuPass) {
    Routing r;
    r.device.reset();
    const auto output = r.run(with_video_score);
    const std::string reason = "CVVDP needs a GPU that Vship can use, and could not use one: no supported GPU";
    EXPECT_EQ(output.failures, (MetricFailures{{"cvvdp", reason}}));
    EXPECT_TRUE(output.metrics.has("ssimulacra2"));
    EXPECT_EQ(r.calls, Strings{"cpu ssimulacra2"});
    EXPECT_EQ(r.events, (Strings{"cpu ssimulacra2", "1/1"}));
    ASSERT_EQ(r.statuses.size(), 1u);
    EXPECT_EQ(r.statuses[0].text, "Vship GPU unavailable (no supported GPU); using CPU reference metrics\xE2\x80\xA6");
    EXPECT_EQ(r.statuses[0].kind, StatusKind::step);
    EXPECT_EQ(r.statuses[0].restart, Restart::no_gpu);
    EXPECT_EQ(test::rejection<DirectRunError>([&] { r.run({"cvvdp"}); }), reason);

    Routing shared;
    shared.device.reset();
    shared.routes.gpu_check_failed = [](VshipBuild) { return true; };
    const auto pair = shared.run(both);
    EXPECT_EQ(pair.metrics.keys(), both);
    EXPECT_EQ(pair.compared_frame_count, 1);
    EXPECT_EQ(shared.calls, Strings{"cpu ssimulacra2 butteraugli"});
    EXPECT_EQ(shared.events, (Strings{"cpu ssimulacra2 butteraugli", "1/1"}));
    EXPECT_EQ(shared.passes, Strings{"1/1 ssimulacra2 butteraugli"});
    EXPECT_EQ(shared.shown, std::vector<Strings>{both});
    ASSERT_EQ(shared.statuses.size(), 1u);
    EXPECT_EQ(shared.statuses[0].kind, StatusKind::gpu_vship_failed);
}

TEST(PerceptualRouting, MixedBackendsShareCropsAndProbeWithTheRunsToken) {
    Routing r;
    r.request.backends = {{"ssimulacra2", Device::gpu}, {"butteraugli", Device::cpu}};
    const auto output = r.run(both);
    ASSERT_EQ(output.metrics.keys(), both);
    EXPECT_EQ(output.metrics.frame("ssimulacra2")->provenance.compute_backend, "gpu");
    EXPECT_EQ(output.metrics.frame("butteraugli")->provenance.compute_backend, "cpu");
    EXPECT_EQ(r.calls, (Strings{"gpu ssimulacra2", "cpu butteraugli"}));
    EXPECT_EQ(r.events, (Strings{"1/1", "cpu butteraugli", "1/1"}));
    EXPECT_TRUE(r.cpu_crops);
    ASSERT_TRUE(r.probe);
    r.probe->cancel();
    EXPECT_TRUE(r.cancel.cancelled());

    Routing single;
    single.request = r.request;
    single.run({"butteraugli"});
    EXPECT_FALSE(single.probe || single.cpu_crops);
}

TEST(PerceptualRouting, OnlyFailedMetricsRetryAloneBeforeAnyFallback) {
    for (bool whole : {true, false}) {
        Routing r;
        GpuLedger ledger(+[]() -> std::optional<GpuFreeMemory> { return GpuFreeMemory{8ULL << 30, true}; });
        auto peer = ledger.try_take({1, 1}, &r, gpu_pass_capacity);
        auto task = ledger.try_take({1, 1}, &r, gpu_pass_capacity);
        ASSERT_TRUE(peer && task);
        peer.reset();  // Mark this task as shared without waiting for a live peer.
        const GpuShare::Bound bound(*task);
        r.gpu = [&](const Strings& keys) {
            if (r.calls.size() == 1) {
                if (whole) throw DirectRunError("shared pass failed");
                return partial({"ssimulacra2"});
            }
            EXPECT_EQ(r.statuses.size(), 1u);
            return scores(keys);
        };
        const auto result = r.run(with_video_score);
        const std::string retry = whole ? "ssimulacra2 cvvdp" : "ssimulacra2";
        EXPECT_EQ(r.calls, (Strings{"gpu ssimulacra2 cvvdp", "gpu " + retry}));
        EXPECT_EQ(r.passes, (Strings{"1/1 ssimulacra2 cvvdp", (whole ? "1/1 " : "2/2 ") + retry}));
        ASSERT_EQ(r.statuses.size(), 1u);
        const auto& status = r.statuses.front();
        EXPECT_EQ(status.kind, StatusKind::gpu_retry_alone);
        EXPECT_EQ(status.activity, Activity::none);
        EXPECT_EQ(status.restart, Restart::gpu_error);
        EXPECT_EQ(join(status.restarting, " "), retry);
        EXPECT_TRUE(status.to_cpu.empty());
        EXPECT_TRUE(result.failures.empty());
        ASSERT_TRUE(result.metrics.sequence("cvvdp") && result.metrics.frame("ssimulacra2"));
        EXPECT_EQ(result.metrics.sequence("cvvdp")->score, 9.4);
        EXPECT_EQ(result.metrics.frame("ssimulacra2")->values, std::vector<float>{91.f});
    }
}

TEST(PerceptualRouting, LongVideosRetryFailedMetricsOnStockThenCpu) {
    for (bool whole : {false, true}) {
        for (const std::string mode : {"missing", "scores", "fails", "found", "chosen"}) {
            SCOPED_TRACE(mode);
            Routing r;
            r.request = request_for(7200);
            const bool already_stock = mode == "found" || mode == "chosen";
            if (!whole && already_stock) continue;
            if (already_stock) r.device->build = VshipBuild::stock;
            if (mode == "found") r.device->fast_failure = "a shader failed";
            if (mode == "chosen") r.request.options.devices.set_all(MetricDevice::vship);
            r.gpu = [whole](const Strings&) {
                if (whole) throw DirectRunError("the frame rates differ");
                return partial({"ssimulacra2"});
            };
            if (mode != "missing") {
                r.stock([&](const Strings& keys) {
                    if (mode == "fails") {
                        if (whole) throw DirectRunError("the frame rates differ");
                        throw VshipUnavailableError("device lost");
                    }
                    return scores(keys);
                });
            }
            const auto output = r.run(with_video_score);
            Strings calls{"gpu ssimulacra2 cvvdp"}, messages;
            if (mode == "found")
                messages.emplace_back("VideoMetricsLab's own Vship could not use the GPU (a shader failed); "
                                      "calculating SSIMULACRA2 and CVVDP with stock Vship\xE2\x80\xA6");
            if (mode == "scores" || mode == "fails") {
                calls.push_back(whole ? "stock ssimulacra2 cvvdp" : "stock ssimulacra2");
                messages.push_back(whole ? "VideoMetricsLab's own Vship failed (the frame rates differ); "
                                           "calculating SSIMULACRA2 and CVVDP with stock Vship\xE2\x80\xA6"
                                         : "SSIMULACRA2 failed on the GPU; calculating it with stock Vship\xE2\x80\xA6");
            }
            if (mode != "scores") {
                calls.emplace_back("cpu ssimulacra2");
                messages.push_back(whole ? "Vship GPU compute failed (the frame rates differ); "
                                           "using CPU reference metrics\xE2\x80\xA6"
                                         : "SSIMULACRA2 failed on the GPU; calculating it on the CPU\xE2\x80\xA6");
            }
            EXPECT_EQ(r.calls, calls);
            ASSERT_EQ(r.statuses.size(), messages.size());
            for (std::size_t i = 0; i < messages.size(); ++i) {
                EXPECT_EQ(r.statuses[i].text, messages[i]);
                EXPECT_EQ(r.statuses[i].kind, StatusKind::gpu_vship_failed);
                EXPECT_EQ(r.statuses[i].restart, i == 0 && mode == "found" ? Restart::none : Restart::gpu_error);
            }
            ASSERT_TRUE(output.metrics.frame("ssimulacra2"));
            EXPECT_EQ(output.metrics.frame("ssimulacra2")->provenance.compute_backend, mode == "scores" ? "gpu" : "cpu");
            if (whole && mode != "scores") {
                EXPECT_EQ(output.failures, (MetricFailures{{"cvvdp", "CVVDP could not be calculated: the frame rates differ"}}));
            } else {
                EXPECT_TRUE(output.failures.empty());
                EXPECT_TRUE(output.metrics.has("cvvdp"));
            }
        }
    }
}

TEST(PerceptualRouting, CompletedScoresSurviveCpuErrorsAndFilmGrainRefusals) {
    for (const auto& fails : both) {
        Routing r;
        r.gpu = [](const auto&) { return partial(both); };
        r.cpu = [&](const Strings& keys) {
            if (keys.size() == 2 || keys.front() == fails) throw DirectRunError("its scorer ended");
            return scores(keys, "cpu");
        };
        const auto output = r.run({"ssimulacra2", "butteraugli", "cvvdp"});
        EXPECT_TRUE(output.metrics.has("cvvdp"));
        EXPECT_TRUE(output.metrics.has(fails == both.front() ? both.back() : both.front()));
        EXPECT_EQ(output.failures, (MetricFailures{{fails, "GPU scoring failed (out of memory); "
                                                         "the CPU retry failed too: its scorer ended"}}));
    }
    const auto refused = [](const auto&) -> DirectTaskOutput { throw FilmGrainRefusal("refused"); };
    Routing r;
    r.stock(refused);
    r.gpu = refused;
    EXPECT_THROW(r.run(with_video_score), FilmGrainRefusal);
    EXPECT_EQ(r.calls, Strings{"gpu ssimulacra2 cvvdp"});
    for (bool stock : {true, false}) {
        Routing retry;
        if (stock) {
            retry.gpu = [](const auto&) { return partial({"ssimulacra2"}); };
            retry.stock(refused);
        } else {
            retry.request.backends = {{"ssimulacra2", Device::cpu}};
            retry.cpu = refused;
        }
        const auto output = retry.run(with_video_score);
        EXPECT_TRUE(output.metrics.has("cvvdp"));
        EXPECT_EQ(output.failures, (MetricFailures{{"ssimulacra2", "refused"}}));
        EXPECT_EQ(retry.calls, stock ? (Strings{"gpu ssimulacra2 cvvdp", "stock ssimulacra2"})
                                     : (Strings{"gpu cvvdp", "cpu ssimulacra2"}));
    }
    Routing cancelled;
    cancelled.gpu = [](const auto&) -> DirectTaskOutput { throw Cancelled(); };
    EXPECT_THROW(cancelled.run(), Cancelled);
    EXPECT_EQ(cancelled.calls, Strings{"gpu ssimulacra2"});
}

TEST(PerceptualRouting, DecoderAndInputRetriesUseTheCorrectRouteAndReportWhy) {
    const test::DecodingTrusted trusted;
    std::vector<bool> attempts;
    using Messages = std::vector<std::pair<std::string, StatusKind>>;
    Messages messages;
    const auto status = [&](const RunStatus& note) {
        messages.emplace_back(note.text, note.kind);
        if (note.kind == StatusKind::decoder_fallback || note.kind == StatusKind::step) {
            EXPECT_EQ(note.restart, note.kind == StatusKind::step ? Restart::read_problem : Restart::other_decoder);
        }
    };
    const auto run = [&](const auto& error, int failures = 1, bool native_first = true) {
        attempts.clear();
        messages.clear();
        trust_gpu_decoding();
        const auto attempt = [&](bool native) {
            attempts.push_back(native);
            if (static_cast<int>(attempts.size()) <= failures) throw error;
            return scores({"cvvdp"});
        };
        return remade_vship_pass(attempt, status, {}, native_first);
    };
    const std::vector<bool> native{true, true}, ffmpeg{true, false};
    const VshipInputError read("FFmpeg ended partway through a frame.");
    EXPECT_TRUE(run(read).metrics.has("cvvdp"));
    EXPECT_EQ(attempts, native);
    EXPECT_EQ(messages, (Messages{{"Reading the videos failed (FFmpeg ended partway through a frame); "
                                   "trying again\xE2\x80\xA6", StatusKind::step}}));
    EXPECT_THROW(run(read, 2), VshipInputError);
    EXPECT_EQ(attempts, native);
    EXPECT_THROW(run(VshipUnavailableError("Vship CVVDP failed")), VshipUnavailableError);
    EXPECT_EQ(attempts, std::vector<bool>{true});
    EXPECT_THROW(run(FilmGrainRefusal("refused")), FilmGrainRefusal);
    EXPECT_EQ(attempts, std::vector<bool>{true});

    EXPECT_TRUE(run(SeekRefused("late")).metrics.has("cvvdp"));
    EXPECT_EQ(attempts, native);
    EXPECT_TRUE(messages.empty() && range_seek_turned_off() && !gpu_decoding_distrusted());
    const GpuDecodeFailedError vvdec("vvdec-vulkan lost its device.", std::string(vvdec_decoder), true);
    run(vvdec);
    EXPECT_EQ(attempts, native);
    EXPECT_EQ(messages, (Messages{{"GPU decoding failed (vvdec-vulkan lost its device); decoding with VVdeC "
                                   "on the CPU instead\xE2\x80\xA6", StatusKind::decoder_fallback},
                                  {"vvdec-vulkan lost its device.", StatusKind::vvdec_off}}));
    EXPECT_TRUE(vvdec_turned_off() && !range_seek_turned_off() && !gpu_decoding_distrusted());
    EXPECT_THROW(run(vvdec, 2), VshipUnavailableError);
    EXPECT_EQ(attempts, native);
    run(GpuDecodeFailedError("frame 12 did not decode", std::string(nvidia_decoder), true));
    EXPECT_EQ(attempts, ffmpeg);
    EXPECT_EQ(messages, (Messages{{"GPU decoding failed (frame 12 did not decode); decoding through FFmpeg "
                                   "instead\xE2\x80\xA6", StatusKind::decoder_fallback},
                                  {"frame 12 did not decode", StatusKind::gpu_decoder_failed}}));
    EXPECT_TRUE(gpu_decoding_distrusted() && !vvdec_turned_off());
    run(GpuDecodeFailedError("the video's packets repeat timestamps", std::string(software_decoder), false,
                             DecodeFailure::timestamps_repeat));
    EXPECT_EQ(attempts, ffmpeg);
    EXPECT_EQ(messages, (Messages{{"Decoding in VideoMetricsLab failed (the video's packets repeat timestamps); "
                                   "decoding through FFmpeg instead\xE2\x80\xA6", StatusKind::decoder_fallback}}));
    EXPECT_FALSE(gpu_decoding_distrusted());
    EXPECT_THROW(run(GpuDecodeFailedError("frame 3 did not decode"), 1, false), VshipUnavailableError);
    EXPECT_EQ(attempts, std::vector<bool>{false});
    EXPECT_TRUE(messages.empty());
}

TEST(PerceptualRouting, RescoresOnlyIfDistrustAffectsPicturesOrCrops) {
    const test::DecodingTrusted trusted;
    Routing r;
    r.request.options.gpu_decode = true;
    r.request.options.crop_mode = CropMode::automatic;
    std::vector<bool> decoded;
    int dropped = 0;
    bool ffmpeg = true;
    r.routes.run_gpu = [&](const auto& request, const Strings& keys, const auto&, const auto&, bool,
                           const DirectTaskHooks& report, const auto&) {
        decoded.push_back(request.options.gpu_decode);
        if (ffmpeg && request.options.gpu_decode) note_ffmpeg_gpu_decoding({"cuda", {}}, report.on_status);
        distrust_gpu_decoding("NVIDIA's decoder gave a wrong picture.");
        return scores(keys);
    };
    r.hooks.on_scores_dropped = [&] {
        EXPECT_EQ(decoded.size(), 1u);
        ++dropped;
    };
    const auto run = [&](std::vector<bool> expected, int drops) {
        decoded.clear();
        dropped = 0;
        r.statuses.clear();
        EXPECT_TRUE(r.run().metrics.has("ssimulacra2"));
        EXPECT_EQ(decoded, expected);
        EXPECT_EQ(dropped, drops);
        EXPECT_EQ(std::ranges::count(r.statuses, StatusKind::gpu_decoding_off, &RunStatus::kind), ffmpeg ? 1 : drops);
    };
    run({true, false}, 1);
    EXPECT_EQ(std::ranges::count(r.statuses, "The GPU's video decoding failed (NVIDIA's decoder gave a wrong picture); "
                                             "the videos were decoded on the CPU\xE2\x80\xA6", &RunStatus::text), 1);
    run({false}, 0);
    ffmpeg = false;
    trust_gpu_decoding();
    run({true}, 0);
    trust_gpu_decoding();
    r.routes.find_crops = [&](const auto&...) {
        return decoded.empty() ? CropPair{} : CropPair{CropBox{1920, 800, 0, 140}, {}};
    };
    run({true, false}, 1);
}

TEST(PerceptualRouting, RemembersOnlyTheScalingThatFinished) {
    Routing r;
    r.request.distorted.width = 1280;
    r.request.distorted.height = 534;
    using SizeMark = std::optional<std::pair<int, int>>;
    using Marks = std::pair<SizeMark, SizeMark>;
    const SizeMark src = std::pair(1920, 1080), dst = std::pair(1920, 802);
    const Marks neither{}, test_only{{}, dst}, source_only{src, {}}, scaled{src, dst};
    std::vector<Marks> asked;
    const auto task = [&](const std::string& name, int stops, bool named = false) {
        r.request.source.path = name + "-source.mkv";
        r.request.distorted.path = name + "-test.mkv";
        asked.clear();
        r.routes.run_gpu = [&, stops, named](const auto& request, const Strings& keys, const auto&...) {
            asked.emplace_back(request.source.scaled_to, request.distorted.scaled_to);
            if (static_cast<int>(asked.size()) <= stops)
                throw VideoSizeChanged(named ? std::optional(request.source.path) : std::nullopt);
            return scores(keys);
        };
        return r.run();
    };
    const auto check = [&](const char* name, std::vector<Marks> expected, bool named = false) {
        EXPECT_TRUE(task(name, static_cast<int>(expected.size()) - 1, named).metrics.has("ssimulacra2"));
        EXPECT_EQ(asked, expected);
        task(name, 0);
        EXPECT_EQ(asked, std::vector<Marks>{expected.back()});
    };
    check("once", {neither, test_only});
    check("twice", {neither, test_only, source_only});
    check("named", {neither, source_only}, true);
    ASSERT_EQ(test::rejection<DirectRunError>([&] { task("always", 4); }), size_change_unfixed);
    EXPECT_EQ(asked, (std::vector<Marks>{neither, test_only, source_only, scaled}));
    task("always", 0);
    EXPECT_EQ(asked, std::vector<Marks>{neither});
}

}  // namespace
}  // namespace vml
