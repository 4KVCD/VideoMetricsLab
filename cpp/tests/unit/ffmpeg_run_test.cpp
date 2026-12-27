// FFmpeg's filter graph and command, and the reading of its logs, held to runs.json.
#include "vml/ffmpeg_run.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <vector>

#include "ffmpeg_run_parts.h"
#include "reference.h"
#include "test_scopes.h"
#include "vml/cancel.h"
#include "vml/crop_detect.h"
#include "vml/ffprobe.h"
#include "vml/gpu_decoders.h"
#include "vml/gpu_frames.h"
#include "vml/gpu_vmaf.h"
#include "vml/hardware_decoding.h"
#include "vml/direct_metrics.h"
#include "vml/platform/system.h"
#include "vml/run_json.h"
#include "vml/size_changes.h"
#include "watched_ffmpeg.h"

namespace vml {
namespace {

using Json = nlohmann::json;

const Json& runs() {
    static const auto reference = test::load_reference("runs.json");
    return reference;
}

// A video at the root of the drive: a command names its videos by their full
// paths (input_path), which for a name that does not exist checks every
// folder above it, so a relative name would make the tests as slow as the
// folder they run in is deep.
VideoInfo video(const char* name, int width, int height, const char* pix_fmt, double fps) {
    VideoInfo info;
    info.path = std::filesystem::path("/") / name;
    info.width = width;
    info.height = height;
    info.pix_fmt = pix_fmt;
    info.fps = fps;
    info.duration = 10.0;
    info.codec_name = "hevc";
    return info;
}

// Inject the failure when each decoding attempt is announced, before either decoder starts.
// Timed raw inputs also avoid probing the packet timestamps of a real file.
TEST(ScorePass, ShortMemorySplitsOnceAndCancellationStopsThePrimaryRetry) {
    VideoInfo input = video("input.hevc", 1920, 1080, "yuv420p", 24);
    input.timed_raw = true;
    const RunEnvironment environment;
    const CancelToken cancel;
    const HardwareDecoding decoding;
    const std::optional<CropBox> crop;
    run_parts::SideWish side{{"3ssim"}, {}};
    const run_parts::RunFrames run{environment, input, input, crop, crop, 1920, 1080, 8, 10,
                                  decoding, cancel, std::nullopt, nullptr, &side};
    GpuPlan plan;
    plan.backend = PlanRoute::cpu;
    plan.models.emplace_back("psnr", "psnr");
    plan.structural.push_back({side.keys, false});
    int attempts = 0, splits = 0;
    const auto status = [&](const RunStatus& report) {
        if (report.restart == Restart::low_memory) ++splits;
        if (report.decoding) {
            if (++attempts == 1) throw MemoryShort({false, "test shortage"});
            throw Cancelled();
        }
    };
    EXPECT_THROW(run_parts::score_pass(run, VmafOptions{}, plan, {}, status), Cancelled);
    EXPECT_EQ(attempts, 2);
    EXPECT_EQ(splits, 1);
    EXPECT_TRUE(side.refused());
}

// The cases' parts, as runs.json names them.
std::pair<VideoInfo, VideoInfo> pair_named(const std::string& name) {
    if (name == "4k against 1080p") {
        return {video("source.mp4", 3840, 2160, "yuv420p10le", 120.0),
                video("test.mkv", 1920, 1080, "yuv420p10le", 120.0)};
    }
    return {video("source.mkv", 1920, 1080, "yuv420p", 24000.0 / 1001.0),
            video("test.mkv", 1920, 1080, "yuv420p10le", 24000.0 / 1001.0)};
}

std::pair<std::optional<CropBox>, std::optional<CropBox>> crops_named(const std::string& name) {
    if (name == "letterbox") {
        return {CropBox{3840, 1608, 0, 276}, CropBox{1920, 804, 0, 138}};
    }
    return {std::nullopt, std::nullopt};
}

HardwareDecoding plan_named(const std::string& name) {
    if (name == "cuda") {
        return {"cuda", "cuda"};
    }
    if (name == "cuda source") {
        return {"cuda", std::nullopt};
    }
    if (name == "qsv") {
        return {"qsv", "qsv"};
    }
    if (name == "d3d11va test") {
        return {std::nullopt, "d3d11va"};
    }
    return {};
}

VmafOptions options_named(const std::string& choice, const std::string& setting) {
    VmafOptions options;
    options.switches.set("vmaf", choice != "psnr, xpsnr" && choice != "xpsnr" && choice != "neg alone");
    options.switches.set("vmaf_neg", choice == "vmaf, neg" || choice == "all" || choice == "neg alone");
    options.switches.set("xpsnr",
                         choice == "vmaf, xpsnr" || choice == "all" || choice == "psnr, xpsnr" || choice == "xpsnr");
    if (choice == "vmaf, v1") {
        options.switches.set("vmaf_v1", true);
        options.model_v1 = "path=models/vmaf_v1.0.16/vmaf_v1.0.16_3d0h.json";  // only its file name is used
    }
    if (choice == "vmaf, psnr, ssim" || choice == "all") {
        options.switches.set("psnr", true);
        options.switches.set("ssim", true);
    } else if (choice == "psnr, xpsnr") {
        options.switches.set("psnr", true);
    }
    if (setting == "plain") {
        options.n_threads = 12;
    } else if (setting == "subsample, lanczos, upscale") {
        options.n_threads = 8;
        options.n_subsample = 3;
        options.scale_algorithm = "lanczos";
        options.scale_direction = ScaleDirection::distorted_to_source;
    } else if (setting == "limit") {
        options.n_threads = 24;
        options.range_end = 1;  // the first second
    } else {
        options.n_threads = 0;  // "Auto": the PC's cores
    }
    return options;
}

// A resolution test: its one input, the source, split into an untouched
// reference and a test video scaled down to the target and back up.
TEST(FfmpegRun, BuildsThePythonAppsResolutionTestCommands) {
    const auto& reference = runs();
    ASSERT_FALSE(reference["resample_commands"].empty());
    const std::map<std::string, ResampleTarget> targets{
        {"1080p", {1920, "1080p"}}, {"720p", {1280, "720p"}}, {"480p", {854, "480p"}}};
    for (const Json& item : reference["resample_commands"]) {
        SCOPED_TRACE(item["name"].get<std::string>());
        const VideoInfo source = pair_named(item["pair"].get<std::string>()).first;
        const std::optional<CropBox> source_crop = crops_named(item["crop"].get<std::string>()).first;
        const std::optional<std::string> hwaccel = plan_named(item["plan"].get<std::string>()).source;
        VmafOptions options = options_named(item["choice"].get<std::string>(), item["setting"].get<std::string>());
        options.resample_test = targets.at(item["target"].get<std::string>());
        // runs.json's tests have no algorithm of their own: they are scaled with the Options'.
        options.resample_test->scaler = options.scale_algorithm;
        const std::optional<std::string> xpsnr_log =
            options.switches.on("xpsnr") ? std::optional<std::string>("xpsnr_log.txt") : std::nullopt;
        const std::string graph =
            build_resample_filtergraph(source, options, source_crop, hwaccel, "vmaf_log.json",
                                       item["model"].get<std::string>(), xpsnr_log, item["cores"].get<unsigned>());
        std::vector<std::string> command =
            build_resample_command("<ffmpeg>", source.path, graph, hwaccel);
        for (std::string& part : command) {
            if (part == platform::path_text(std::filesystem::absolute(source.path))) {
                part = "<source>";  // an absolute path, which differs between PCs
            }
        }
        EXPECT_EQ(command, item["command"].get<std::vector<std::string>>());
    }
}

// VMAF on the GPU: each video's own FFmpeg, decoding it, giving its frames
// as the app pairs them, and writing them into the app's pipe.
TEST(FfmpegRun, BuildsThePythonAppsCommandsForVmafOnTheGpu) {
    const auto& reference = runs();
    ASSERT_FALSE(reference["gpu_commands"].empty());
    for (const Json& item : reference["gpu_commands"]) {
        SCOPED_TRACE(item["name"].get<std::string>());
        const auto [source, test] = pair_named(item["pair"].get<std::string>());
        const auto [source_crop, test_crop] = crops_named(item["crop"].get<std::string>());
        const HardwareDecoding plan = plan_named(item["plan"].get<std::string>());
        const VmafOptions options = options_named("vmaf, neg", item["setting"].get<std::string>());
        std::vector<std::vector<std::string>> commands = build_stream_commands(
            "<ffmpeg>", test.path, source.path,
            build_stream_graphs(source, test, options, source_crop, test_crop, plan), plan,
            gpu_output_args("<test pipe>", "<source pipe>"));
        for (std::vector<std::string>& command : commands) {
            for (std::string& part : command) {
                if (part == platform::path_text(std::filesystem::absolute(test.path))) {
                    part = "<test>";
                } else if (part == platform::path_text(std::filesystem::absolute(source.path))) {
                    part = "<source>";
                }
            }
        }
        EXPECT_EQ(commands, item["commands"].get<std::vector<std::vector<std::string>>>());
    }
}

// A range late in the videos: both videos' chains first keep the frames from
// a second before it (VMAF's motion looks back) to a frame past it, counted
// as decoded, and the outputs have no duration of their own. At 120 fps,
// seconds 5 to 6 are frames 600 to 719.
TEST(FfmpegRun, ARangesFramesAreKeptAtTheHeadOfBothChains) {
    const auto [source, test] = pair_named("4k against 1080p");
    VmafOptions options = options_named("vmaf", "plain");
    options.range_start = 5;
    options.range_end = 6;
    const std::string graph = build_filtergraph(source, test, options, std::nullopt, std::nullopt, HardwareDecoding{},
                                                "vmaf_log.json", "version=vmaf_v0.6.1", std::nullopt, 12);
    EXPECT_NE(graph.find("[0:V:0]trim=start_frame=480:end_frame=721,"), std::string::npos) << graph;
    EXPECT_NE(graph.find("[1:V:0]trim=start_frame=480:end_frame=721,"), std::string::npos) << graph;
    const std::vector<std::string> command =
        build_ffmpeg_command("ffmpeg", test.path, source.path, graph, HardwareDecoding{});
    EXPECT_EQ(std::count(command.begin(), command.end(), "-t"), 0);
}

// VMAF U and V's motion looks around like VMAF's, also in a pass of their own
// without VMAF (plan_tasks makes one on the CPU): the run decodes the frames
// before the range and the one after it, as a pass with VMAF does.
TEST(FfmpegRun, VmafUAndVAloneDecodeTheFramesTheirMotionLooksAt) {
    const VideoInfo source = pair_named("4k against 1080p").first;
    VmafOptions options;
    options.switches.set("vmaf", false);
    options.switches.set("vmaf_yuv_u", true);
    options.switches.set("vmaf_yuv_v", true);
    options.range_start = 5;
    options.range_end = 6;
    EXPECT_EQ(run_range(options, source), (FrameRange{600, 720, 480, 721}));
    options.switches.set("vmaf_yuv_u", false);
    options.switches.set("vmaf_yuv_v", false);
    options.switches.set("cambi", true);  // looks at its own frame only
    EXPECT_EQ(run_range(options, source), (FrameRange{600, 720, 600, 720}));
}

// A resolution test's test video has no file of its own: FFmpeg's chain of the
// source's video makes it, scaled down and back up after the analysis format
// and before the frames are numbered, as build_resample_filtergraph does.
TEST(FfmpegRun, AResolutionTestsTestVideoIsScaledDownAndBackInItsOwnChain) {
    const VideoInfo source = pair_named("4k against 1080p").first;
    VideoInfo test = source;
    test.resample_via = std::pair(1920, 1080);
    const auto [test_graph, source_graph] = build_stream_graphs(source, test, options_named("vmaf", "plain"),
                                                                std::nullopt, std::nullopt, HardwareDecoding{});
    const std::size_t format = test_graph.find("format=");
    const std::size_t down = test_graph.find("scale=1920:1080:flags=");
    const std::size_t up = test_graph.find("scale=3840:2160:flags=");
    const std::size_t numbering = test_graph.find("settb=");
    ASSERT_NE(down, std::string::npos) << test_graph;
    EXPECT_LT(format, down) << test_graph;
    EXPECT_LT(down, up) << test_graph;
    EXPECT_LT(up, numbering) << test_graph;
    EXPECT_EQ(source_graph.find("scale="), std::string::npos) << source_graph;
    // The child process that scores it is told too, or it would compare the
    // source with itself.
    EXPECT_EQ(video_from(video_json(test)), test);
}

// A child process is told of a resolution test in its options: the CPU's
// SSIMULACRA2 and Butteraugli scale the test picture down and back there
// (with_resample_test_video), and without the test compared the source with
// itself (100 and 0 on every frame).
TEST(FfmpegRun, AChildProcessIsToldOfAResolutionTest) {
    DirectMetricRequest request;
    request.source.width = 320;
    request.source.height = 180;
    request.distorted = request.source;
    request.options.resample_test = ResampleTarget{160, "160w"};
    request.options.resample_test->scaler = "lanczos";
    DirectMetricRequest child = request;
    child.options = options_from(options_json(request.options));
    EXPECT_EQ(child.options.resample_test, request.options.resample_test);
    EXPECT_EQ(with_resample_test_video(child, std::nullopt).distorted.resample_via, std::pair(160, 90));
    EXPECT_EQ(options_from(options_json(VmafOptions{})).resample_test, std::nullopt);
}

// A Mac's GPU decoder hands its frames over in system memory itself, so a
// run with several graphs decodes each picture once and leaves the download
// to it; one graph keeps the frames on the GPU for its own hwdownload.
TEST(FfmpegRun, AMacsGpuDecoderDownloadsItselfForSeveralGraphs) {
    const HardwareDecoding mac{"videotoolbox", "videotoolbox"};
    const std::vector<std::string> several =
        build_ffmpeg_command("ffmpeg", "test.mp4", "ref.mp4", "[0:v]null[a]\n[1:v]null[b]", mac);
    EXPECT_EQ(std::count(several.begin(), several.end(), "-hwaccel_output_format"), 0);
    EXPECT_EQ(std::count(several.begin(), several.end(), "videotoolbox"), 2);
    const std::vector<std::string> one = build_ffmpeg_command("ffmpeg", "test.mp4", "ref.mp4", "[0:v]null", mac);
    EXPECT_EQ(std::count(one.begin(), one.end(), "videotoolbox_vld"), 2);
}

TEST(FfmpegRun, ReadsLibvmafsLogAsThePythonAppDoes) {
    const auto& reference = runs();
    const test::Folder folder;
    const double fps = *test::reference_number(reference["log_fps"]);
    ASSERT_FALSE(reference["logs"].empty());
    for (const Json& item : reference["logs"]) {
        SCOPED_TRACE(item["name"].get<std::string>());
        const std::filesystem::path log = folder / "vml_test_vmaf_log.json";
        std::ofstream(log, std::ios::binary) << item["log"].get<std::string>();
        std::optional<std::filesystem::path> xpsnr_log;
        if (!item["xpsnr_log"].is_null()) {
            xpsnr_log = folder / "vml_test_xpsnr_log.txt";
            std::ofstream(*xpsnr_log, std::ios::binary) << item["xpsnr_log"].get<std::string>();
        }
        const run_parts::ParsedScores scores = run_parts::parse_log(log, fps, xpsnr_log);
        EXPECT_EQ(scores.frame, item["frames"].get<std::vector<int>>());
        EXPECT_EQ(scores.time, test::reference_numbers(item["times"]));
        ASSERT_EQ(scores.metrics.size(), item["metrics"].size());
        for (const auto& [key, values] : item["metrics"].items()) {
            ASSERT_TRUE(scores.metrics.contains(key)) << key;
            const std::vector<double> expected = test::reference_numbers(values);
            const std::vector<float>& actual = scores.metrics.at(key);
            ASSERT_EQ(actual.size(), expected.size()) << key;
            for (std::size_t i = 0; i < actual.size(); ++i) {
                EXPECT_TRUE(test::same_number(expected[i], static_cast<double>(actual[i]))) << key << " " << i;
            }
        }
    }
}

TEST(FfmpegRun, ARunCutShortIsRefused) {
    EXPECT_EQ(short_comparison(1000, 990, 0, 24.0, 1), std::nullopt);
    EXPECT_EQ(short_comparison(1000, 500, 0, 24.0, 1).value_or(""),
              "Only 500 of the 1000 frames expected could be compared: one of the videos ends after 0:00:20.8, "
              "though its file says it is longer. It may have been cut short: an encode that stopped early, or a "
              "copy that did not finish.");
    // In a range from 1:00, the time is the video's, not the range's.
    EXPECT_NE(short_comparison(1000, 500, 1440, 24.0, 1).value_or("").find("ends after 0:01:20.8,"),
              std::string::npos);
}

// A video with gaps in its timestamps (a variable frame rate) has fewer
// frames than its length holds at its stated rate, which Matroska gives
// for its frame count: a run of it came up short and was refused as "cut
// short". Whether its last frame is at its end tells the two apart.
TEST(FfmpegRun, AVideoThatRunsToItsEndIsNotCutShort) {
    // ffprobe's packets of the last seconds: times and durations; a picture
    // with no time (N/A) is left out.
    EXPECT_EQ(latest_packet_end("299.875000,0.041667\n299.958000,0.041667\nN/A,0.041667\n299.916000,0.041667\n"),
              std::optional<double>(299.958 + 0.041667));
    EXPECT_EQ(latest_packet_end(""), std::nullopt);
    // To its end within half a second (or two frames): gaps in its
    // timestamps; ending 30 s before: cut short; not known: cut short.
    EXPECT_TRUE(runs_to_its_length(299.99, 300.0, 24.0));
    EXPECT_TRUE(runs_to_its_length(299.6, 300.0, 24.0));
    EXPECT_FALSE(runs_to_its_length(270.0, 300.0, 24.0));
    EXPECT_FALSE(runs_to_its_length(std::nullopt, 300.0, 24.0));
    EXPECT_FALSE(runs_to_its_length(300.0, 0.0, 24.0));
    EXPECT_TRUE(runs_to_its_length(299.0, 300.0, 1.0));  // two frames at 1 fps

    // Its end is where its length ends on its file's timeline. An MP4 whose
    // video starts at 5 s, 20 s long, cut 2.8 s short, ends at 22.2 s: past
    // its length, but 2.8 s before its end at 25 s.
    VideoInfo mp4;
    mp4.format_name = "mov,mp4,m4a,3gp,3g2,mj2";
    mp4.duration = 20.0;
    ASSERT_EQ(length_counts_from(mp4, 5.0), std::optional<double>(5.0));
    EXPECT_FALSE(runs_to_its_length(22.2, *length_counts_from(mp4, 5.0) + mp4.length_seconds(), 24.0));
    EXPECT_EQ(length_counts_from(mp4, std::nullopt), std::nullopt);
    // A Matroska length counts from the file's zero, whatever its first
    // frame's time: it ends at its duration.
    VideoInfo mkv;
    mkv.format_name = "matroska,webm";
    mkv.duration = 300.0;
    mkv.lead_in = 0.125;
    EXPECT_EQ(length_counts_from(mkv, 0.125), std::optional<double>(0.125));
    EXPECT_EQ(*length_counts_from(mkv, std::nullopt) + mkv.length_seconds(), 300.0);

    // Both run to their ends, but the files hold more frames than were
    // compared: a decoder gave no picture for some (a damaged MP4, 187 of its
    // 240 decoded): refused. Gaps the counts share stand, as does a count not
    // stated; the test video's frames are moved by its lead.
    EXPECT_TRUE(short_of_its_frames(187, 0, 24.0, 1, {}, 240, 240, true));
    EXPECT_FALSE(short_of_its_frames(200, 0, 24.0, 1, {}, 200, 200, true));
    EXPECT_FALSE(short_of_its_frames(200, 0, 24.0, 1, {}, 200, 240, true));  // ends with the reference's 200
    EXPECT_FALSE(short_of_its_frames(187, 0, 24.0, 1, {}, std::nullopt, 240, true));
    EXPECT_FALSE(short_of_its_frames(187, 0, 24.0, 1, {}, 240, std::nullopt, true));
    EXPECT_FALSE(short_of_its_frames(180, 20, 24.0, 1, Leads{20, 0}, 200, 180, true));  // a reference lead of 20
    EXPECT_TRUE(short_of_its_frames(150, 20, 24.0, 1, Leads{20, 0}, 200, 180, true));
    EXPECT_FALSE(short_of_its_frames(200, 0, 24.0, 50, {}, 240, 240, true));          // within a step of subsampling
    EXPECT_TRUE(short_of_its_frames(187, 0, 24.0, 1, {}, 240, std::nullopt, false));  // a resolution test

    // The decision as a whole: a shortfall against counts both files state is
    // the damaged-file refusal whatever the probe of the videos' ends says (on
    // a damaged file it may be read as not reaching its end), so the reason
    // does not depend on it; without stated counts the ends tell gaps from a
    // video cut short.
    const auto checks = [](std::optional<long long> stated, std::optional<bool> ends) {
        return ShortRunChecks{.stated_frames = [stated](bool) { return stated; },
                              .runs_to_its_end = [ends](bool) { return ends; }};
    };
    const FrameRange whole;
    for (const std::optional<bool> ends : {std::optional(true), std::optional(false)}) {
        const std::optional<std::string> damaged =
            short_run_reason(240, 187, 0, 24.0, 1, whole, true, true, checks(240, ends));
        ASSERT_TRUE(damaged);
        EXPECT_NE(damaged->find("frames the videos hold"), std::string::npos) << *ends;
    }
    EXPECT_FALSE(short_run_reason(240, 200, 0, 24.0, 1, whole, true, true, checks(std::nullopt, true)));  // gaps
    const std::optional<std::string> cut_short =
        short_run_reason(240, 187, 0, 24.0, 1, whole, true, true, checks(std::nullopt, false));
    ASSERT_TRUE(cut_short);
    EXPECT_NE(cut_short->find("cut short"), std::string::npos);
    EXPECT_FALSE(short_run_reason(240, 240, 0, 24.0, 1, whole, true, true, checks(240, false)));  // not short
    // An end probe that read nothing is not known, never short: gaps, the verdict follows; a shortfall
    // against stated counts is still the damaged-file reason.
    EXPECT_FALSE(short_run_reason(240, 200, 0, 24.0, 1, whole, true, true, checks(std::nullopt, std::nullopt)));
    EXPECT_NE(short_run_reason(240, 187, 0, 24.0, 1, whole, true, true, checks(240, std::nullopt))
                  ->find("frames the videos hold"),
              std::string::npos);
    EXPECT_NE(short_run_reason(240, 187, 0, 24.0, 1, whole, false, true, checks(240, true))->find("cut short"),
              std::string::npos);  // a range of the user's: as before

    // A lead typed by hand is still a run to the videos' ends, with the range
    // pair_setup gives it where what each has left differs (lead_common_range:
    // 220 and 216 frames); a range of the user's is not.
    VideoInfo reference;
    reference.duration = 10.0;
    reference.fps = 24.0;
    VideoInfo cut = reference;
    cut.duration = 9.0;
    VmafOptions options;
    EXPECT_TRUE(compares_to_the_end(options, reference, cut));
    options.leads.source = 20;
    EXPECT_TRUE(compares_to_the_end(options, reference, cut));
    options.set_compared_range(ComparedRange{20, 236, RangeUnit::frames});
    EXPECT_TRUE(compares_to_the_end(options, reference, cut));
    options.set_compared_range(ComparedRange{20, 200, RangeUnit::frames});
    EXPECT_FALSE(compares_to_the_end(options, reference, cut));
}

// An FFmpeg whose write into the app's frame pipe Windows refused (its lines
// as FFmpeg 9.0.1 wrote them under load), told from FFmpeg failing otherwise
// with the same code, or with the muxer's lines alone, and from a crash. On
// macOS, the socket pair's ENOBUFS at the muxer (as logged with three
// tasks' FFmpegs writing at once), told from the same words on an input.
TEST(FfmpegRun, TellsARefusedFrameWriteFromOtherFailures) {
    const std::string refused =
        "[vost#0:0/wrapped_avframe @ 000002bb317dc040] Error submitting a packet to the muxer: Invalid argument\n"
        "    Last message repeated 1 times\n"
        "[out#0/yuv4mpegpipe @ 000002bb246d0380] Error muxing a packet\n"
        "[out#0/yuv4mpegpipe @ 000002bb246d0380] Task finished with error code: -22 (Invalid argument)\n"
        "[out#0/yuv4mpegpipe @ 000002bb246d0380] Terminating thread with return code -22 (Invalid argument)\n"
        "[out#0/yuv4mpegpipe @ 000002bb246d0380] Error writing trailer: Invalid argument\n"
        "[out#0/yuv4mpegpipe @ 000002bb246d0380] Error closing file: Invalid argument\n";
    EXPECT_TRUE(refused_frame_write(-22, refused));
    EXPECT_FALSE(refused_frame_write(static_cast<int>(0xC0000005), refused));
    EXPECT_FALSE(refused_frame_write(1, refused));
    EXPECT_FALSE(refused_frame_write(
        -22, "[vost#0:0/wrapped_avframe @ 000002bb317dc040] Error submitting a packet to the muxer: Invalid argument\n"
             "[out#0/yuv4mpegpipe @ 000002bb246d0380] Error muxing a packet\n"
             "[out#0/yuv4mpegpipe @ 000002bb246d0380] Task finished with error code: -22 (Invalid argument)\n"));
    EXPECT_FALSE(refused_frame_write(-22, "[Parsed_scale_0 @ 0000021c] Impossible to convert between the formats "
                                          "supported by the filter 'graph 0 input from stream 0:0' and the filter "
                                          "'auto_scale_0'\n"));
    EXPECT_TRUE(refused_frame_write(
        201, "[vost#0:0/wrapped_avframe @ 0x8e0c18000] Error submitting a packet to the muxer: No buffer space "
             "available\n"
             "[out#0/yuv4mpegpipe @ 0x8e0c0c000] Task finished with error code: -55 (No buffer space available)\n"));
    EXPECT_FALSE(refused_frame_write(
        201, "[in#0/matroska,webm @ 0x8e0c08000] Error during demuxing: No buffer space available\n"));
}

// The decode plan in a status line names each video's decoder by its GPU's
// maker, not by FFmpeg's -hwaccel ("d3d11va" read as nothing to AMD's users).
TEST(FfmpegRun, TheDecodePlanNamesTheGpusMaker) {
    EXPECT_EQ(decoding_status("Running FFmpeg", HardwareDecoding{"d3d11va", std::nullopt}).text,
              "Running FFmpeg (GPU decode: source AMD GPU, test CPU)...");
    EXPECT_EQ((HardwareDecoding{"videotoolbox", "cuda"}.describe()), "source Apple GPU, test NVIDIA GPU");
    EXPECT_EQ((HardwareDecoding{std::nullopt, "some_hwaccel"}.describe()), "source CPU, test some_hwaccel");
    EXPECT_EQ(HardwareDecoding{}.describe(), "off");
}

// A test video FFmpeg rebuilt its filters for at its own size (its colour tags
// flipped, its bit depth changed) stays at that size, in this run and this
// process's later runs, and is not said to change its size; one rebuilt at
// another size goes to the source's width.
TEST(SizeChanges, ATestVideoRebuiltAtItsOwnSizeKeepsIt) {
    VideoInfo source;
    source.path = "source.mkv";
    source.width = 1280;
    source.height = 720;
    VideoInfo flipped;
    flipped.path = "tags_flip.ts";
    flipped.width = 640;
    flipped.height = 360;
    VideoInfo resized = flipped;
    resized.path = "size_changes.ts";

    SizeChangeMarks flipped_marks(source, flipped);
    const std::string format_changes = "its format changes partway through, such as its bit depth or color tags";
    const std::string size_changes = "its picture size changes partway through";
    EXPECT_EQ(flipped_marks.after(VideoSizeChanged(flipped.path, std::pair(640, 360)), "bicubic"),
              "a video's format changes partway");
    EXPECT_EQ(software_decoding_rule(flipped, true), format_changes);
    EXPECT_EQ(flipped.scaled_to, std::pair(640, 360));
    flipped_marks.finished();
    SizeChangeMarks resized_marks(source, resized);
    EXPECT_EQ(resized_marks.after(VideoSizeChanged(resized.path, std::pair(320, 180)), "bicubic"),
              "a video's picture size changes partway");
    EXPECT_EQ(software_decoding_rule(resized, true), size_changes);
    EXPECT_EQ(resized.scaled_to, std::pair(1280, 720));
    resized_marks.finished();

    VideoInfo flipped_later;
    flipped_later.path = flipped.path;
    flipped_later.width = 640;
    flipped_later.height = 360;
    VideoInfo resized_later = flipped_later;
    resized_later.path = resized.path;
    VideoInfo coded_smaller = flipped_later;
    coded_smaller.path = "coded_smaller.mkv";
    mark_size_changes(source, flipped_later);
    mark_size_changes(source, resized_later);
    EXPECT_EQ(flipped_later, flipped);
    EXPECT_EQ(resized_later, resized);

    coded_smaller.coded_at_another_size = true;
    mark_size_changes(source, coded_smaller);
    EXPECT_EQ(coded_smaller.scaled_to, std::pair(1280, 720));
    EXPECT_EQ(what_changes(coded_smaller), "its pictures are not of the size its header says");
}

// Compared against itself, a video that changes size rebuilds in both of its FFmpegs.
TEST(SizeChanges, AVideoAgainstItselfIsMarkedOnBothSides) {
    VideoInfo source;
    source.path = "grows_against_itself.266";
    source.width = 640;
    source.height = 360;
    VideoInfo test = source;
    SizeChangeMarks marks(source, test);
    const VideoSizeChanged changed(source.path, std::pair(1280, 720));
    EXPECT_TRUE(marks.after(changed, "bicubic"));
    EXPECT_TRUE(test.scaled_to.has_value());
    EXPECT_TRUE(marks.after(changed, "bicubic"));
    EXPECT_TRUE(source.scaled_to.has_value());
    EXPECT_FALSE(marks.after(changed, "bicubic"));
}

// FFmpeg's GPU decoding names no size where the bit depth alone changes.
TEST(SizeChanges, ADepthChangeFoundOnTheGpuKeepsTheSize) {
    FilterRebuild rebuild;
    rebuild.note("[vf#0:0 @ 000001e859f0aac0] [info] Reconfiguring filter graph because hwaccel changed");
    EXPECT_EQ(rebuild.size(), same_size);
    VideoInfo source;
    source.width = 1920;
    source.height = 1080;
    VideoInfo test;
    test.path = "deeper partway.mkv";
    test.width = 1280;
    test.height = 720;
    SizeChangeMarks(source, test).after(VideoSizeChanged(test.path, rebuild.size()), "bicubic");
    EXPECT_EQ(test.scaled_to, std::pair(1280, 720));
    EXPECT_TRUE(test.keeps_its_size);
}

// FFmpeg 9.0.1's word that it rebuilt its filters as a video's size changed,
// and its error output at watched_log_level cut back to the lines
// "-loglevel error" shows for the same failure, without their levels; a line
// with no level goes with the message before it, and is kept before any.
TEST(SizeChanges, ReadsFfmpegsLines) {
    EXPECT_TRUE(filters_rebuilt("[vf#0:0 @ 0000017c52a6b5c0] [info] Reconfiguring filter graph because video "
                                "parameters changed to yuv420p10le(tv, unknown), 1280x720, unspecified alpha"));
    EXPECT_FALSE(filters_rebuilt("[info] Stream mapping:"));
    EXPECT_EQ(rebuilt_size("[vf#0:0 @ 0000017c52a6b5c0] [info] Reconfiguring filter graph because video parameters "
                           "changed to yuv420p(tv, smpte170m), 640x360, unspecified alpha\nother, 2x2,\n"),
              std::pair(640, 360));
    EXPECT_EQ(rebuilt_size("other, 2x2,\n"), std::nullopt);
    const std::string written =
        "no level first\n"
        "[info] Input #0, lavfi, from 'testsrc2=size=64x64:rate=1:duration=1':\n"
        "[info]     description     : a value of two\n"
        "                     lines\n"
        "[info]   Duration: N/A, start: 0.000000, bitrate: N/A\n"
        "[in#0 @ 000002755dd61c00] [error] Error opening input: No such file or directory\n"
        "[swscaler @ 000002755dd62000] [warning] deprecated pixel format used, make sure you did set range correctly\n"
        "[error] Error opening input file E:\\nonexistent.mkv.\n"
        "[fatal] Error opening input files: No such file or directory\n"
        "no level\n"
        "[info] frame=    1 fps=0.0 q=-0.0 Lsize=N/A time=00:00:01.00 bitrate=N/A speed= 235x\n";
    EXPECT_EQ(error_lines_of(written), "no level first\n"
                                       "[in#0] Error opening input: No such file or directory\n"
                                       "Error opening input file E:\\nonexistent.mkv.\n"
                                       "Error opening input files: No such file or directory\n"
                                       "no level\n");
}

// An FFmpeg started with the run's token is ended by its Cancel; one started
// without (Vship's FrameStream, which ends its own) runs on. The test child
// sleeps for a minute in place of FFmpeg.
TEST(WatchedFfmpeg, IsEndedByTheRunsCancelOnlyWhereAttachedToIt) {
    CancelToken cancel;
    WatchedFfmpeg attached({VML_TEST_CHILD, "sleep"}, {}, &cancel);
    WatchedFfmpeg apart({VML_TEST_CHILD, "sleep"}, {}, nullptr);
    cancel.cancel();
    // Not ended within 30 s is a failure: it is then ended here, so that the test ends.
    const bool ended = attached.process().wait_for(std::chrono::seconds(30));
    EXPECT_TRUE(ended);
    if (!ended) {
        attached.process().terminate();
    }
    EXPECT_FALSE(apart.process().wait_for(std::chrono::milliseconds(0)));
}

// A GPU decoder's failure trips the run without a note of its own (each
// process's would name its own error); the note is the re-run's, one text for
// the whole run, and goes between processes with its kind.
TEST(FfmpegRun, AFailedGpuDecoderTripsTheRunAndOnlyItsReRunIsNoted) {
    const test::DecodingTrusted trusted;
    std::vector<RunStatus> sent;
    const StatusCallback keep = [&sent](const RunStatus& status) { sent.push_back(status); };
    distrust_failed_decoder(GpuDecodeFailedError("a packet has no timestamp"), keep);
    distrust_failed_decoder(GpuDecodeFailedError("VVdeC failed", std::string(software_decoder), false), keep);
    EXPECT_TRUE(sent.empty());
    EXPECT_FALSE(gpu_decoding_distrusted());
    distrust_failed_decoder(GpuDecodeFailedError("the GPU's decoder found an error in the video", "nvidia", true),
                            keep);
    ASSERT_EQ(sent.size(), 1u);
    EXPECT_EQ(sent[0].kind, StatusKind::gpu_decoder_failed);
    EXPECT_FALSE(is_gpu_fallback(sent[0].kind));
    EXPECT_EQ(gpu_decoding_distrusted(), "the GPU's decoder found an error in the video");

    const RunStatus note = gpu_decoding_off_status(*gpu_decoding_distrusted(), Restart::other_decoder);
    EXPECT_TRUE(is_gpu_fallback(note.kind));
    EXPECT_EQ(fallback_note(note.text), "The GPU's video decoding failed (the GPU's decoder found an error in the "
                                        "video); the videos were decoded on the CPU");
    for (const RunStatus& status : {sent[0], note}) {
        const RunStatus back = status_from_json(status_json(status));
        EXPECT_EQ(back.kind, status.kind);
        EXPECT_EQ(back.text, status.text);
        EXPECT_EQ(back.restart, status.restart);
    }
    EXPECT_EQ(note.restart, Restart::other_decoder);
    EXPECT_EQ(status_from_json(status_json(gpu_retry_alone_status({"vmaf"}, true))).activity, Activity::waiting);
}

// The app's own decoder failing or refusing a video, and the pass decoding it another way, is a note of the
// video's with its own code (decoder_fallback), as a GPU route that failed is (gpu_fallback): before, only the log
// said that FFmpeg decoded a video the app's decoders could not take. Its kind goes between processes as the
// others do, and the other statuses make no note.
TEST(FfmpegRun, TheAppsDecoderFallingBackIsANoteWithItsOwnCode) {
    const RunStatus fell{decoding_failed_status(GpuDecodeFailedError("the video is interlaced", "nvidia", false),
                                                "through FFmpeg"),
                         StatusKind::decoder_fallback};
    EXPECT_EQ(fallback_note_code(fell.kind), "decoder_fallback");
    EXPECT_EQ(fallback_note(fell.text),
              "GPU decoding failed (the video is interlaced); decoding through FFmpeg instead");
    EXPECT_EQ(status_from_json(status_json(fell)).kind, StatusKind::decoder_fallback);
    EXPECT_EQ(fallback_note_code(StatusKind::gpu_vmaf_failed), "gpu_fallback");
    EXPECT_EQ(fallback_note_code(StatusKind::gpu_decoding_off), "gpu_fallback");
    for (const StatusKind kind : {StatusKind::step, StatusKind::gpu_decoder_failed, StatusKind::vvdec_off}) {
        EXPECT_FALSE(fallback_note_code(kind).has_value());
    }
}

// A child's statuses taken in by the run's process: vvdec-vulkan opened is noted for the pass, vvdec-vulkan turned
// off there is off here too and in the next child's options (the other GPU decoders stay trusted), and both are
// passed on; a new run turns it on again.
TEST(FfmpegRun, VvdecVulkanTurnedOffInAChildIsOffForTheRun) {
    const test::DecodingTrusted trusted;
    std::vector<RunStatus> sent;
    const StatusCallback keep = [&sent](const RunStatus& status) { sent.push_back(status); };
    VmafOptions options;
    EXPECT_FALSE(vvdec_wanted(options.gpu_decode, options.vvc_on_gpu));  // the CPU's VVdeC by default
    options.vvc_on_gpu = true;
    EXPECT_TRUE(vvdec_wanted(options.gpu_decode, options.vvc_on_gpu));
    EXPECT_FALSE(vvdec_wanted(false, options.vvc_on_gpu));
    bool vvdec_used = false;
    take_child_status({"opened", StatusKind::vvdec_used}, keep, vvdec_used);
    EXPECT_TRUE(vvdec_used);
    EXPECT_TRUE(child_options(options).vvc_on_gpu);
    take_child_status(status_from_json(status_json({"its device was lost", StatusKind::vvdec_off})), keep, vvdec_used);
    EXPECT_TRUE(vvdec_turned_off());
    EXPECT_FALSE(vvdec_wanted(options.gpu_decode, options.vvc_on_gpu));
    EXPECT_FALSE(child_options(options).vvc_on_gpu);
    EXPECT_FALSE(gpu_decoding_distrusted());
    EXPECT_EQ(sent.size(), 2u);
    trust_gpu_decoding();
    EXPECT_FALSE(vvdec_turned_off());
}

// Forgetting a video's black bars takes its answer out of the store and keeps
// the store's others (it is read first); with none for it, nothing is
// written.
TEST(FfmpegRun, ForgettingAVideosBlackBarsKeepsTheOthers) {
    const test::Folder folder;
    const std::filesystem::path video = folder.write("video.mkv", "not a video");
    // The keys as crop_detect.cpp's answer_key makes them: the file, its size and time, the duration sampled and
    // the dark limit (32 / 255), rounded
    const std::filesystem::path resolved = std::filesystem::weakly_canonical(std::filesystem::absolute(video));
    const auto size = static_cast<long long>(std::filesystem::file_size(resolved));
    const Json ours = {{platform::path_text(resolved), size, *platform::modified_ns(resolved), 10.0, 0.12549},
                       {1920, 800, 0, 140}};
    const Json other = {{"E:\\other.mkv", 10, 20, 30.0, 0.12549}, {1920, 816, 0, 132}};
    const std::filesystem::path store =
        folder.write("black_bars.json", Json{{"version", 6}, {"boxes", {other, ours}}}.dump());
    const auto read_store = [&store] {
        std::ifstream file(store, std::ios::binary);
        return std::string((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    };
    struct NoStoreAgain {  // and nothing of this test's in the process's answers, however it ends
        ~NoStoreAgain() {
            set_crop_store({});
            forget_crop_answers();
        }
    } const no_store_again;
    forget_crop_answers();  // nothing of other tests' either
    set_crop_store([store] { return store; });
    VideoInfo info;
    info.path = video;
    info.duration = 10.0;
    forget_crop_answer(info);
    const std::string after = read_store();
    EXPECT_EQ(Json::parse(after)["boxes"], Json::array({other}));
    forget_crop_answer(info);  // none left for it
    EXPECT_EQ(read_store(), after);
}

}  // namespace
}  // namespace vml
