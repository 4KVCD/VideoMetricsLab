// SSIMULACRA2 and Butteraugli on the CPU (perceptual_cpu.h), held to perceptual_cpu.json: the filter graphs that make
// the pictures, and Butteraugli's 3-norm. Where FFmpeg runs: the pictures are each video's frame N. And where each metric
// goes (run_perceptual_task).
#include "vml/perceptual_cpu.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <optional>
#include <sstream>
#include <utility>
#include <vector>

#include "reference.h"
#include "test_scopes.h"
#include "vml/butteraugli.h"
#include "vml/ffmpeg_tools.h"
#include "vml/film_grain_scoring.h"
#include "vml/gpu_decoders.h"
#include "vml/gpu_frames.h"
#include "vml/jxl_linear.h"
#include "vml/range_seek.h"
#include "vml/score_identity.h"
#include "vml/size_changes.h"
#include "vml/ssimulacra2.h"
#include "vml/vship_run.h"

namespace vml {
namespace {

using Json = nlohmann::json;

const Json& reference() {
    static const Json loaded = test::load_reference("perceptual_cpu.json");
    return loaded;
}

VideoInfo video_from(const Json& info) {
    VideoInfo video;
    video.path = "video.mkv";
    video.width = info["width"].get<int>();
    video.height = info["height"].get<int>();
    video.fps = *test::reference_number(info["fps"]);
    video.duration = 10.0;
    video.nb_frames = 240;
    video.codec_name = "hevc";
    video.pix_fmt = info["pix_fmt"].get<std::string>();
    video.color_range = info["color_range"].get<std::string>();
    video.color_space = info["color_space"].get<std::string>();
    video.color_transfer = info["color_transfer"].get<std::string>();
    video.color_primaries = info["color_primaries"].get<std::string>();
    video.chroma_location = info["chroma_location"].get<std::string>();
    return video;
}

std::string bytes_from_hex(const std::string& hex) {
    std::string bytes;
    for (std::size_t at = 0; at + 1 < hex.size(); at += 2) {
        bytes.push_back(static_cast<char>(std::stoi(hex.substr(at, 2), nullptr, 16)));
    }
    return bytes;
}

// A video as the reference's cases have one by default.
VideoInfo plain_video(const std::filesystem::path& path) {
    VideoInfo video;
    video.path = path;
    video.width = 1920;
    video.height = 1080;
    video.fps = 24.0;
    video.duration = 10.0;
    video.nb_frames = 240;
    video.codec_name = "hevc";
    video.pix_fmt = "yuv420p";
    return video;
}

// The filter graph FFmpeg is given.
TEST(PerceptualCpu, MakesThePicturesAsThePythonApp) {
    for (const Json& expected : reference()["graphs"]) {
        SCOPED_TRACE(expected["name"].get<std::string>());
        VmafOptions options;
        options.scale_direction = expected["to_source"].get<bool>() ? ScaleDirection::distorted_to_source
                                                                     : ScaleDirection::source_to_distorted;
        options.scale_algorithm = expected["algorithm"].get<std::string>();
        EXPECT_EQ(image_filtergraph(video_from(expected["source"]), video_from(expected["test"]), options,
                                    test::crop_from(expected["source_crop"]), test::crop_from(expected["test_crop"]),
                                    expected["step"].get<int>()),
                  expected["graph"].get<std::string>());
    }
}

// The app writes each video's chain of image_filtergraph into a pipe of its
// own, as raw 16-bit RGB: the same pictures.
TEST(PerceptualCpu, WritesEachVideosPicturesIntoItsPipe) {
    VmafOptions options;
    options.range_end = 48;
    const VideoInfo source = plain_video("source.mkv");
    VideoInfo test = plain_video("test.mkv");
    test.width = 1280;
    test.height = 720;
    const CropBox crop{1920, 800, 0, 140};
    const std::string graph = image_filtergraph(source, test, options, crop, std::nullopt, 2);
    const std::size_t split = graph.find(";[1:");
    ASSERT_NE(split, std::string::npos);
    std::string test_chain = graph.substr(0, split);
    std::string source_chain = graph.substr(split + 1);
    test_chain.replace(test_chain.rfind("[distorted]"), 11, "[frames]");
    source_chain.replace(0, 3, "[0:");  // each command's only input
    source_chain.replace(source_chain.rfind("[reference]"), 11, "[frames]");

    const std::vector<std::vector<std::string>> commands =
        rgb_stream_commands("ffmpeg", source, test, options, crop, std::nullopt, 2, "test-pipe", "source-pipe");
    ASSERT_EQ(commands.size(), 2u);
    // FFmpeg's usual start, the video's file as the one input (decoded on 8
    // threads), then its chain into its pipe, with one packet queued for it.
    const auto check = [](const std::vector<std::string>& command, const std::string& path, const std::string& chain,
                          const std::string& pipe) {
        const std::vector<std::string> start{"ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "level+info",
                                             "-nostats", "-y"};
        const std::vector<std::string> input{"-threads", "8", "-noautorotate", "-i", input_path(path)};
        const std::vector<std::string> end{"-filter_complex",
                                           chain,
                                           "-map",
                                           "[frames]",
                                           "-fps_mode",
                                           "passthrough",
                                           "-flush_packets",
                                           "1",
                                           "-thread_queue_size",
                                           "1",
                                           "-f",
                                           "rawvideo",
                                           "-pix_fmt",
                                           "rgb48le",
                                           pipe};
        std::vector<std::string> expected = start;
        expected.insert(expected.end(), input.begin(), input.end());
        expected.insert(expected.end(), end.begin(), end.end());
        EXPECT_EQ(command, expected);
    };
    check(commands[0], "test.mkv", test_chain, "test-pipe");
    check(commands[1], "source.mkv", source_chain, "source-pipe");

    // A fed video's feed in its file's place.
    const std::vector<std::string> fed{"-f", "rawvideo", "-i", "feed-pipe"};
    const std::vector<std::vector<std::string>> with_feed = rgb_stream_commands(
        "ffmpeg", source, test, options, crop, std::nullopt, 2, "test-pipe", "source-pipe", fed, std::nullopt);
    EXPECT_EQ(std::vector<std::string>(with_feed[0].begin() + 7, with_feed[0].begin() + 11), fed);
}

// A resolution test's test picture is scaled down and back in its own chain,
// with the test's scaler, and its scores record the size it was scaled down
// to: a saved one without it is the source scored against itself, calculated
// again (stale_score in score_validity.cpp).
TEST(PerceptualCpu, AResolutionTestsPictureIsScaledAndItsScoresSaySo) {
    PerceptualRequest request;
    request.source = plain_video("source.mkv");
    request.distorted = request.source;
    request.options.resample_test = ResampleTarget{960, "960w"};
    request.options.scale_algorithm = request.options.resample_test->scaler;  // as run_perceptual_task sets it
    const VideoInfo test = with_resample_test_video(request, std::nullopt).distorted;
    const std::string graph = image_filtergraph(request.source, test, request.options, std::nullopt, std::nullopt, 1);
    const std::string test_chain = graph.substr(0, graph.find(";[1:"));
    const std::size_t down = test_chain.find("scale=960:540:flags=bicubic");
    EXPECT_NE(down, std::string::npos) << graph;
    EXPECT_GT(test_chain.find("scale=1920:1080:flags=bicubic"), down) << graph;
    EXPECT_EQ(graph.substr(graph.find(";[1:")).find("scale=960:540"), std::string::npos) << graph;

    const std::string via(score_identity::cpu_resample_via);
    const FrameRange range = cpu_range(request.options, request.source, 1);
    const std::vector<std::string> keys{"ssimulacra2", "butteraugli"};
    const MetricResultSet scaled = cpu_results(keys, {{80.0, 1.5}}, 1, 24.0, false, range, test.resample_via);
    const MetricResultSet plain = cpu_results(keys, {{80.0, 1.5}}, 1, 24.0, false, range, std::nullopt);
    for (const std::string& key : keys) {
        SCOPED_TRACE(key);
        ASSERT_NE(scaled.frame(key), nullptr);
        EXPECT_EQ(scaled.frame(key)->provenance.parameters.at(via), "[960,540]");
        EXPECT_FALSE(plain.frame(key)->provenance.parameters.contains(via));
    }
}

// The values of a little-endian greyscale PFM file of the reference's cases, top row first, and its width; nothing for
// a file of another kind (the app reads no such file now).
std::optional<std::pair<std::vector<float>, std::size_t>> top_row_first_map(const std::string& pfm) {
    std::istringstream header(pfm);
    std::string kind;
    std::size_t width = 0;
    std::size_t height = 0;
    double scale = 0;
    if (!(header >> kind >> width >> height >> scale) || kind != "Pf" || scale >= 0) {
        return std::nullopt;
    }
    // The header ends with one line end, "\n" or Windows' "\r\n".
    const auto end = static_cast<std::size_t>(header.tellg());
    const std::size_t data = end + (pfm.compare(end, 2, "\r\n") == 0 ? 2 : 1);
    if (pfm.size() < data + width * height * sizeof(float)) {
        return std::nullopt;
    }
    std::vector<float> values(width * height);
    for (std::size_t row = 0; row < height; ++row) {  // the file's bottom row first
        std::memcpy(values.data() + (height - 1 - row) * width, pfm.data() + data + row * width * sizeof(float),
                    width * sizeof(float));
    }
    return std::pair(std::move(values), width);
}

// Butteraugli's 3-norm of a distortion map is numpy's, to the last digit on
// Windows.
TEST(PerceptualCpu, TakesButteraugli3NormAsNumpy) {
    int maps = 0;
    for (const Json& expected : reference()["norms"]) {
        SCOPED_TRACE(expected["name"].get<std::string>());
        const auto map = top_row_first_map(bytes_from_hex(expected["bytes"].get<std::string>()));
        if (!map || !expected.contains("norm")) {
            continue;
        }
        ++maps;
        EXPECT_TRUE(test::same_number(*test::reference_number(expected["norm"]),
                                      butteraugli_norm3_top_row_first(map->first, map->second)));
    }
    EXPECT_EQ(maps, 7);
}

// The 3-norm is the same when an engine's threads share its sum: for maps of
// one part, and of several of uneven sizes.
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

#if !defined(__APPLE__)
// A twelfth of the cores pairs at a time, whatever the metrics, and no more than 60% of the free memory holds with
// each metric's engine at the threads it gets.
TEST(PerceptualCpu, CapsWorkersByTheirEnginesRealMemory) {
    const std::vector<std::string> both{"ssimulacra2", "butteraugli"};
    const InAppSchedule uncapped = in_app_schedule(3840, 2160, both, 24, std::nullopt);
    EXPECT_EQ(uncapped.workers, 2u);
    EXPECT_EQ(uncapped.threads, 12u);
    const std::size_t worker = 3840ULL * 2160 * 12 + Butteraugli::memory_bytes(3840, 2160, 12) +
                               Ssimulacra2::memory_bytes(3840, 2160, 12);
    const auto free_for = [](std::size_t bytes) { return static_cast<unsigned long long>(bytes / 0.6) + 2; };
    EXPECT_EQ(in_app_schedule(3840, 2160, both, 24, free_for(2 * worker)).workers, 2u);
    const InAppSchedule capped = in_app_schedule(3840, 2160, both, 24, free_for(2 * worker - 600));
    EXPECT_EQ(capped.workers, 1u);
    EXPECT_EQ(capped.threads, 24u);
    EXPECT_EQ(in_app_schedule(3840, 2160, {"butteraugli"}, 24, free_for(2 * worker - 600)).workers, 2u);  // one engine
}
#else
// On Apple a fifth of the cores pairs at a time when Butteraugli is scored, else a twelfth, and no more than 60% of
// the free memory holds.
TEST(PerceptualCpu, GivesButteraugliAPairForEveryFiveCoresOnApple) {
    const std::vector<std::string> butteraugli{"butteraugli"};
    const std::vector<std::string> both{"ssimulacra2", "butteraugli"};
    const InAppSchedule ten = in_app_schedule(3840, 2160, butteraugli, 10, std::nullopt);
    EXPECT_EQ(ten.workers, 2u);
    EXPECT_EQ(ten.threads, 5u);
    EXPECT_EQ(in_app_schedule(3840, 2160, both, 10, std::nullopt).workers, 2u);
    const InAppSchedule ssimulacra2 = in_app_schedule(3840, 2160, {"ssimulacra2"}, 10, std::nullopt);
    EXPECT_EQ(ssimulacra2.workers, 1u);
    EXPECT_EQ(ssimulacra2.threads, 10u);
    const InAppSchedule eight = in_app_schedule(3840, 2160, butteraugli, 8, std::nullopt);
    EXPECT_EQ(eight.workers, 1u);
    EXPECT_EQ(eight.threads, 8u);
    const std::size_t worker = 3840ULL * 2160 * 12 + Butteraugli::memory_bytes(3840, 2160, 5);
    const auto free_for = [](std::size_t bytes) { return static_cast<unsigned long long>(bytes / 0.6) + 2; };
    EXPECT_EQ(in_app_schedule(3840, 2160, butteraugli, 10, free_for(2 * worker)).workers, 2u);
    const InAppSchedule capped = in_app_schedule(3840, 2160, butteraugli, 10, free_for(2 * worker - 600));
    EXPECT_EQ(capped.workers, 1u);
    EXPECT_EQ(capped.threads, 10u);
}
#endif

// No more pairs at a time than there are frame pairs to score, each with all the threads.
TEST(PerceptualCpu, StartsNoMoreWorkersThanFramePairs) {
    const InAppSchedule one = in_app_schedule(3840, 2160, {"butteraugli"}, 24, std::nullopt, 1);
    EXPECT_EQ(one.workers, 1u);
    EXPECT_EQ(one.threads, 24u);
    EXPECT_EQ(in_app_schedule(3840, 2160, {"butteraugli"}, 24, std::nullopt, 0).workers, 1u);
    EXPECT_EQ(in_app_schedule(3840, 2160, {"3ssim"}, 24, std::nullopt, 3).workers, 3u);
}

// ---------------------------------------------------------------- with FFmpeg

// ------------------------------------------------------------ where they run

// A task's output with `key`'s score, as one place or the other gives it.
PerceptualTaskOutput scored(const std::string& key, float value, const std::string& backend) {
    PerceptualTaskOutput output;
    const MetricProvenance provenance{key, "1", backend, key, {}};
    if (key == "cvvdp") {
        output.metrics.add(SequenceMetricResult{key, value, provenance, {}, {}, {}});
    } else {
        output.metrics.add(FrameMetricResult{key, {0}, {0.0}, {value}, provenance});
    }
    output.compared_frame_count = 1;
    return output;
}

// What the stand-in routes were asked to do, in order.
struct Routed {
    bool probed = false;
    std::optional<VshipBuild> build;  // the build whose GPU was asked for
    std::optional<CancelToken> probe_cancel;  // what the GPU was asked for under
    std::vector<std::string> gpu;
    std::vector<std::string> vship51;  // what stock Vship 5.1.2 was asked for
    std::vector<std::string> cpu;
    std::optional<CropPair> cpu_crops;
    std::vector<std::string> events;  // progress reports and the CPU's announcements
    std::vector<std::string> statuses;
    std::vector<StatusKind> kinds;  // the statuses' kinds
    std::vector<Restart> restarts;
};

// Routes whose GPU is `device` (none: "no supported GPU"), and whose GPU and
// CPU work is `on_gpu` and `on_cpu`, and stock Vship 5.1.2's `on_vship51`
// (none: not bundled).
PerceptualRoutes stand_in_routes(
    Routed& routed, std::optional<VshipDevice> device,
    std::function<PerceptualTaskOutput(const std::vector<std::string>&, const PerceptualHooks&)> on_gpu,
    std::function<PerceptualTaskOutput(const std::vector<std::string>&, const ProgressCallback&)> on_cpu,
    std::function<PerceptualTaskOutput(const std::vector<std::string>&)> on_vship51 = {}) {
    PerceptualRoutes routes;
    routes.find_gpu = [&routed, device](VshipBuild build, const CancelToken& cancel) {
        routed.probed = true;
        routed.build = build;
        routed.probe_cancel = cancel;
        return std::pair(device, std::string(device ? "" : "no supported GPU"));
    };
    routes.find_crops = [](const PerceptualRequest&, const StatusCallback&, const CancelToken&) { return CropPair{}; };
    routes.run_gpu = [&routed, on_gpu](const PerceptualRequest&, const std::vector<std::string>& keys,
                                       const VshipDevice&, const CropPair&, bool, const PerceptualHooks& hooks,
                                       const CancelToken&) {
        routed.gpu = keys;
        return on_gpu(keys, hooks);
    };
    if (on_vship51) {
        routes.run_vship51 = [&routed, on_vship51](const PerceptualRequest&, const std::vector<std::string>& keys,
                                                   const VshipDevice&, const CropPair&, bool, const PerceptualHooks&,
                                                   const CancelToken&) {
            routed.vship51 = keys;
            return on_vship51(keys);
        };
    }
    routes.run_cpu = [&routed, on_cpu](const PerceptualRequest&, const std::vector<std::string>& keys,
                                       const std::optional<CropPair>& crops, const ProgressCallback& on_progress,
                                       const StatusCallback&, const CancelToken&) {
        routed.cpu = keys;
        routed.cpu_crops = crops;
        return on_cpu(keys, on_progress);
    };
    return routes;
}

PerceptualHooks recording_hooks(Routed& routed) {
    PerceptualHooks hooks;
    hooks.on_progress = [&routed](long long current, long long total) {
        routed.events.push_back(std::to_string(current) + "/" + std::to_string(total));
    };
    hooks.on_status = [&routed](const RunStatus& status) {
        routed.statuses.push_back(status.text);
        routed.kinds.push_back(status.kind);
        routed.restarts.push_back(status.restart);
    };
    hooks.on_cpu = [&routed](const std::vector<std::string>& keys) {
        std::string joined;
        for (const std::string& key : keys) {
            joined += (joined.empty() ? "" : ", ") + key;
        }
        routed.events.push_back("cpu: " + joined);
    };
    return hooks;
}

PerceptualRequest routed_request(double seconds = 60.0) {
    PerceptualRequest request;
    request.source = plain_video("source.mkv");
    request.distorted = plain_video("test.mkv");
    for (VideoInfo* video : {&request.source, &request.distorted}) {
        video->duration = seconds;
        video->nb_frames = static_cast<long long>(seconds * 24);
    }
    request.options.crop_mode = CropMode::none;
    return request;
}

const VshipDevice test_gpu{"cuda", "test GPU", 0, "5.1.2", GpuVendor::nvidia};

// Without a GPU Vship can use, SSIMULACRA2 goes to the CPU, and CVVDP,
// which runs on the GPU only, fails with the reason; alone, CVVDP fails the
// task. Said as a GPU fallback only where the GPU's check failed.
TEST(PerceptualRouting, WithoutAGpuCvvdpFailsAndTheOthersRunOnTheCpu) {
    Routed routed;
    PerceptualRoutes routes = stand_in_routes(
        routed, std::nullopt, [](const auto&, const auto&) -> PerceptualTaskOutput { throw std::logic_error("GPU"); },
        [](const auto&, const auto&) { return scored("ssimulacra2", 80.0f, "cpu"); });
    const PerceptualRequest request = routed_request();
    const PerceptualTaskOutput output =
        run_perceptual_task(request, {"ssimulacra2", "cvvdp"}, false, recording_hooks(routed), CancelToken(), routes);
    EXPECT_EQ(routed.cpu, (std::vector<std::string>{"ssimulacra2"}));
    EXPECT_TRUE(output.metrics.has("ssimulacra2"));
    ASSERT_NE(failure_of(output.failures, "cvvdp"), nullptr);
    EXPECT_EQ(*failure_of(output.failures, "cvvdp"),
              "CVVDP needs a GPU that Vship can use, and could not use one: no supported GPU");
    EXPECT_EQ(routed.statuses,
              (std::vector<std::string>{"Vship GPU unavailable (no supported GPU); using CPU reference metrics\xE2\x80\xA6"}));
    EXPECT_EQ(routed.kinds, (std::vector<StatusKind>{StatusKind::step}));
    EXPECT_EQ(routed.restarts, (std::vector<Restart>{Restart::no_gpu}));
    EXPECT_EQ(routed.events, (std::vector<std::string>{"cpu: ssimulacra2"}));

    routes.gpu_check_failed = [](VshipBuild) { return true; };
    Routed failed_check;
    run_perceptual_task(request, {"ssimulacra2"}, false, recording_hooks(failed_check), CancelToken(), routes);
    EXPECT_EQ(failed_check.kinds, (std::vector<StatusKind>{StatusKind::gpu_perceptual_failed}));

    try {
        run_perceptual_task(request, {"cvvdp"}, false, recording_hooks(routed), CancelToken(), routes);
        ADD_FAILURE() << "CVVDP alone did not fail";
    } catch (const PerceptualRunError& error) {
        EXPECT_EQ(std::string(error.what()),
                  "CVVDP needs a GPU that Vship can use, and could not use one: no supported GPU");
    }
}

TEST(PerceptualRouting, CpuMetricsShareOnePassAndReportBothScoresTogether) {
    Routed routed;
    std::vector<std::vector<std::string>> calls;
    PerceptualRoutes routes = stand_in_routes(
        routed, std::nullopt, [](const auto&, const auto&) -> PerceptualTaskOutput { throw std::logic_error("GPU"); },
        [&calls](const std::vector<std::string>& keys, const ProgressCallback& on_progress) {
            calls.push_back(keys);
            on_progress(10, 10);
            auto result = scored(keys.front(), 80.0f, "cpu");
            result.metrics.add_all(scored(keys.back(), 1.0f, "cpu").metrics);
            return result;
        });
    PerceptualHooks hooks = recording_hooks(routed);
    std::vector<std::string> passes;
    hooks.on_pass = [&passes](int number, int count, const std::vector<std::string>& keys) {
        passes.push_back(std::to_string(number) + "/" + std::to_string(count) + " " + keys.front());
    };
    std::vector<std::vector<std::string>> shown;
    hooks.on_pass_done = [&shown](const PerceptualTaskOutput& output) { shown.push_back(output.metrics.keys()); };
    const PerceptualTaskOutput output =
        run_perceptual_task(routed_request(), {"ssimulacra2", "butteraugli"}, false, hooks, CancelToken(), routes);
    EXPECT_EQ(calls, (std::vector<std::vector<std::string>>{{"ssimulacra2", "butteraugli"}}));
    EXPECT_EQ(output.metrics.keys(), (std::vector<std::string>{"ssimulacra2", "butteraugli"}));
    EXPECT_EQ(output.compared_frame_count, 1);
    EXPECT_EQ(passes, (std::vector<std::string>{"1/1 ssimulacra2"}));
    EXPECT_EQ(shown, calls);
    EXPECT_EQ(routed.events, (std::vector<std::string>{"cpu: ssimulacra2, butteraugli", "10/10"}));
}

// The GPU failed two metrics, and then the CPU one of them, the first or the second: the other's scores stay, and the
// GPU's.
TEST(PerceptualRouting, AMetricThatFailsOnTheCpuLeavesTheOthersTheirScores) {
    for (const std::string fails : {"ssimulacra2", "butteraugli"}) {
        const std::string other = fails == "ssimulacra2" ? "butteraugli" : "ssimulacra2";
        Routed routed;
        const PerceptualRoutes routes = stand_in_routes(
            routed, test_gpu,
            [](const auto&, const auto&) {
                PerceptualTaskOutput output = scored("cvvdp", 9.4f, "gpu");
                output.failures = {{"ssimulacra2", "out of memory"}, {"butteraugli", "out of memory"}};
                return output;
            },
            [&fails](const std::vector<std::string>& keys, const ProgressCallback&) {
                if (keys.size() == 2 || keys.front() == fails) {
                    throw PerceptualRunError("its scorer ended");
                }
                return scored(keys.front(), 80.0f, "cpu");
            });
        const PerceptualTaskOutput output =
            run_perceptual_task(routed_request(), {"ssimulacra2", "butteraugli", "cvvdp"}, false,
                                recording_hooks(routed), CancelToken(), routes);
        EXPECT_TRUE(output.metrics.has("cvvdp") && output.metrics.has(other)) << fails;
        EXPECT_EQ(output.failures, (PerceptualFailures{{fails,
                                                        "GPU scoring failed (out of memory); the CPU retry "
                                                        "failed too: its scorer ended"}}));
    }
}

// The GPU is asked for under the run's own token, so that the run's Cancel
// ends a check of the GPU asked for again inside the run (a copy of a token
// shares its Cancel).
TEST(PerceptualRouting, TheGpuIsAskedForUnderTheRunsToken) {
    Routed routed;
    const PerceptualRoutes routes = stand_in_routes(
        routed, test_gpu, [](const auto&, const auto&) { return scored("ssimulacra2", 91.0f, "gpu"); },
        [](const auto&, const auto&) -> PerceptualTaskOutput { throw std::logic_error("CPU"); });
    const CancelToken run;
    run_perceptual_task(routed_request(), {"ssimulacra2"}, false, recording_hooks(routed), run, routes);
    ASSERT_TRUE(routed.probe_cancel.has_value());
    routed.probe_cancel->cancel();
    EXPECT_TRUE(run.cancelled());
}

// Each metric runs where it is set to, the CPU's with the black bars the GPU
// task found; each stage's progress is its own, the CPU's from 0 once it is
// told which metrics it takes; and a choice of the CPU alone does not probe
// the GPU.
TEST(PerceptualRouting, EachMetricRunsWhereItIsSet) {
    Routed routed;
    const PerceptualRoutes routes = stand_in_routes(
        routed, test_gpu,
        [](const auto&, const PerceptualHooks& hooks) {
            hooks.on_progress(1, 1);
            return scored("ssimulacra2", 91.0f, "gpu");
        },
        [](const auto&, const ProgressCallback& on_progress) {
            on_progress(1, 1);
            return scored("butteraugli", 0.2f, "cpu");
        });
    PerceptualRequest request = routed_request();
    request.backends = {{"ssimulacra2", Device::gpu}, {"butteraugli", Device::cpu}};
    const PerceptualTaskOutput output = run_perceptual_task(request, {"ssimulacra2", "butteraugli"}, false,
                                                            recording_hooks(routed), CancelToken(), routes);
    EXPECT_EQ(routed.gpu, (std::vector<std::string>{"ssimulacra2"}));
    EXPECT_EQ(routed.cpu, (std::vector<std::string>{"butteraugli"}));
    EXPECT_TRUE(routed.cpu_crops.has_value());
    EXPECT_EQ(output.metrics.keys(), (std::vector<std::string>{"ssimulacra2", "butteraugli"}));
    EXPECT_EQ(output.metrics.frame("ssimulacra2")->provenance.compute_backend, "gpu");
    EXPECT_EQ(output.metrics.frame("butteraugli")->provenance.compute_backend, "cpu");
    EXPECT_EQ(routed.events, (std::vector<std::string>{"1/1", "cpu: butteraugli", "1/1"}));

    Routed cpu_only;
    const PerceptualRoutes cpu_routes = stand_in_routes(
        cpu_only, test_gpu, [](const auto&, const auto&) -> PerceptualTaskOutput { throw std::logic_error("GPU"); },
        [](const auto&, const auto&) { return scored("butteraugli", 0.2f, "cpu"); });
    run_perceptual_task(request, {"butteraugli"}, false, recording_hooks(cpu_only), CancelToken(), cpu_routes);
    EXPECT_FALSE(cpu_only.probed);
    EXPECT_FALSE(cpu_only.cpu_crops.has_value());  // the CPU task finds the black bars itself
}

// A metric that failed on Vship-fast while CVVDP finished is calculated
// again with stock Vship 5.1.2 where it is bundled, and on the CPU where it
// is not or fails too, however long the video (two hours here).
TEST(PerceptualRouting, AMetricThatFailedOnTheGpuMovesToVship51ThenToTheCpuAtAnyLength) {
    const auto failed_ssimulacra2 = [](const auto&, const auto&) {
        PerceptualTaskOutput output = scored("cvvdp", 9.4f, "gpu");
        output.failures = {{"ssimulacra2", "Vship SSIMULACRA2 failed: out of memory"}};
        return output;
    };
    const auto on_cpu = [](const auto&, const auto&) { return scored("ssimulacra2", 80.0f, "cpu"); };
    const std::string on_vship51 = "SSIMULACRA2 failed on the GPU; calculating it with stock Vship\xE2\x80\xA6";
    const std::string to_cpu = "SSIMULACRA2 failed on the GPU; calculating it on the CPU\xE2\x80\xA6";
    for (const std::string vship51 : {"not bundled", "scores", "fails"}) {
        SCOPED_TRACE(vship51);
        Routed routed;
        std::function<PerceptualTaskOutput(const std::vector<std::string>&)> stock;
        if (vship51 == "scores") {
            stock = [](const auto&) { return scored("ssimulacra2", 81.0f, "gpu"); };
        } else if (vship51 == "fails") {
            stock = [](const auto&) -> PerceptualTaskOutput { throw VshipUnavailableError("device lost"); };
        }
        const PerceptualRoutes routes = stand_in_routes(routed, test_gpu, failed_ssimulacra2, on_cpu, stock);
        const PerceptualTaskOutput output = run_perceptual_task(
            routed_request(7200.0), {"ssimulacra2", "cvvdp"}, false, recording_hooks(routed), CancelToken(), routes);
        EXPECT_TRUE(output.metrics.has("cvvdp"));
        EXPECT_TRUE(output.failures.empty());
        const std::string backend = output.metrics.frame("ssimulacra2")->provenance.compute_backend;
        if (vship51 == "scores") {
            EXPECT_EQ(routed.vship51, (std::vector<std::string>{"ssimulacra2"}));
            EXPECT_TRUE(routed.cpu.empty());
            EXPECT_EQ(backend, "gpu");
            EXPECT_EQ(routed.statuses, (std::vector<std::string>{on_vship51}));
        } else {
            EXPECT_EQ(routed.cpu, (std::vector<std::string>{"ssimulacra2"}));
            EXPECT_EQ(backend, "cpu");
            EXPECT_EQ(routed.statuses.back(), to_cpu);
        }
        EXPECT_EQ(std::count(routed.restarts.begin(), routed.restarts.end(), Restart::gpu_error),
                  std::ssize(routed.restarts));  // the line says so for each
    }
}

// When Vship-fast's task fails, stock Vship 5.1.2 calculates its metrics
// again where it is bundled; where it is not, fails too, or is what failed
// (on a GPU only 5.1.2 found, which is said, or with 5.1.2 chosen for the
// video, which is not), the CPU calculates what it can, however long the
// video, and CVVDP fails with the GPU's reason, which does not blame the GPU.
TEST(PerceptualRouting, AFailedGpuTaskMovesToVship51ThenToTheCpuAtAnyLength) {
    const auto frame_rates = [](const auto&, const auto&) -> PerceptualTaskOutput {
        throw PerceptualRunError("the frame rates differ");
    };
    const auto on_cpu = [](const auto&, const auto&) { return scored("ssimulacra2", 80.0f, "cpu"); };
    for (const std::string vship51 : {"not bundled", "scores", "fails", "found the GPU", "chosen"}) {
        SCOPED_TRACE(vship51);
        Routed routed;
        std::function<PerceptualTaskOutput(const std::vector<std::string>&)> stock;
        if (vship51 == "scores" || vship51 == "found the GPU" || vship51 == "chosen") {
            stock = [](const auto&) {
                PerceptualTaskOutput output = scored("ssimulacra2", 81.0f, "gpu");
                output.metrics.add_all(scored("cvvdp", 9.4f, "gpu").metrics);
                return output;
            };
        } else if (vship51 == "fails") {
            stock = [](const auto&) -> PerceptualTaskOutput { throw PerceptualRunError("the frame rates differ"); };
        }
        PerceptualRequest request = routed_request(7200.0);
        VshipDevice gpu = test_gpu;
        gpu.build = vship51 == "found the GPU" || vship51 == "chosen" ? VshipBuild::stock : VshipBuild::fast;
        if (vship51 == "found the GPU") {
            gpu.fast_failure = "a shader failed";
        } else if (vship51 == "chosen") {
            request.options.vship_build = VshipBuild::stock;  // 5.1.2's own probe found the GPU
        }
        const PerceptualRoutes routes = stand_in_routes(routed, gpu, frame_rates, on_cpu, stock);
        const PerceptualTaskOutput output = run_perceptual_task(request, {"ssimulacra2", "cvvdp"}, false,
                                                                recording_hooks(routed), CancelToken(), routes);
        EXPECT_EQ(routed.build, request.options.vship_build);
        // Each says that it starts over but the check's failure, said before anything has begun
        EXPECT_EQ(std::count(routed.restarts.begin(), routed.restarts.end(), Restart::gpu_error),
                  std::ssize(routed.restarts) - (vship51 == "found the GPU" ? 1 : 0));
        EXPECT_EQ(routed.vship51.empty(), vship51 == "not bundled" || gpu.build != VshipBuild::fast);
        if (vship51 == "found the GPU") {
            // Vship-fast's failed check is said first, as a GPU fallback.
            EXPECT_EQ(routed.statuses.front(), "VideoMetricsLab's own Vship could not use the GPU (a shader failed); "
                                               "calculating SSIMULACRA2 and CVVDP with stock Vship\xE2\x80\xA6");
            EXPECT_EQ(routed.kinds.front(), StatusKind::gpu_perceptual_failed);
        }
        if (!routed.vship51.empty()) {
            EXPECT_EQ(routed.vship51, (std::vector<std::string>{"ssimulacra2", "cvvdp"}));
            EXPECT_EQ(routed.statuses.front(), "VideoMetricsLab's own Vship failed (the frame rates differ); "
                                               "calculating SSIMULACRA2 and CVVDP with stock Vship\xE2\x80\xA6");
        }
        if (vship51 == "scores") {
            EXPECT_TRUE(routed.cpu.empty());
            EXPECT_TRUE(output.failures.empty());
            EXPECT_TRUE(output.metrics.has("cvvdp"));
            continue;
        }
        EXPECT_EQ(routed.cpu, (std::vector<std::string>{"ssimulacra2"}));
        EXPECT_TRUE(output.metrics.has("ssimulacra2"));
        ASSERT_NE(failure_of(output.failures, "cvvdp"), nullptr);
        EXPECT_EQ(*failure_of(output.failures, "cvvdp"), "CVVDP could not be calculated: the frame rates differ");
        EXPECT_EQ(routed.statuses.back(),
                  "Vship GPU compute failed (the frame rates differ); using CPU reference metrics\xE2\x80\xA6");
    }
}

// A film grain refusal is final: a GPU task refused is not made again with
// stock Vship 5.1.2 or on the CPU, a metric refused by 5.1.2 is not taken to
// the CPU, and what the GPU scored stays when the CPU refuses its metrics.
TEST(PerceptualRouting, AFilmGrainRefusalIsFinal) {
    const auto refused = [](const auto&...) -> PerceptualTaskOutput { throw FilmGrainRefusal("refused"); };
    const auto on_cpu = [](const auto&, const auto&) { return scored("ssimulacra2", 80.0f, "cpu"); };
    const auto stock = [](const auto&) { return scored("ssimulacra2", 81.0f, "gpu"); };
    Routed routed;
    EXPECT_THROW(run_perceptual_task(routed_request(), {"ssimulacra2", "cvvdp"}, false, recording_hooks(routed),
                                     CancelToken(), stand_in_routes(routed, test_gpu, refused, on_cpu, stock)),
                 FilmGrainRefusal);
    EXPECT_TRUE(routed.vship51.empty());
    EXPECT_TRUE(routed.cpu.empty());

    const auto failed_ssimulacra2 = [](const auto&, const auto&) {
        PerceptualTaskOutput output = scored("cvvdp", 9.4f, "gpu");
        output.failures = {{"ssimulacra2", "Vship SSIMULACRA2 failed: out of memory"}};
        return output;
    };
    Routed by_vship51;
    PerceptualTaskOutput output =
        run_perceptual_task(routed_request(), {"ssimulacra2", "cvvdp"}, false, recording_hooks(by_vship51),
                            CancelToken(), stand_in_routes(by_vship51, test_gpu, failed_ssimulacra2, on_cpu, refused));
    EXPECT_EQ(by_vship51.vship51, (std::vector<std::string>{"ssimulacra2"}));
    EXPECT_TRUE(by_vship51.cpu.empty());
    EXPECT_TRUE(output.metrics.has("cvvdp"));
    ASSERT_NE(failure_of(output.failures, "ssimulacra2"), nullptr);
    EXPECT_EQ(*failure_of(output.failures, "ssimulacra2"), "refused");

    Routed by_cpu;
    PerceptualRequest request = routed_request();
    request.backends = {{"ssimulacra2", Device::cpu}};
    output = run_perceptual_task(
        request, {"ssimulacra2", "cvvdp"}, false, recording_hooks(by_cpu), CancelToken(),
        stand_in_routes(by_cpu, test_gpu, [](const auto&, const auto&) { return scored("cvvdp", 9.4f, "gpu"); },
                        refused));
    EXPECT_TRUE(output.metrics.has("cvvdp"));
    ASSERT_NE(failure_of(output.failures, "ssimulacra2"), nullptr);
    EXPECT_EQ(*failure_of(output.failures, "ssimulacra2"), "refused");
}

// A cancelled GPU task does not start the CPU's.
TEST(PerceptualRouting, CancellingDoesNotStartTheCpu) {
    Routed routed;
    const PerceptualRoutes routes = stand_in_routes(
        routed, test_gpu, [](const auto&, const auto&) -> PerceptualTaskOutput { throw Cancelled(); },
        [](const auto&, const auto&) { return scored("ssimulacra2", 80.0f, "cpu"); });
    EXPECT_THROW(run_perceptual_task(routed_request(), {"ssimulacra2"}, false, recording_hooks(routed), CancelToken(),
                                     routes),
                 Cancelled);
    EXPECT_TRUE(routed.cpu.empty());
}

// A Vship pass whose FFmpeg failed to give it the frames is made once more
// the same way, saying so; a second such failure, or another kind of
// failure, is the pass's own, for the next Vship or the CPU.
TEST(PerceptualRouting, APassWhoseInputFailedIsMadeOnceMore) {
    std::vector<std::string> statuses;
    const StatusCallback on_status = [&statuses](const RunStatus& status) {
        statuses.push_back(status.text);
        EXPECT_EQ(status.restart, Restart::read_problem);
    };
    int attempts = 0;
    // A pass that fails `failures` times with `error`, then gives its score.
    const auto pass = [&attempts](int failures, const std::exception_ptr& error) {
        return [&attempts, failures, error](bool) {
            if (++attempts <= failures) {
                std::rethrow_exception(error);
            }
            return scored("cvvdp", 9.5f, "gpu");
        };
    };
    const auto input_error = std::make_exception_ptr(VshipInputError("FFmpeg ended partway through a frame."));
    const PerceptualTaskOutput output = remade_vship_pass(pass(1, input_error), on_status, CancelToken());
    EXPECT_EQ(attempts, 2);
    EXPECT_TRUE(output.metrics.has("cvvdp"));
    EXPECT_EQ(statuses, (std::vector<std::string>{
                            "Reading the videos failed (FFmpeg ended partway through a frame); trying again\xE2\x80\xA6"}));
    attempts = 0;
    EXPECT_THROW(remade_vship_pass(pass(2, input_error), on_status, CancelToken()), VshipInputError);
    EXPECT_EQ(attempts, 2);
    attempts = 0;
    const auto gpu_error = std::make_exception_ptr(VshipUnavailableError("Vship CVVDP failed"));
    EXPECT_THROW(remade_vship_pass(pass(1, gpu_error), on_status, CancelToken()), VshipUnavailableError);
    EXPECT_EQ(attempts, 1);
    attempts = 0;
    const auto refusal = std::make_exception_ptr(FilmGrainRefusal("VideoMetricsLab could not decode its pictures"));
    EXPECT_THROW(remade_vship_pass(pass(1, refusal), on_status, CancelToken()), FilmGrainRefusal);
    EXPECT_EQ(attempts, 1);
}

// Each decoding failure of a Vship pass, faked: its log-free side effects (each status's text and kind, the
// run's switches) and how the pass is made again. A seek refused: range seeks off, the same decoders from the
// start. vvdec-vulkan failed: VVdeC on the CPU, vvdec-vulkan off; failing again, it ends the pass. A GPU decoder
// failed: FFmpeg decodes, the GPU's decoding distrusted; the app's own decoder failed: FFmpeg decodes, the GPU
// still trusted. A decoder that says its packets repeat timestamps does not refuse the pair here, unlike in the
// other passes. A failure where FFmpeg decoded already is the pass's own.
TEST(PerceptualRouting, EachDecodingFailureOfAVshipPassHasItsStatusesAndSwitches) {
    const test::DecodingTrusted trusted;
    std::vector<std::pair<std::string, StatusKind>> statuses;
    const StatusCallback on_status = [&statuses](const RunStatus& status) {
        statuses.emplace_back(status.text, status.kind);
        if (status.kind == StatusKind::decoder_fallback) {
            EXPECT_EQ(status.restart, Restart::other_decoder);
        }
    };
    std::vector<bool> natives;
    // A pass that fails once with `error`, then gives its score.
    const auto failing_once = [&natives](const std::exception_ptr& error) {
        return [&natives, error](bool native) {
            natives.push_back(native);
            if (natives.size() == 1) {
                std::rethrow_exception(error);
            }
            return scored("cvvdp", 9.5f, "gpu");
        };
    };
    const auto run = [&](const std::exception_ptr& error, bool native_first = true) {
        statuses.clear();
        natives.clear();
        trust_gpu_decoding();
        return remade_vship_pass(failing_once(error), on_status, CancelToken(), native_first);
    };

    EXPECT_TRUE(run(std::make_exception_ptr(SeekRefused("the seek landed late"))).metrics.has("cvvdp"));
    EXPECT_EQ(natives, (std::vector<bool>{true, true}));
    EXPECT_TRUE(statuses.empty());
    EXPECT_TRUE(range_seek_turned_off());
    EXPECT_FALSE(gpu_decoding_distrusted());

    static_cast<void>(run(std::make_exception_ptr(
        GpuDecodeFailedError("vvdec-vulkan lost its device.", std::string(vvdec_decoder), true))));
    EXPECT_EQ(natives, (std::vector<bool>{true, true}));
    EXPECT_EQ(statuses,
              (std::vector<std::pair<std::string, StatusKind>>{
                  {"GPU decoding failed (vvdec-vulkan lost its device); decoding with VVdeC on the CPU instead\xE2\x80\xA6",
                   StatusKind::decoder_fallback},
                  {"vvdec-vulkan lost its device.", StatusKind::vvdec_off}}));
    EXPECT_TRUE(vvdec_turned_off());
    EXPECT_FALSE(range_seek_turned_off());
    EXPECT_FALSE(gpu_decoding_distrusted());

    static_cast<void>(run(std::make_exception_ptr(
        GpuDecodeFailedError("frame 12 did not decode", std::string(nvidia_decoder), true))));
    EXPECT_EQ(natives, (std::vector<bool>{true, false}));
    EXPECT_EQ(statuses, (std::vector<std::pair<std::string, StatusKind>>{
                            {"GPU decoding failed (frame 12 did not decode); decoding through FFmpeg instead\xE2\x80\xA6",
                             StatusKind::decoder_fallback},
                            {"frame 12 did not decode", StatusKind::gpu_decoder_failed}}));
    EXPECT_TRUE(gpu_decoding_distrusted());
    EXPECT_FALSE(vvdec_turned_off());

    static_cast<void>(run(std::make_exception_ptr(GpuDecodeFailedError(
        "the video's packets repeat timestamps", std::string(software_decoder), false,
        DecodeFailure::timestamps_repeat))));
    EXPECT_EQ(natives, (std::vector<bool>{true, false}));
    EXPECT_EQ(statuses,
              (std::vector<std::pair<std::string, StatusKind>>{
                  {"Decoding in VideoMetricsLab failed (the video's packets repeat timestamps); decoding through FFmpeg "
                   "instead\xE2\x80\xA6",
                   StatusKind::decoder_fallback}}));
    EXPECT_FALSE(gpu_decoding_distrusted());

    EXPECT_THROW(run(std::make_exception_ptr(GpuDecodeFailedError("frame 3 did not decode")), false),
                 VshipUnavailableError);
    EXPECT_EQ(natives, (std::vector<bool>{false}));
    EXPECT_TRUE(statuses.empty());

    natives.clear();
    const auto vvdec_failing_twice = [&natives](bool native) {
        natives.push_back(native);
        if (natives.size() <= 2) {
            throw GpuDecodeFailedError("vvdec-vulkan lost its device.", std::string(vvdec_decoder), true);
        }
        return scored("cvvdp", 9.5f, "gpu");
    };
    EXPECT_THROW(remade_vship_pass(vvdec_failing_twice, on_status, CancelToken()), VshipUnavailableError);
    EXPECT_EQ(natives, (std::vector<bool>{true, true}));
}

// A task whose GPU video decoding is found wrong while it runs (maybe by another video) is scored again with its
// videos decoded on the CPU, said once, where FFmpeg decoded them on the GPU, which checks no picture, or where its
// black bars are others found from the CPU's pictures; one that starts after it was found wrong decodes on the CPU at
// once. What the app's decoders gave it to the end stands.
TEST(PerceptualRouting, ATaskWhoseGpuDecodingIsFoundWrongIsScoredAgainOnTheCpu) {
    const test::DecodingTrusted trusted;
    Routed routed;
    PerceptualRoutes routes = stand_in_routes(
        routed, test_gpu, [](const auto&, const auto&) { return scored("ssimulacra2", 80.0f, "gpu"); },
        [](const auto&, const auto&) { return scored("ssimulacra2", 80.0f, "cpu"); });
    std::vector<bool> gpu_decoded;  // whether each run's request decoded on the GPU
    bool by_ffmpeg = true;
    routes.run_gpu = [&](const PerceptualRequest& request, const std::vector<std::string>&, const VshipDevice&,
                         const CropPair&, bool, const PerceptualHooks& hooks, const CancelToken&) {
        gpu_decoded.push_back(request.options.gpu_decode);
        if (by_ffmpeg && request.options.gpu_decode) {
            note_ffmpeg_gpu_decoding({"cuda", std::nullopt}, hooks.on_status);
        }
        distrust_gpu_decoding("NVIDIA's decoder gave a wrong picture.");
        return scored("ssimulacra2", 80.0f, "gpu");
    };
    PerceptualRequest request = routed_request();
    request.options.gpu_decode = true;
    request.options.crop_mode = CropMode::automatic;  // its black bars may be found from the GPU's pictures
    const std::string off =
        "The GPU's video decoding failed (NVIDIA's decoder gave a wrong picture); the videos were decoded on the "
        "CPU\xE2\x80\xA6";
    const auto said_off = [&routed] {
        return std::count(routed.kinds.begin(), routed.kinds.end(), StatusKind::gpu_decoding_off);
    };
    PerceptualHooks hooks = recording_hooks(routed);
    int dropped = 0;  // its passes' scores so far, before it is made again
    hooks.on_scores_dropped = [&] { dropped += gpu_decoded.size() == 1 ? 1 : 0; };
    const auto run = [&] { return run_perceptual_task(request, {"ssimulacra2"}, false, hooks, CancelToken(), routes); };
    EXPECT_TRUE(run().metrics.has("ssimulacra2"));
    EXPECT_EQ(dropped, 1);
    EXPECT_EQ(gpu_decoded, (std::vector<bool>{true, false}));
    EXPECT_EQ(said_off(), 1);
    EXPECT_NE(std::find(routed.statuses.begin(), routed.statuses.end(), off), routed.statuses.end());

    gpu_decoded.clear();
    routed = Routed{};
    static_cast<void>(
        run_perceptual_task(request, {"ssimulacra2"}, false, recording_hooks(routed), CancelToken(), routes));
    EXPECT_EQ(gpu_decoded, (std::vector<bool>{false}));
    EXPECT_EQ(said_off(), 1);

    by_ffmpeg = false;
    for (const std::optional<CropBox>& found_again :
         {std::optional<CropBox>(), std::optional(CropBox{1920, 800, 0, 140})}) {
        trust_gpu_decoding();
        gpu_decoded.clear();
        dropped = 0;
        routes.find_crops = [&gpu_decoded, &found_again](const auto&, const auto&, const auto&) {
            return gpu_decoded.empty() ? CropPair{} : CropPair{found_again, std::nullopt};
        };
        static_cast<void>(run());
        EXPECT_EQ(dropped, found_again ? 1 : 0);
        EXPECT_EQ(gpu_decoded.size(), found_again ? 2u : 1u);
    }
}

// A task that FFmpeg's rebuilt filters stop (a video's picture size changes
// partway through) is made again with the video the stop names scaled, the
// test video to the source's width at its own shape, the source to its own
// size. Where none is named, the test video is tried, then the source alone,
// then both, and a fourth stop fails the task, without another route scoring
// it. A video found to change in a task that finished is scaled from the
// start of its later tasks.
TEST(PerceptualRouting, AVideoWhoseSizeChangesIsScoredAtOneSize) {
    using Scaled = std::optional<std::pair<int, int>>;
    std::vector<std::pair<Scaled, Scaled>> asked;  // each GPU run's source and test video, as marked
    int stops = 0;
    std::optional<std::filesystem::path> named;  // the video each stop names
    Routed routed;
    PerceptualRoutes routes = stand_in_routes(
        routed, test_gpu, nullptr, [](const auto&, const auto&) { return scored("ssimulacra2", 80.0f, "cpu"); });
    routes.run_gpu = [&asked, &stops, &named](const PerceptualRequest& request, const std::vector<std::string>&,
                                              const VshipDevice&, const CropPair&, bool, const PerceptualHooks&,
                                              const CancelToken&) {
        asked.emplace_back(request.source.scaled_to, request.distorted.scaled_to);
        if (static_cast<int>(asked.size()) <= stops) {
            throw VideoSizeChanged(named);
        }
        return scored("ssimulacra2", 70.0f, "gpu");
    };
    // Each case with videos of its own: the videos found to change are this
    // process's.
    const auto task = [&](const std::string& name, int stopped, bool source_named = false) {
        PerceptualRequest request = routed_request();
        request.source.path = name + "-source.mkv";
        request.distorted.path = name + "-test.mkv";
        request.distorted.width = 1280;
        request.distorted.height = 534;
        asked.clear();
        stops = stopped;
        named = source_named ? std::optional(request.source.path) : std::nullopt;
        return run_perceptual_task(request, {"ssimulacra2"}, false, recording_hooks(routed), CancelToken(), routes);
    };
    const Scaled test_size = std::pair(1920, 802);  // 534 * 1920 / 1280 = 801, made even
    const Scaled source_size = std::pair(1920, 1080);
    EXPECT_TRUE(task("once", 1).metrics.has("ssimulacra2"));
    EXPECT_EQ(asked, (std::vector<std::pair<Scaled, Scaled>>{{std::nullopt, std::nullopt}, {std::nullopt, test_size}}));
    task("once", 0);
    EXPECT_EQ(asked, (std::vector<std::pair<Scaled, Scaled>>{{std::nullopt, test_size}}));
    task("twice", 2);
    EXPECT_EQ(asked, (std::vector<std::pair<Scaled, Scaled>>{
                         {std::nullopt, std::nullopt}, {std::nullopt, test_size}, {source_size, std::nullopt}}));
    task("twice", 0);  // the source, which changes, alone
    EXPECT_EQ(asked, (std::vector<std::pair<Scaled, Scaled>>{{source_size, std::nullopt}}));
    task("named", 1, true);
    EXPECT_EQ(asked,
              (std::vector<std::pair<Scaled, Scaled>>{{std::nullopt, std::nullopt}, {source_size, std::nullopt}}));
    try {
        task("always", 4);
        ADD_FAILURE() << "a task stopped with both videos scaled did not fail";
    } catch (const PerceptualRunError& error) {
        EXPECT_EQ(std::string(error.what()), size_change_unfixed);
    }
    EXPECT_EQ(asked, (std::vector<std::pair<Scaled, Scaled>>{{std::nullopt, std::nullopt},
                                                            {std::nullopt, test_size},
                                                            {source_size, std::nullopt},
                                                            {source_size, test_size}}));
    task("always", 0);  // nothing noted by a task that failed
    EXPECT_EQ(asked, (std::vector<std::pair<Scaled, Scaled>>{{std::nullopt, std::nullopt}}));
    EXPECT_TRUE(routed.cpu.empty());
}

// Two pictures of different shapes are refused, as FFmpeg's metrics refuse
// them (they were scored stretched), black bars kept or not; one rounded to
// an even size still compares.
TEST(PerceptualRouting, PicturesOfDifferentShapesAreRefused) {
    const VideoInfo source = plain_video("source.mkv");
    VideoInfo squeezed = plain_video("test.mkv");
    squeezed.width = 1440;
    EXPECT_THROW(resolve_crops("ffmpeg", source, squeezed, CropChoice(CropMode::none), "bicubic", CancelToken(), nullptr),
                 PerceptualRunError);
    VideoInfo rounded = plain_video("test.mkv");
    rounded.width = 1918;
    EXPECT_NO_THROW(resolve_crops("ffmpeg", source, rounded, CropChoice(CropMode::none), "bicubic", CancelToken(), nullptr));
}

TEST(StructuralScheduling, SharedHdrPassFitsEightFrameWorkersAndShrinksUnderPressure) {
    const std::vector<std::string> keys{"hdr_psnr", "hdr_ssim", "hdr_ms_ssim"};
    const auto schedule = in_app_schedule(3840, 2160, keys, 8, std::nullopt);
    EXPECT_EQ(schedule.workers, 8u);
    EXPECT_EQ(schedule.threads, 1u);
    EXPECT_EQ(in_app_schedule(3840, 2160, keys, 16, std::nullopt).workers, 12u);
    EXPECT_EQ(in_app_schedule(3840, 2160, keys, 24, std::nullopt).workers, 18u);
    EXPECT_EQ(in_app_schedule(3840, 2160, keys, 8, 1).workers, 1u);
}

}  // namespace
}  // namespace vml
