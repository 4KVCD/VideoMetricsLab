// VMAF on the GPU's own parts: which runs it takes, and the reading of
// FFmpeg's frames from a pipe as YUV4MPEG.
#include "vml/gpu_vmaf.h"

#include <gtest/gtest.h>
#include <libvmaf/picture.h>
#include <nlohmann/json.hpp>

#include <future>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <fstream>
#else
#include <unistd.h>
#endif

#include "ffmpeg_run_parts.h"
#include "test_data.h"
#include "test_scopes.h"
#include "vml/gpu_decoders.h"
#include "vml/gpu_frames.h"
#include "vml/gpu_plan.h"
#include "vml/model_select.h"
#include "vml/pair_job.h"
#include "vml/platform/paths.h"
#include "vml/platform/system.h"
#include "vml/vmaf_v1_gpu.h"

namespace vml {
namespace {

// The end of `reader`'s pipe FFmpeg writes to, as FFmpeg has it: opened as a
// file on Windows, inherited elsewhere. Closed when it goes.
class Writer {
public:
    explicit Writer(StreamReader& reader)
#ifdef _WIN32
        : pipe_(reader.path(), std::ios::binary) {
        EXPECT_TRUE(pipe_.is_open());
    }
#else
        : descriptor_(reader.take_writer()) {
        EXPECT_GE(descriptor_, 0);
    }
    ~Writer() { close(descriptor_); }
#endif
    Writer(const Writer&) = delete;
    Writer& operator=(const Writer&) = delete;

    void write_all(const std::string& bytes) {
#ifdef _WIN32
        pipe_.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        pipe_.flush();
#else
        std::size_t written = 0;
        while (written < bytes.size()) {
            const ssize_t count = write(descriptor_, bytes.data() + written, bytes.size() - written);
            ASSERT_GT(count, 0);
            written += static_cast<std::size_t>(count);
        }
#endif
    }

private:
#ifdef _WIN32
    std::ofstream pipe_;
#else
    int descriptor_;
#endif
};

// Writes `bytes` to `reader`'s pipe as FFmpeg does, on a thread that the
// answer waits for as it goes (a std::thread would end the program where a
// failed ASSERT leaves the test before its join).
std::future<void> write_to(StreamReader& reader, std::string bytes) {
    return std::async(std::launch::async, [&reader, bytes = std::move(bytes)] { Writer(reader).write_all(bytes); });
}

// A YUV4MPEG stream as FFmpeg's yuv4mpegpipe writes it, of 4x2 8-bit 4:2:0
// frames (12 bytes each), the first byte of frame N being N.
std::string stream_of(int frames) {
    std::string stream = "YUV4MPEG2 W4 H2 F120:1 Ip A1:1 C420jpeg XYSCSS=420JPEG\n";
    for (int n = 0; n < frames; ++n) {
        stream += "FRAME\n";
        stream += static_cast<char>(n);
        stream += std::string(11, '\x7f');
    }
    return stream;
}

std::string read_error(StreamReader& reader) {
    try {
        while (std::vector<std::uint8_t>* frame = reader.pull()) {
            reader.release(frame);
        }
    } catch (const LibvmafError& error) {
        return error.what();
    }
    return "";
}

void expect_pipe_frames(StreamReader& reader, const std::string& bytes, int count) {
    reader.start();
    const auto writer = write_to(reader, bytes);
    for (int n = 0; n < count; ++n) {
        std::vector<std::uint8_t>* frame = reader.pull();
        ASSERT_NE(frame, nullptr) << "frame " << n;
        ASSERT_EQ(frame->size(), 12u);
        EXPECT_EQ((*frame)[0], n);
        EXPECT_EQ((*frame)[11], 0x7f);
        reader.release(frame);
    }
    writer.wait();
    reader.ffmpeg_ended();
    EXPECT_EQ(reader.pull(), nullptr);
}

// The frames come out in order, each whole; then the end. A pipe FFmpeg
// never opens (an output that got no frame) ends when FFmpeg has.
TEST(GpuVmaf, ReadsFfmpegsFramesFromAPipe) {
    StreamReader reader("test", 12);
    ASSERT_NO_FATAL_FAILURE(expect_pipe_frames(reader, stream_of(5), 5));
    EXPECT_EQ(reader.pull(), nullptr);  // and stays at the end
    reader.drop_rest();
    EXPECT_NO_THROW(reader.join());

    StreamReader unopened("unopened", 12);
    unopened.start();
    unopened.ffmpeg_ended();
    EXPECT_EQ(unopened.pull(), nullptr);
    EXPECT_NO_THROW(unopened.join());
}

// A stream that is not what FFmpeg writes is an error, not frames.
TEST(GpuVmaf, AStreamThatIsNotFfmpegsIsAnError) {
    const std::vector<std::pair<std::string, std::string>> cases{
        {"YUV4MPEG3 W4 H2\nFRAME\n", "FFmpeg's frames are not a YUV4MPEG stream"},
        {stream_of(1) + "FRAMES", "FFmpeg's frames are not where they were expected"},
        {stream_of(1) + "FRAME\n" + std::string(5, 'x'), "FFmpeg's frames ended inside one (5 of 12 bytes)"},
        {stream_of(2) + "FRAME\n", "FFmpeg's frames ended after a frame's start"},
    };
    for (const auto& [stream, message] : cases) {
        StreamReader reader("test", 12);
        reader.start();
        // As a run does once FFmpeg has gone: a frame cut short is then
        // known to stay short, not waited for.
        write_to(reader, stream).wait();
        reader.ffmpeg_ended();
        EXPECT_EQ(read_error(reader), message);
        reader.stop();
    }
}

// Raw frames (FFmpeg's rawvideo) come out in order, each whole, then the
// end; a frame cut short is an error, as in a YUV4MPEG stream.
TEST(GpuVmaf, ReadsRawFramesFromAPipe) {
    std::string frames;
    for (int n = 0; n < 4; ++n) {
        frames += static_cast<char>(n);
        frames += std::string(11, '\x7f');
    }
    StreamReader reader("raw", 12, StreamReader::Framing::raw, 2);
    ASSERT_NO_FATAL_FAILURE(expect_pipe_frames(reader, frames, 4));
    EXPECT_NO_THROW(reader.join());

    StreamReader cut("cut", 12, StreamReader::Framing::raw, 2);
    cut.start();
    write_to(cut, frames.substr(0, 12 + 5)).wait();
    cut.ffmpeg_ended();
    EXPECT_EQ(read_error(cut), "FFmpeg's frames ended inside one (5 of 12 bytes)");
    cut.stop();
}

// A pipe stopped while FFmpeg could still write into it was closed by the
// app, whose closing then fails that FFmpeg; one whose FFmpeg had finished
// was not (run_ffmpeg_pair takes the cause of a failure by it).
TEST(GpuVmaf, KnowsWhichPipesTheAppClosed) {
    StreamReader finished("finished", 12);
    finished.start();
    write_to(finished, stream_of(1)).wait();
    finished.ffmpeg_ended();
    EXPECT_EQ(read_error(finished), "");  // read to its end
    finished.stop();
    EXPECT_FALSE(finished.stopped_while_reading());

    StreamReader writing("writing", 12);
    writing.start();
    std::promise<void> closed;
    std::thread writer([&writing, done = closed.get_future()] {
        Writer pipe(writing);
        pipe.write_all(stream_of(1));
        done.wait();  // holds the pipe open, as an FFmpeg still decoding does
    });
    EXPECT_NE(writing.pull(), nullptr);  // the frame written: the pipe is being read
    writing.stop();
    EXPECT_TRUE(writing.stopped_while_reading());
    closed.set_value();
    writer.join();
    EXPECT_NO_THROW(writing.join());
}

// VMAF and NEG go to the GPU with the app's own models; a custom model keeps
// both on the CPU, as do an unsupported bit depth and an odd size with CUDA.
TEST(GpuVmaf, ScoresOnTheGpuWhatThePythonAppDoes) {
    EXPECT_EQ(gpu_models(true, true, "version=vmaf_v0.6.1"),
              (GpuModels{{"vmaf", "vmaf_v0.6.1"}, {"vmaf_neg", "vmaf_v0.6.1neg"}}));
    EXPECT_EQ(gpu_models(true, false, "version=vmaf_4k_v0.6.1"), (GpuModels{{"vmaf", "vmaf_4k_v0.6.1"}}));
    EXPECT_EQ(gpu_models(false, true, ""), (GpuModels{{"vmaf_neg", "vmaf_v0.6.1neg"}}));
    EXPECT_TRUE(gpu_models(true, true, "path=C:/models/mine.json").empty());
    EXPECT_TRUE(gpu_models(false, false, "version=vmaf_v0.6.1").empty());

    const std::string model = "version=vmaf_v0.6.1";
    EXPECT_TRUE(scores_on_gpu(true, true, model, 16, std::pair(1920, 1080), CancelToken()).empty());
    const auto at_12_bits = [&](const GpuVmafBackend& gpu) {
        return scores_on_gpu(true, true, model, 12, std::pair(1920, 1080), CancelToken(), true, "", nullptr,
                             &gpu);
    };
    EXPECT_TRUE(at_12_bits({GpuApi::cuda, std::nullopt, "CUDA"}).empty());
    GpuVmafBackend vulkan{GpuApi::vulkan, 0, "Vulkan"};
    EXPECT_TRUE(at_12_bits(vulkan).empty());
    vulkan.verified_12_bit = true;
    EXPECT_EQ(at_12_bits(vulkan), gpu_models(true, true, model));
    EXPECT_TRUE(scores_on_gpu(false, false, model, 12, std::nullopt, CancelToken(), true).empty());
    const auto at_size = [&](int width, int height, GpuApi api) {
        const GpuVmafBackend gpu{api, 0, ""};
        return scores_on_gpu(true, true, model, 10, std::pair(width, height), CancelToken(), false, "", nullptr,
                             &gpu);
    };
    for (const auto& [width, height] : {std::pair(1919, 1080), std::pair(1920, 1079)}) {
        EXPECT_EQ(at_size(width, height, GpuApi::vulkan), gpu_models(true, true, model));
        EXPECT_TRUE(at_size(width, height, GpuApi::cuda).empty());
    }
    EXPECT_EQ(at_size(1920, 1080, GpuApi::cuda), gpu_models(true, true, model));
    EXPECT_TRUE(scores_on_gpu(true, true, "path=C:/models/mine.json", 8, std::nullopt, CancelToken()).empty());
}

// The window asks the GPU again only about a failure a minute old or more: a
// GPU found is kept, and so is a failure the window's last run just met.
TEST(GpuVmaf, OnlyAFailureAMinuteOldIsAskedAgain) {
    using std::chrono::seconds;
    EXPECT_FALSE(stale_failure(true, seconds(59)));
    EXPECT_TRUE(stale_failure(true, seconds(60)));
    EXPECT_TRUE(stale_failure(true, seconds(61)));
    EXPECT_FALSE(stale_failure(false, seconds(61)));
}

TEST(GpuVmaf, AmbiguousRateDefersXpsnrButKeepsAppOnlyMetrics) {
    const test::Folder folder;
    const test::ScopedVariable resources("VML_RESOURCES", platform::path_text(folder.path()));
    const test::ScopedVariable in_app("VML_CPU_METRICS", "");
    auto video = test::video(1920, 1080);
    video.pix_fmt = "yuv420p";
    video.average_fps = 24;
    video.nominal_fps = 30;  // Ambiguous, so the planner never probes the library for XPSNR.
    auto options = options_for_metrics({}, {"psnr", "xpsnr"});
    const auto plan = [&] { return run_parts::cpu_metrics_plan(options, {1920, 1080}, video, video, {}, {}, {}, {}); };
    folder.write("tools/libvmaf/" + platform::shared_library_name("libvmaf"));  // Presence only.
    EXPECT_FALSE(plan());  // FFmpeg can score both in one pass.
    options.switches.set("cambi", true);
    const auto with_cambi = plan();
    ASSERT_TRUE(with_cambi);
    EXPECT_EQ(plan_keys(*with_cambi), (std::vector<std::string>{"psnr", "cambi"}));
    EXPECT_EQ(with_cambi->cpu.frame_rate, 0);
    const test::ScopedVariable forced("VML_CPU_METRICS", "ffmpeg");
    EXPECT_FALSE(plan());
}

// A GPU plan's route is written in the words it always was: the plan's JSON to its child process, the log, and a
// score's implementation ("libvmaf/cuda"). Other text is not a route.
TEST(GpuVmaf, PlanRoutesKeepTheirWrittenWords) {
    for (const auto& [route, text] : {std::pair(PlanRoute::vulkan, "vulkan"), std::pair(PlanRoute::cuda, "cuda"),
                                      std::pair(PlanRoute::cpu, "cpu"), std::pair(PlanRoute::hdr, "hdr")}) {
        EXPECT_EQ(plan_route_text(route), text);
        EXPECT_EQ(nlohmann::json(route), text);
        EXPECT_EQ(nlohmann::json(text).get<PlanRoute>(), route);
    }
    EXPECT_EQ(plan_route_named(""), std::nullopt);
    EXPECT_THROW(nlohmann::json("CUDA").get<PlanRoute>(), std::invalid_argument);
}

// The process that scores a plan is sent all of it: every value here is another than a plan's own, so one that is not
// written, or not read, shows.
TEST(GpuVmaf, APlanIsReadAsItWasWritten) {
    GpuPlan plan;
    plan.models = {{"vmaf", "version=vmaf_v0.6.1"}, {"vmaf_v1", "path=v1.json"}};
    plan.width = 3840;
    plan.height = 1604;
    plan.bit_depth = 10;
    plan.asked_threads = 6;
    plan.device = -1;
    plan.backend = PlanRoute::cuda;
    plan.beside = {"psnr", "vmaf_hdr"};
    plan.cpu = {.threads = 7,
                .frame_rate = 24,
                .cambi = {1920, 802, 8, true},
                .gpu = 0,  // the first GPU, not none
                .kept_on_cpu = {"cambi"},
                .vmaf_model = "version=vmaf_4k_v0.6.1",
                .vmaf_on_vulkan = true,
                .ssim_step = 7};
    plan.hdr = {.colours = {{VMAF_COLOR_RANGE_FULL, VMAF_COLOR_PRIMARIES_BT2020, VMAF_COLOR_TRC_SMPTE2084,
                             VMAF_COLOR_MATRIX_BT2020_NCL},
                            {VMAF_COLOR_RANGE_LIMITED, VMAF_COLOR_PRIMARIES_SMPTE432, VMAF_COLOR_TRC_BT709,
                             VMAF_COLOR_MATRIX_BT709}},
                .model_file = "C:/\xC3\x84 models/hdr.json",  // UTF-8
                .threads = 12,
                .asked_threads = 6,
                .gpu = 1,
                .speed_on_cpu = true};
    plan.structural = {{.keys = {"3ssim"}, .on_gpu = true}, {.keys = {"hdr_psnr"}, .on_gpu = false}};
    plan.speed_on_cpu = true;
    const nlohmann::json written = plan_json(plan);
    EXPECT_EQ(plan_json(plan_from(written)), written);
    const nlohmann::json untouched = plan_json(GpuPlan{});
    EXPECT_EQ(plan_json(plan_from(untouched)), untouched);
    ASSERT_EQ(untouched.size(), written.size());
    for (const auto& [key, value] : written.items()) {
        EXPECT_NE(untouched.at(key), value) << key;
    }
    plan.hdr.speed_on_cpu = false;
    EXPECT_TRUE(plan_from(plan_json(plan)).speed_on_cpu && !plan_from(plan_json(plan)).hdr.speed_on_cpu);
    plan.hdr.speed_on_cpu = true;
    EXPECT_TRUE(plan_from(plan_json(plan)).hdr.speed_on_cpu);
    CvvdpSettings display;
    display.display.peak_luminance = 1500;
    display.resize_to_display = true;
    plan.vship = VshipPart{{"cvvdp"}, {"vulkan", "a GPU", 0, "5.1.2", GpuVendor::nvidia}, display};
    EXPECT_EQ(plan_json(plan_from(plan_json(plan))), plan_json(plan));
    EXPECT_TRUE(plan_from(plan_json(plan)).vship->cvvdp.same_as(display));
}

// A VMAF pass keeps its pictures on the GPU beside nothing or beside metrics that take them there (VMAF YUV's U and
// V, HDR VMAF), not beside any metric that reads them in system memory.
TEST(GpuVmaf, HandsOverBesideMetricsThatTakeTheDecodersPictures) {
    GpuPlan plan;
    EXPECT_TRUE(pass_may_hand_over_beside(plan));
    plan.beside = {"vmaf_yuv_u", "vmaf_yuv_v"};
    EXPECT_TRUE(pass_may_hand_over_beside(plan));
    EXPECT_FALSE(pass_may_hand_over(plan));
    plan.beside = {"vmaf_hdr", "vmaf_yuv_u", "vmaf_yuv_v"};
    EXPECT_TRUE(pass_may_hand_over_beside(plan));
    plan.beside = {"vmaf_yuv_u", "vmaf_yuv_v", "psnr"};
    EXPECT_FALSE(pass_may_hand_over_beside(plan));
    plan.beside = {"vmaf_hdr", "ssim"};
    EXPECT_FALSE(pass_may_hand_over_beside(plan));
}

// NVIDIA's or AMD's decoder beside the software decoder copies its video's pictures on the GPU into VMAF's memory,
// the software decoder's written there from the CPU; AMD's only where it hands its pictures over (not scaled).
// Intel's decoder, and two GPU decoders, keep their own routes.
TEST(GpuVmaf, OnlyAGpuDecoderBesideTheSoftwareOneCopiesOnTheGpuAlone) {
    DecodePlan unscaled;
    unscaled.crop_w = 1920;
    unscaled.crop_h = 1080;
    DecodePlan scaled = unscaled;
    scaled.out_w = 1280;
    scaled.out_h = 720;
    using Side = VulkanScorer::HostSide;
    // The test video's plan and decoder, then the source's
    EXPECT_EQ(gpu_beside_cpu(unscaled, nvidia_decoder, unscaled, software_decoder), Side::reference);
    EXPECT_EQ(gpu_beside_cpu(unscaled, software_decoder, unscaled, amd_decoder), Side::distorted);
    EXPECT_EQ(gpu_beside_cpu(scaled, nvidia_decoder, unscaled, software_decoder), Side::reference);
    EXPECT_EQ(gpu_beside_cpu(unscaled, software_decoder, scaled, amd_decoder), std::nullopt);
    EXPECT_EQ(gpu_beside_cpu(unscaled, intel_decoder, unscaled, software_decoder), std::nullopt);
    EXPECT_EQ(gpu_beside_cpu(unscaled, nvidia_decoder, unscaled, nvidia_decoder), std::nullopt);
    EXPECT_EQ(gpu_beside_cpu(unscaled, software_decoder, unscaled, software_decoder), std::nullopt);
}

// SpEED scores the 4:2:0 chroma planes scaled by the model's speed_prescale,
// then shrunk 16 times, in 5x5 blocks: below one block libvmaf has nothing to
// score, so the run fails VMAF v1 with the size it needs.
TEST(GpuVmaf, VmafV1RefusesAPictureTooSmallForItsSpeedFeature) {
    const auto model = [](const char* file) {
        return "path=" + platform::path_text(resource_folder() / "models" / "vmaf_v1.0.16" / file);
    };
    const std::string full_size = model("vmaf_v1.0.16_3d0h.json");  // no prescale: 160 pixels
    const std::optional<std::string> refusal = vmaf_v1_size_refusal(full_size, 256, 144);
    ASSERT_TRUE(refusal);
    EXPECT_NE(refusal->find("256x144"), std::string::npos) << *refusal;
    EXPECT_NE(refusal->find("at least 160 pixels"), std::string::npos) << *refusal;
    EXPECT_FALSE(vmaf_v1_size_refusal(full_size, 160, 160));
    const std::string prescaled = model("vmaf_v1.0.16_5d0h.json");  // speed_prescale 0.6: 266 pixels
    EXPECT_TRUE(vmaf_v1_size_refusal(prescaled, 264, 1080));
    EXPECT_FALSE(vmaf_v1_size_refusal(prescaled, 266, 266));
    EXPECT_FALSE(vmaf_v1_size_refusal("", 16, 16));  // Auto not resolved yet: not judged here
}

}  // namespace
}  // namespace vml
