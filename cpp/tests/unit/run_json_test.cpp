// What a pass's own process is told (run_json.h): every fact of a video and every option reaches it, or is named here
// with the reason it need not. One forgotten is at its default there, and the pass then scores wrongly without a word.
#include "vml/run_json.h"

#include <gtest/gtest.h>

#include "score_payload.h"
#include "test_scopes.h"

#include <cstddef>
#include <filesystem>
#include <string>
#include <tuple>
#include <utility>

#include "vml/film_grain_detect.h"
#include "vml/metrics.h"

namespace vml {
namespace {

void check_gpu_columns(const test::Folder& folder) {
    const auto path = folder / "scores.bin";
    std::ofstream file(path, std::ios::binary);
    const std::map<std::string, std::vector<float>> scores{{"a", {1.f}}};
    EXPECT_THROW(ScorePayload::write_gpu(file, {7}, {"a"}, scores, {{"a", {}}}), std::runtime_error);
    EXPECT_THROW(ScorePayload::write_gpu(file, {7}, {"a"}, scores, {{"b", {1.0}}}), std::runtime_error);
    EXPECT_THROW(ScorePayload::write_gpu(file, {7}, {"b"}, scores, {}), std::runtime_error);
    EXPECT_EQ(file.tellp(), std::streampos(0));
    const auto names = ScorePayload::write_gpu(file, {7}, {"a"}, scores, {{"a", {1.0000000001}}});
    EXPECT_FALSE(file.is_open());
    {
        std::ifstream read(path, std::ios::binary);
        ScorePayload(read).gpu(1, {"a"}, names);
        std::vector<int> frames;
        std::vector<float> rounded;
        std::vector<double> exact;
        ScorePayload::read(read, 1, frames);
        ScorePayload::read(read, 1, rounded);
        ScorePayload::read(read, 1, exact);
        EXPECT_EQ(frames.at(0), 7);
        EXPECT_EQ(rounded, scores.at("a"));
        EXPECT_EQ(exact.at(0), 1.0000000001);
    }
    const auto check = [&](std::size_t bytes, const std::vector<std::string>& keys,
                           const std::vector<std::string>& exact) {
        std::filesystem::resize_file(path, bytes);
        std::ifstream input(path, std::ios::binary);
        ScorePayload(input).gpu(1, keys, exact);
    };
    EXPECT_THROW(check(15, {"a"}, {"a"}), std::runtime_error);
    EXPECT_THROW(check(17, {"a"}, {"a"}), std::runtime_error);
    EXPECT_THROW(check(16, {"a"}, {"b"}), std::runtime_error);
    EXPECT_THROW(check(24, {"a"}, {"a", "a"}), std::runtime_error);
    EXPECT_THROW(check(12, {"a", "a"}, {}), std::runtime_error);
}

TEST(RunJson, WorkerScoresPreservePrecisionAndRejectDamagedPayloads) {
    const test::Folder folder;
    check_gpu_columns(folder);
    DirectTaskOutput output;
    FrameMetricResult frame{"ssimulacra2", {0, 7}, {0.0, 7.0 / 24}, {92.5f, 81.f}, {}};
    frame.provenance.adapter = {"Radeon", "00112233445566778899aabbccddeeff", false, true};
    const SequenceMetricResult sequence{"cvvdp", 8.0000000001, {"Vship", "1", "gpu", "v2", {}}, {0}, {0.0}, {8.f}};
    output.metrics.add(frame);
    output.metrics.add(sequence);
    output.compared_frame_count = 8;
    output.source_crop = CropBox{640, 360, 4, 6};
    output.failures = {{"butteraugli", "unsupported"}};
    const auto metadata = direct_output_json(output, folder.path());
    const auto read = direct_output_from(metadata, folder.path());
    const auto* frames = read.metrics.frame(frame.key);
    const auto* timeline = read.metrics.sequence(sequence.key);
    ASSERT_NE(frames, nullptr);
    ASSERT_NE(timeline, nullptr);
    EXPECT_EQ(frames->frame, frame.frame);
    EXPECT_EQ(frames->time, frame.time);
    EXPECT_EQ(frames->values, frame.values);
    EXPECT_EQ(frames->provenance.adapter, frame.provenance.adapter);
    EXPECT_EQ(timeline->frame, sequence.frame);
    EXPECT_EQ(timeline->time, sequence.time);
    EXPECT_EQ(timeline->values, sequence.values);
    EXPECT_EQ(timeline->score, sequence.score);
    EXPECT_EQ(timeline->provenance.compute_backend, "gpu");
    EXPECT_EQ(read.compared_frame_count, output.compared_frame_count);
    EXPECT_EQ(read.source_crop, output.source_crop);
    EXPECT_EQ(read.distorted_crop, output.distorted_crop);
    EXPECT_EQ(read.failures, output.failures);

    auto invalid = metadata;
    invalid["metrics"][1]["key"] = frame.key;
    EXPECT_THROW(direct_output_from(invalid, folder.path()), std::runtime_error);
    invalid = metadata;
    for (const auto& count : std::vector<nlohmann::json>{-1, 0.5, UINT64_MAX}) {
        invalid["metrics"][1]["count"] = count;
        EXPECT_THROW(direct_output_from(invalid, folder.path()), std::runtime_error) << count;
    }
    const auto path = folder / "perceptual.bin";
    const auto bytes = std::filesystem::file_size(path);
    ASSERT_GT(bytes, 0U);
    std::filesystem::resize_file(path, bytes - 1);
    EXPECT_THROW(direct_output_from(metadata, folder.path()), std::runtime_error);
}

// The fields of each, all named: one added does not compile until it is named here too. Give it a value of its own in
// the test below, and have run_json.cpp send it, or name it among those the pass does not need.
auto fields_of(const VideoInfo& video) {
    const auto& [path, width, height, fps, duration, nb_frames, codec_name, profile, level, sar, pix_fmt, bit_rate,
                 bit_rate_whole_file, bit_rate_estimated, stream_bytes, writing_library, encoder, encoder_settings,
                 nominal_fps, average_fps, soft_pulldown, color_range, color_space, color_transfer, color_primaries,
                 chroma_location, field_order, format_name, start_offset, lead_in, timed_raw, rotation,
                 coded_at_another_size, monochrome_h264, lcevc, vvc_palette, scaled_to, keeps_its_size, resample_via,
                 film_grain, with_film_grain, has_audio, file_start_seconds, mastering_display, content_light] = video;
    return std::tie(path, width, height, fps, duration, nb_frames, codec_name, profile, level, sar, pix_fmt, bit_rate,
                    bit_rate_whole_file, bit_rate_estimated, stream_bytes, writing_library, encoder, encoder_settings,
                    nominal_fps, average_fps, soft_pulldown, color_range, color_space, color_transfer, color_primaries,
                    chroma_location, field_order, format_name, start_offset, lead_in, timed_raw, rotation,
                    coded_at_another_size, monochrome_h264, lcevc, vvc_palette, scaled_to, keeps_its_size, resample_via,
                    film_grain, with_film_grain, has_audio, file_start_seconds, mastering_display, content_light);
}

auto fields_of(const VmafOptions& options) {
    const auto& [model, model_choice, custom_model_path, n_threads, n_subsample, ssim_step, scale_algorithm,
                 scale_direction, switches, model_choice_v1, model_v1, model_choice_hdr, model_hdr, range_start,
                 range_end, range_unit, gpu_decode, vvc_on_gpu, gpu_vendor, devices, crop_mode, manual_source_crop,
                 manual_test_crop, resample_test, range_seeks, vship_beside, cvvdp_beside, structural_beside,
                 leads, source_lead_near, test_lead_near] = options;
    return std::tie(model, model_choice, custom_model_path, n_threads, n_subsample, ssim_step, scale_algorithm,
                    scale_direction, switches, model_choice_v1, model_v1, model_choice_hdr, model_hdr, range_start,
                    range_end, range_unit, gpu_decode, vvc_on_gpu, gpu_vendor, devices, crop_mode, manual_source_crop,
                    manual_test_crop, resample_test, range_seeks, vship_beside, cvvdp_beside, structural_beside,
                    leads, source_lead_near, test_lead_near);
}

// A default field would appear to survive even if the worker never received it.
template <class T>
void check_fields(const T& sent, const T& received, const T& expected) {
    const T defaults{};
    const auto original = fields_of(sent);
    const auto initial = fields_of(defaults);
    const auto actual = fields_of(received);
    const auto wanted = fields_of(expected);
    const auto check = [](const auto& value, const auto& empty, const auto& got, const auto& want, std::size_t index) {
        EXPECT_FALSE(value == empty) << "unchanged field " << index;
        EXPECT_TRUE(got == want) << "lost field " << index;
    };
    [&]<std::size_t... i>(std::index_sequence<i...>) {
        (check(std::get<i>(original), std::get<i>(initial), std::get<i>(actual), std::get<i>(wanted), i), ...);
    }(std::make_index_sequence<std::tuple_size_v<decltype(original)>>());
}

}  // namespace

TEST(RunJson, APassIsToldEveryFactOfAVideo) {
    VideoInfo video;
    video.path = "C:/clips/r\xC3\xA9""f.hevc";
    video.width = 1920;
    video.height = 1080;
    video.fps = 23.976;
    video.duration = 12.5;
    video.nb_frames = 300;
    video.codec_name = "hevc";
    video.profile = "Main 10";
    video.level = 153;
    video.sar = "4:3";
    video.pix_fmt = "yuv420p10le";
    video.bit_rate = 5000000;
    video.bit_rate_whole_file = true;
    video.bit_rate_estimated = true;
    video.stream_bytes = 7812500;
    video.writing_library = "Lavf61.7.100";
    video.encoder = "Lavc61.19.100 libx265";
    video.encoder_settings = "crf=20";
    video.nominal_fps = 29.97;
    video.average_fps = 29.5;
    video.soft_pulldown = true;
    video.color_range = "pc";
    video.color_space = "bt2020nc";
    video.color_transfer = "smpte2084";
    video.color_primaries = "bt2020";
    video.chroma_location = "topleft";
    video.field_order = "progressive";
    video.format_name = "hevc";
    video.start_offset = 0.5;
    video.lead_in = 0.125;
    video.timed_raw = true;
    video.rotation = 90;
    video.coded_at_another_size = true;
    video.monochrome_h264 = true;
    video.lcevc = true;
    video.vvc_palette = true;
    video.scaled_to = std::pair(1280, 720);
    video.keeps_its_size = true;
    video.resample_via = std::pair(960, 540);
    video.film_grain = film_grain_h274 | film_grain_afgs1;
    video.with_film_grain = false;
    video.has_audio = true;
    video.file_start_seconds = -0.25;
    video.mastering_display = {{"max_luminance", "4000/1"}};
    video.content_light = {{"max_content", 4000}, {"max_average", 400}};

    VideoInfo told = video;
    // For the results and what is shown, made where the run was started:
    told.level = 0;
    told.stream_bytes = 0;
    told.writing_library.clear();
    told.encoder.clear();
    told.encoder_settings.clear();
    told.field_order.clear();  // vml-cli inspect's
    told.has_audio.reset();    // Video Compare's
    told.file_start_seconds.reset();  // Only Video Compare needs the absolute container origin.
    check_fields(video, video_from(video_json(video)), told);
}

TEST(RunJson, APassIsToldEveryOption) {
    VmafOptions options;
    for (const MetricDefinition& metric : metrics()) {
        if (metric.has_switch()) {
            options.set_metric_enabled(metric.key, !options.metric_enabled(metric.key));
        }
    }
    options.model = "version=vmaf_4k_v0.6.1";
    options.model_choice = "4k";
    options.custom_model_path = "C:/models/own.json";
    options.n_threads = 3;
    options.n_subsample = 2;
    options.ssim_step = 7;
    options.scale_algorithm = "lanczos";
    options.scale_direction = ScaleDirection::distorted_to_source;
    options.model_choice_v1 = "v1 4k";
    options.model_v1 = "path=v1.json";
    options.model_choice_hdr = "hdr 4k";
    options.model_hdr = "path=hdr.json";
    options.range_start = 4;
    options.range_end = 9;
    options.range_unit = RangeUnit::frames;
    options.gpu_decode = !options.gpu_decode;
    options.vvc_on_gpu = !options.vvc_on_gpu;
    options.gpu_vendor = GpuVendor::intel;
    options.devices.set_all(MetricDevice::cpu);
    options.devices.set("cvvdp", MetricDevice::vship_hip);
    options.crop_mode = CropMode::manual;
    options.manual_source_crop = {2, 4, 6, 8};
    options.manual_test_crop = {10, 12, 14, 16};
    options.resample_test = resample_target_of_width(1002);
    options.range_seeks.source = RangeSeek{};
    options.vship_beside = {"ssimulacra2"};
    options.cvvdp_beside.resize_to_display = true;
    options.structural_beside = {"3ssim"};
    options.leads = {5, 7};
    options.source_lead_near = 1.5;
    options.test_lead_near = 2.5;

    VmafOptions told = options;
    told.range_seeks = {};  // each process proves its own, as it hands the videos to FFmpeg
    told.vship_beside.clear();  // a wish for the run; the pass is told what it became (GpuPlan::vship)
    told.cvvdp_beside = {};
    told.structural_beside.clear();
    check_fields(options, options_from(options_json(options)), told);
    for (const auto unit : {RangeUnit::milliseconds, RangeUnit::seconds}) {
        options.range_unit = told.range_unit = unit;
        EXPECT_EQ(options_from(options_json(options)), told);
    }
}

}  // namespace vml
