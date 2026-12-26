// What a pass's own process is told (run_json.h): every fact of a video and every option reaches it, or is named here
// with the reason it need not. One forgotten is at its default there, and the pass then scores wrongly without a word.
#include "vml/run_json.h"

#include <gtest/gtest.h>

#include "score_payload.h"
#include "test_scopes.h"

#include <cstddef>
#include <optional>
#include <string>
#include <tuple>
#include <utility>

#include "vml/film_grain_detect.h"
#include "vml/metrics.h"

namespace vml {
namespace {

TEST(RunJson, ExactWorkerColumnsRequireOneMatchingOrdinaryColumn) {
    const test::Folder folder;
    const auto check = [&](std::size_t bytes, const std::vector<std::string>& keys,
                           const std::vector<std::string>& exact) {
        folder.write("columns.bin", std::string(bytes, 'x'));
        std::ifstream file(folder.path() / "columns.bin", std::ios::binary);
        ScorePayload(file).gpu(1, keys, exact);
    };
    EXPECT_NO_THROW(check(16, {"a"}, {"a"}));
    EXPECT_THROW(check(15, {"a"}, {"a"}), std::runtime_error);
    EXPECT_THROW(check(17, {"a"}, {"a"}), std::runtime_error);
    EXPECT_THROW(check(16, {"a"}, {"b"}), std::runtime_error);
    EXPECT_THROW(check(24, {"a"}, {"a", "a"}), std::runtime_error);
    EXPECT_THROW(check(12, {"a", "a"}, {}), std::runtime_error);
}

TEST(RunJson, WorkerCannotSilentlyDropExactScores) {
    const test::Folder folder;
    const auto path = folder.path() / "complete.bin";
    std::ofstream file(path, std::ios::binary);
    const std::map<std::string, std::vector<float>> scores{{"a", {1.f}}};
    EXPECT_THROW(ScorePayload::write_gpu(file, {0}, {"a"}, scores, {{"a", {}}}), std::runtime_error);
    EXPECT_THROW(ScorePayload::write_gpu(file, {0}, {"a"}, scores, {{"b", {1.0}}}), std::runtime_error);
    EXPECT_EQ(file.tellp(), std::streampos(0));
    const auto names = ScorePayload::write_gpu(file, {0}, {"a"}, scores, {{"a", {1.0000000001}}});
    EXPECT_FALSE(file.is_open());
    std::ifstream read(path, std::ios::binary);
    ScorePayload(read).gpu(1, {"a"}, names);
    std::vector<int> frames;
    std::vector<float> rounded;
    std::vector<double> exact;
    ScorePayload::read(read, 1, frames);
    ScorePayload::read(read, 1, rounded);
    ScorePayload::read(read, 1, exact);
    EXPECT_DOUBLE_EQ(exact.at(0), 1.0000000001);
}

TEST(RunJson, RejectsInvalidColumnSizesBeforeReadingMetrics) {
    const test::Folder folder;
    folder.write("perceptual.bin", std::string(sizeof(int) + sizeof(float) + sizeof(double), 'x'));
    for (const nlohmann::json& count : std::vector<nlohmann::json>{-1, 0.5, UINT64_MAX, 1}) {
        const nlohmann::json column{{"key", "cvvdp"}, {"count", count}, {"sequence", true}};
        const nlohmann::json input{{"metrics", nlohmann::json::array({column})}};
        EXPECT_THROW(direct_output_from(input, folder.path()), std::runtime_error);
    }
}

// The fields of each, all named: one added does not compile until it is named here too. Give it a value of its own in
// the test below, and have run_json.cpp send it, or name it among those the pass does not need.
auto fields_of(const VideoInfo& video) {
    const auto& [path, width, height, fps, duration, nb_frames, codec_name, profile, level, sar, pix_fmt, bit_rate,
                 bit_rate_whole_file, bit_rate_estimated, stream_bytes, writing_library, encoder, encoder_settings,
                 nominal_fps, average_fps, soft_pulldown, color_range, color_space, color_transfer, color_primaries,
                 chroma_location, field_order, format_name, start_offset, lead_in, timed_raw, rotation,
                 coded_at_another_size, monochrome_h264, vvc_palette, scaled_to, keeps_its_size, resample_via,
                 film_grain, with_film_grain, has_audio, file_start_seconds, mastering_display, content_light] = video;
    return std::tie(path, width, height, fps, duration, nb_frames, codec_name, profile, level, sar, pix_fmt, bit_rate,
                    bit_rate_whole_file, bit_rate_estimated, stream_bytes, writing_library, encoder, encoder_settings,
                    nominal_fps, average_fps, soft_pulldown, color_range, color_space, color_transfer, color_primaries,
                    chroma_location, field_order, format_name, start_offset, lead_in, timed_raw, rotation,
                    coded_at_another_size, monochrome_h264, vvc_palette, scaled_to, keeps_its_size, resample_via,
                    film_grain, with_film_grain, has_audio, file_start_seconds, mastering_display, content_light);
}

auto fields_of(const VmafOptions& options) {
    const auto& [model, model_choice, custom_model_path, n_threads, n_subsample, ssim_step, scale_algorithm,
                 scale_direction, switches, model_choice_v1, model_v1, model_choice_hdr, model_hdr, range_start,
                 range_end, range_unit, gpu_decode, vvc_on_gpu, gpu_vendor, devices, crop_mode, manual_source_crop, manual_test_crop, resample_test,
                 range_seeks, vship_beside, cvvdp_beside, structural_beside, leads, source_lead_near, test_lead_near] = options;
    return std::tie(model, model_choice, custom_model_path, n_threads, n_subsample, ssim_step, scale_algorithm,
                    scale_direction, switches, model_choice_v1, model_v1, model_choice_hdr, model_hdr, range_start,
                    range_end, range_unit, gpu_decode, vvc_on_gpu, gpu_vendor, devices, crop_mode, manual_source_crop, manual_test_crop,
                    resample_test, range_seeks, vship_beside, cvvdp_beside, structural_beside, leads, source_lead_near,
                    test_lead_near);
}

// `check` of each field of the two, with its place in fields_of, for a failure to name it by.
template <class Whole, class Check>
void for_each_field(const Whole& one, const Whole& other, const Check& check) {
    const auto left = fields_of(one);
    const auto right = fields_of(other);
    [&]<std::size_t... place>(std::index_sequence<place...>) {
        (check(std::get<place>(left), std::get<place>(right), place), ...);
    }(std::make_index_sequence<std::tuple_size_v<decltype(left)>>());
}

// Each field of `changed` has another value than a new one's: one left as it was would come back though not sent.
template <class Whole>
void expect_every_field_changed(const Whole& changed) {
    for_each_field(changed, Whole{}, [](const auto& value, const auto& default_value, std::size_t place) {
        EXPECT_FALSE(value == default_value) << "still at its default: field " << place << " of fields_of";
    });
}

template <class Whole>
void expect_same_fields(const Whole& came_back, const Whole& told) {
    for_each_field(came_back, told, [](const auto& value, const auto& wanted, std::size_t place) {
        EXPECT_TRUE(value == wanted) << "lost on its way: field " << place << " of fields_of";
    });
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
    expect_every_field_changed(video);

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
    expect_same_fields(video_from(video_json(video)), told);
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
    expect_every_field_changed(options);

    VmafOptions told = options;
    told.range_seeks = {};  // each process proves its own, as it hands the videos to FFmpeg
    told.vship_beside.clear();  // a wish for the run; the pass is told what it became (GpuPlan::vship)
    told.cvvdp_beside = {};
    told.structural_beside.clear();
    expect_same_fields(options_from(options_json(options)), told);
    for (const RangeUnit unit : {RangeUnit::milliseconds, RangeUnit::seconds}) {
        options.range_unit = told.range_unit = unit;
        expect_same_fields(options_from(options_json(options)), told);
    }
}

}  // namespace vml
