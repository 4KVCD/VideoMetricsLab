#include "vml/run_json.h"

#include <algorithm>
#include <fstream>

#include "vml/film_grain_detect.h"
#include "vml/metrics.h"
#include "vml/platform/system.h"
#include "vml/result_json.h"
#include "vml/run_status.h"

namespace vml {

namespace {

constexpr const char* perceptual_scores_file = "perceptual.bin";

nlohmann::json provenance_json(const MetricProvenance& provenance) {
    return {{"implementation", provenance.implementation},
            {"implementation_version", provenance.implementation_version},
            {"compute_backend", provenance.compute_backend},
            {"implementation_compatibility_id", provenance.implementation_compatibility_id},
            {"parameters", provenance.parameters},
            {"made_by", provenance.made_by},
            {"implementation_build", provenance.implementation_build}};
}

MetricProvenance provenance_from(const nlohmann::json& text) {
    MetricProvenance provenance;
    text.at("implementation").get_to(provenance.implementation);
    text.at("implementation_version").get_to(provenance.implementation_version);
    text.at("compute_backend").get_to(provenance.compute_backend);
    text.at("implementation_compatibility_id").get_to(provenance.implementation_compatibility_id);
    text.at("parameters").get_to(provenance.parameters);
    text.at("made_by").get_to(provenance.made_by);
    // Optional field added when FFmpeg build metadata began being recorded.
    provenance.implementation_build = text.value("implementation_build", std::string());
    return provenance;
}

// Writes raw binary frame, time, and score arrays to `file`.
void write_numbers(std::ofstream& file, const std::vector<int>& frame, const std::vector<double>& time,
                   const std::vector<float>& values) {
    file.write(reinterpret_cast<const char*>(frame.data()), static_cast<std::streamsize>(frame.size() * sizeof(int)));
    file.write(reinterpret_cast<const char*>(time.data()), static_cast<std::streamsize>(time.size() * sizeof(double)));
    file.write(reinterpret_cast<const char*>(values.data()),
               static_cast<std::streamsize>(values.size() * sizeof(float)));
}

// Reads `count` raw binary frame, time, and score entries from `file`.
void read_numbers(std::ifstream& file, std::size_t count, std::vector<int>& frame, std::vector<double>& time,
                  std::vector<float>& values) {
    frame.resize(count);
    time.resize(count);
    values.resize(count);
    file.read(reinterpret_cast<char*>(frame.data()), static_cast<std::streamsize>(count * sizeof(int)));
    file.read(reinterpret_cast<char*>(time.data()), static_cast<std::streamsize>(count * sizeof(double)));
    file.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(count * sizeof(float)));
}

}  // namespace

// Serializes PerceptualTaskOutput metadata to JSON and writes numeric score arrays
// (and 8-byte exact double sequence scores, preserving NaN) to `perceptual.bin` in `folder`.
nlohmann::json perceptual_output_json(const PerceptualTaskOutput& output, const std::filesystem::path& folder) {
    nlohmann::json metrics = nlohmann::json::array();
    std::ofstream file(folder / perceptual_scores_file, std::ios::binary);
    for (const std::string& key : output.metrics.keys()) {
        if (const FrameMetricResult* result = output.metrics.frame(key)) {
            metrics.push_back(
                {{"key", key}, {"count", result->frame.size()}, {"provenance", provenance_json(result->provenance)}});
            write_numbers(file, result->frame, result->time, result->values);
            continue;
        }
        const SequenceMetricResult& result = *output.metrics.sequence(key);
        metrics.push_back({{"key", key},
                           {"count", result.values.size()},
                           {"sequence", true},
                           {"provenance", provenance_json(result.provenance)}});
        write_numbers(file, result.frame, result.time, result.values);
        file.write(reinterpret_cast<const char*>(&result.score), sizeof result.score);
    }
    if (!file) {
        throw std::runtime_error("The scores could not be written.");
    }
    return {{"metrics", metrics},
            {"source_crop", crop_json(output.source_crop)},
            {"distorted_crop", crop_json(output.distorted_crop)},
            {"compared_frame_count", output.compared_frame_count},
            {"failures", output.failures}};
}

PerceptualTaskOutput perceptual_output_from(const nlohmann::json& result, const std::filesystem::path& folder) {
    PerceptualTaskOutput output;
    std::ifstream file(folder / perceptual_scores_file, std::ios::binary);
    for (const nlohmann::json& metric : result.at("metrics")) {
        const auto count = metric.at("count").get<std::size_t>();
        if (metric.value("sequence", false)) {
            SequenceMetricResult found;
            found.key = metric.at("key").get<std::string>();
            found.provenance = provenance_from(metric.at("provenance"));
            read_numbers(file, count, found.frame, found.time, found.values);
            file.read(reinterpret_cast<char*>(&found.score), sizeof found.score);
            output.metrics.add(std::move(found));
            continue;
        }
        FrameMetricResult found;
        found.key = metric.at("key").get<std::string>();
        found.provenance = provenance_from(metric.at("provenance"));
        read_numbers(file, count, found.frame, found.time, found.values);
        output.metrics.add(std::move(found));
    }
    if (!file) {
        throw std::runtime_error("The scores could not be read back from the process that made them.");
    }
    output.source_crop = crop_from(result.at("source_crop"));
    output.distorted_crop = crop_from(result.at("distorted_crop"));
    result.at("compared_frame_count").get_to(output.compared_frame_count);
    result.at("failures").get_to(output.failures);
    return output;
}

nlohmann::json video_json(const VideoInfo& info) {
    nlohmann::json text = {{"path", platform::path_text(info.path)},
            {"width", info.width},
            {"height", info.height},
            {"fps", info.fps},
            {"duration", info.duration},
            {"nb_frames", info.nb_frames},
            {"codec_name", info.codec_name},
            {"profile", info.profile},
            {"sar", info.sar},
            {"pix_fmt", info.pix_fmt},
            {"bit_rate", info.bit_rate},
            {"bit_rate_whole_file", info.bit_rate_whole_file},
            {"nominal_fps", info.nominal_fps},
            {"average_fps", info.average_fps},
            {"color_range", info.color_range},
            {"color_space", info.color_space},
            {"color_transfer", info.color_transfer},
            {"color_primaries", info.color_primaries},
            {"chroma_location", info.chroma_location},
            {"format_name", info.format_name},
            {"start_offset", info.start_offset},
            {"lead_in", info.lead_in},
            {"timed_raw", info.timed_raw}};
    if (!info.mastering_display.empty()) {
        text["mastering_display"] = info.mastering_display;
    }
    if (!info.content_light.empty()) {
        text["content_light"] = info.content_light;
    }
    // Omit optional flags/fields when unset so unchanged VideoInfo JSON stays compact and stable.
    if (info.bit_rate_estimated) {
        text["bit_rate_estimated"] = true;
    }
    if (info.rotation != 0) {
        text["rotation"] = info.rotation;
    }
    if (info.coded_at_another_size) {
        text["coded_at_another_size"] = true;
    }
    if (info.soft_pulldown) {
        text["soft_pulldown"] = true;
    }
    if (info.monochrome_h264) {
        text["monochrome_h264"] = true;
    }
    if (info.vvc_palette) {
        text["vvc_palette"] = true;
    }
    if (info.scaled_to) {
        text["scaled_to"] = {info.scaled_to->first, info.scaled_to->second};
    }
    if (info.keeps_its_size) {
        text["keeps_its_size"] = true;
    }
    if (info.resample_via) {
        text["resample_via"] = {info.resample_via->first, info.resample_via->second};
    }
    if (info.film_grain) {
        text["film_grain"] = film_grain_names(*info.film_grain);
    }
    if (info.with_film_grain) {
        text["with_film_grain"] = *info.with_film_grain;
    }
    return text;
}

VideoInfo video_from(const nlohmann::json& text) {
    VideoInfo info;
    info.path = platform::path_from_text(text.at("path").get<std::string>());
    text.at("width").get_to(info.width);
    text.at("height").get_to(info.height);
    text.at("fps").get_to(info.fps);
    text.at("duration").get_to(info.duration);
    text.at("nb_frames").get_to(info.nb_frames);
    text.at("codec_name").get_to(info.codec_name);
    info.profile = text.value("profile", std::string());
    text.at("sar").get_to(info.sar);
    text.at("pix_fmt").get_to(info.pix_fmt);
    text.at("bit_rate").get_to(info.bit_rate);
    text.at("bit_rate_whole_file").get_to(info.bit_rate_whole_file);
    info.bit_rate_estimated = text.value("bit_rate_estimated", false);
    text.at("nominal_fps").get_to(info.nominal_fps);
    text.at("average_fps").get_to(info.average_fps);
    text.at("color_range").get_to(info.color_range);
    text.at("color_space").get_to(info.color_space);
    text.at("color_transfer").get_to(info.color_transfer);
    text.at("color_primaries").get_to(info.color_primaries);
    info.mastering_display = text.value("mastering_display", decltype(info.mastering_display){});
    info.content_light = text.value("content_light", decltype(info.content_light){});
    text.at("chroma_location").get_to(info.chroma_location);
    text.at("format_name").get_to(info.format_name);
    text.at("start_offset").get_to(info.start_offset);
    info.lead_in = text.value("lead_in", 0.0);
    text.at("timed_raw").get_to(info.timed_raw);
    if (info.frame_rate_unknown()) {
        info.forget_frame_rate();  // clear FFmpeg's guessed rate on untimed raw streams
    }
    info.rotation = text.value("rotation", 0);
    info.coded_at_another_size = text.value("coded_at_another_size", false);
    info.soft_pulldown = text.value("soft_pulldown", false);
    info.monochrome_h264 = text.value("monochrome_h264", false);
    info.vvc_palette = text.value("vvc_palette", false);
    if (const auto scaled = text.find("scaled_to"); scaled != text.end()) {
        info.scaled_to = std::pair(scaled->at(0).get<int>(), scaled->at(1).get<int>());
    }
    info.keeps_its_size = text.value("keeps_its_size", false);
    if (const auto via = text.find("resample_via"); via != text.end()) {
        info.resample_via = std::pair(via->at(0).get<int>(), via->at(1).get<int>());
    }
    if (const auto grain = text.find("film_grain"); grain != text.end()) {
        info.film_grain = film_grain_from_names(grain->get<std::vector<std::string>>());
    }
    if (const auto with = text.find("with_film_grain"); with != text.end()) {
        info.with_film_grain = with->get<bool>();
    }
    return info;
}

namespace {

// Serializes manual crop edges as [top, bottom, left, right].
nlohmann::json edges_json(const CropEdges& edges) {
    return nlohmann::json::array({edges.top, edges.bottom, edges.left, edges.right});
}

CropEdges edges_from(const nlohmann::json& text) {
    if (!text.is_array() || text.size() != 4) {
        return {};
    }
    return {text[0].get<int>(), text[1].get<int>(), text[2].get<int>(), text[3].get<int>()};
}

}  // namespace

nlohmann::json options_json(const VmafOptions& options) {
    nlohmann::json text = {
        {"model", options.model},
        {"model_choice", options.model_choice},
        {"custom_model_path", options.custom_model_path},
        {"extra_features", options.extra_features},
        {"n_threads", options.n_threads},
        {"n_subsample", options.n_subsample},
        {"ssim_step", options.ssim_step},
        {"scale_algorithm", options.scale_algorithm},
        {"scale_direction", static_cast<int>(options.scale_direction)},
        {"model_choice_v1", options.model_choice_v1},
        {"model_v1", options.model_v1},
        {"model_choice_hdr", options.model_choice_hdr},
        {"model_hdr", options.model_hdr},
        {"range_start", options.range_start},
        {"range_end", options.range_end},
        {"range_in_frames", options.range_unit == RangeUnit::frames},
        {"range_in_milliseconds", options.range_unit == RangeUnit::milliseconds},
        {"gpu_decode", options.gpu_decode},
        {"vvc_on_gpu", options.vvc_on_gpu},
        {"gpu_vendor", static_cast<int>(options.gpu_vendor)},
        {"vmaf_on_gpu", options.vmaf_on_gpu},
        {"cambi_on_gpu", options.cambi_on_gpu},
        {"ciede2000_on_gpu", options.ciede2000_on_gpu},
        {"ms_ssim_on_gpu", options.ms_ssim_on_gpu},
        {"vship_build", static_cast<int>(options.vship_build)},
        {"crop_mode", static_cast<int>(options.crop_mode)},
        {"manual_source_crop", edges_json(options.manual_source_crop)},
        {"manual_test_crop", edges_json(options.manual_test_crop)}
    };
    // Emit metric toggles by their "compute_<key>" names; omit off plane metrics to keep JSON stable.
    for (const MetricDefinition& metric : metrics()) {
        if (metric.has_switch() && (!metric.is_plane() || options.switches.on(metric))) {
            text[std::string(metric.ffmpeg_binding->bool_option)] = options.switches.on(metric);
        }
    }
    if (options.leads.any()) {
        // Omit lead fields when zero.
        text["source_lead_frames"] = options.leads.source;
        text["test_lead_frames"] = options.leads.test;
    }
    if (options.source_lead_near > 0 || options.test_lead_near > 0) {
        text["source_lead_near"] = options.source_lead_near;
        text["test_lead_near"] = options.test_lead_near;
    }
    if (options.resample_test) {
        // Pass resolution-test target so the child scales and pairs frames identically to the parent.
        text["resample_test"] = nlohmann::json(resample_target_to_dict(options.resample_test));
    }
    return text;
}

VmafOptions options_from(const nlohmann::json& text) {
    VmafOptions options;
    text.at("model").get_to(options.model);
    text.at("model_choice").get_to(options.model_choice);
    text.at("custom_model_path").get_to(options.custom_model_path);
    text.at("extra_features").get_to(options.extra_features);
    text.at("n_threads").get_to(options.n_threads);
    text.at("n_subsample").get_to(options.n_subsample);
    options.ssim_step = text.value("ssim_step", 1);
    text.at("scale_algorithm").get_to(options.scale_algorithm);
    options.scale_direction = static_cast<ScaleDirection>(text.at("scale_direction").get<int>());
    // Core VMAF/XPSNR switches are required; plane and optional switches default to false.
    for (const MetricDefinition& metric : metrics()) {
        if (metric.has_switch()) {
            const std::string name(metric.ffmpeg_binding->bool_option);
            const bool required =
                metric.key == "vmaf" || metric.key == "vmaf_neg" || metric.key == "vmaf_v1" || metric.key == "xpsnr";
            options.switches.set(metric, required ? text.at(name).get<bool>() : text.value(name, false));
        }
    }
    text.at("model_choice_v1").get_to(options.model_choice_v1);
    text.at("model_v1").get_to(options.model_v1);
    options.model_choice_hdr = text.value("model_choice_hdr", std::string(auto_model_choice));
    options.model_hdr = text.value("model_hdr", std::string());
    text.at("range_start").get_to(options.range_start);
    text.at("range_end").get_to(options.range_end);
    // If both flags are set, frames take precedence over milliseconds.
    options.range_unit = text.value("range_in_frames", false)         ? RangeUnit::frames
                         : text.value("range_in_milliseconds", false) ? RangeUnit::milliseconds
                                                                      : RangeUnit::seconds;
    text.at("gpu_decode").get_to(options.gpu_decode);
    text.at("vvc_on_gpu").get_to(options.vvc_on_gpu);
    options.gpu_vendor = static_cast<GpuVendor>(text.at("gpu_vendor").get<int>());
    text.at("vmaf_on_gpu").get_to(options.vmaf_on_gpu);
    // Backward compatibility: older requests lacked per-metric GPU switches and followed vmaf_on_gpu.
    options.cambi_on_gpu = text.value("cambi_on_gpu", options.vmaf_on_gpu);
    options.ciede2000_on_gpu = text.value("ciede2000_on_gpu", options.vmaf_on_gpu);
    options.ms_ssim_on_gpu = text.value("ms_ssim_on_gpu", options.vmaf_on_gpu);
    options.vship_build = static_cast<VshipBuild>(text.at("vship_build").get<int>());
    options.crop_mode = static_cast<CropMode>(text.at("crop_mode").get<int>());
    // Optional fields absent in runs saved before manual crops existed.
    options.manual_source_crop = edges_from(text.value("manual_source_crop", nlohmann::json()));
    options.manual_test_crop = edges_from(text.value("manual_test_crop", nlohmann::json()));
    options.leads = Leads{text.value("source_lead_frames", 0LL), text.value("test_lead_frames", 0LL)};
    options.source_lead_near = std::max(0.0, text.value("source_lead_near", 0.0));
    options.test_lead_near = std::max(0.0, text.value("test_lead_near", 0.0));
    if (const auto test = text.find("resample_test"); test != text.end() && !test->is_null()) {
        options.resample_test = resample_target_from_dict(*test);
    }
    return options;
}

nlohmann::json crop_json(const std::optional<CropBox>& crop) {
    return crop ? nlohmann::json{{"w", crop->w}, {"h", crop->h}, {"x", crop->x}, {"y", crop->y}} : nlohmann::json();
}

std::optional<CropBox> crop_from(const nlohmann::json& text) {
    if (text.is_null()) {
        return std::nullopt;
    }
    return CropBox{text.at("w").get<int>(), text.at("h").get<int>(), text.at("x").get<int>(), text.at("y").get<int>()};
}

nlohmann::json pair_json(const RunEnvironment& environment, const VideoInfo& source, const VideoInfo& distorted,
                         const VmafOptions& options, const CropPair& crops) {
    return {{"ffmpeg", environment.ffmpeg},
            {"ffprobe", environment.ffprobe},
            {"source", video_json(source)},
            {"distorted", video_json(distorted)},
            {"options", options_json(child_options(options))},
            {"source_crop", crop_json(crops.first)},
            {"distorted_crop", crop_json(crops.second)}};
}

PassPair pair_from(const nlohmann::json& request) {
    PassPair pair;
    request.at("ffmpeg").get_to(pair.environment.ffmpeg);
    request.at("ffprobe").get_to(pair.environment.ffprobe);
    pair.source = video_from(request.at("source"));
    pair.distorted = video_from(request.at("distorted"));
    pair.options = options_from(request.at("options"));
    pair.crops = {crop_from(request.at("source_crop")), crop_from(request.at("distorted_crop"))};
    return pair;
}

}  // namespace vml
