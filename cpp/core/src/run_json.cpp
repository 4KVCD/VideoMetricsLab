#include "score_payload.h"
#include "vml/run_json.h"

#include "ipc_json.h"

#include <algorithm>
#include <fstream>
#include <utility>

#include "vml/film_grain_detect.h"
#include "vml/metrics.h"
#include "vml/platform/system.h"
#include "vml/result_json.h"
#include "vml/run_status.h"

namespace vml {

namespace {

nlohmann::json provenance_json(const MetricProvenance& provenance) {
    nlohmann::json result{{"implementation", provenance.implementation},
            {"implementation_version", provenance.implementation_version},
            {"compute_backend", provenance.compute_backend},
            {"implementation_compatibility_id", provenance.implementation_compatibility_id},
            {"parameters", provenance.parameters},
            {"made_by", provenance.made_by},
            {"implementation_build", provenance.implementation_build}};
    const auto& gpu = provenance.adapter;
    if (!gpu.model.empty())
        result["adapter"] = {{"model", gpu.model}, {"uuid", gpu.uuid}, {"single", gpu.single},
                             {"duplicate_name", gpu.duplicate_name}};
    return result;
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
    if (const auto gpu = text.find("adapter"); gpu != text.end()) {
        gpu->at("model").get_to(provenance.adapter.model);
        gpu->at("uuid").get_to(provenance.adapter.uuid);
        gpu->at("single").get_to(provenance.adapter.single);
        gpu->at("duplicate_name").get_to(provenance.adapter.duplicate_name);
    }
    return provenance;
}

// Writes raw binary frame, time, and score arrays to `file`.
void write_numbers(std::ofstream& file, const std::vector<int>& frame, const std::vector<double>& time,
                   const std::vector<float>& values) {
    if (frame.size() != time.size() || frame.size() != values.size())
        throw std::runtime_error("Mismatched worker frame, time and score lengths.");
    ScorePayload::write(file, frame);
    ScorePayload::write(file, time);
    ScorePayload::write(file, values);
}

// Reads `count` raw binary frame, time, and score entries from `file`.
void read_numbers(std::ifstream& file, std::size_t count, std::vector<int>& frame, std::vector<double>& time,
                  std::vector<float>& values) {
    ScorePayload::read(file, count, frame);
    ScorePayload::read(file, count, time);
    ScorePayload::read(file, count, values);
}

}  // namespace

// Serializes DirectTaskOutput metadata to JSON and writes numeric score arrays
// (and 8-byte exact double sequence scores, preserving NaN) to `file_name` in `folder`.
nlohmann::json direct_output_json(const DirectTaskOutput& output, const std::filesystem::path& folder,
                                      std::string_view file_name) {
    nlohmann::json metrics = nlohmann::json::array();
    std::ofstream file(folder / file_name, std::ios::binary);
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
    ScorePayload::close(file);
    return {{"metrics", std::move(metrics)},
            {"source_crop", crop_json(output.source_crop)},
            {"distorted_crop", crop_json(output.distorted_crop)},
            {"compared_frame_count", output.compared_frame_count},
            {"failures", output.failures}};
}

DirectTaskOutput direct_output_from(const nlohmann::json& result, const std::filesystem::path& folder,
                                            std::string_view file_name) {
    DirectTaskOutput output;
    std::ifstream file(folder / file_name, std::ios::binary);
    ScorePayload payload(file);
    if (!result.at("metrics").is_array()) throw std::runtime_error("Invalid worker metric list.");
    for (const auto& metric : result.at("metrics")) {
        payload.column(metric.value("key", std::string{}));
        payload.take(ScorePayload::count(metric.at("count")), sizeof(int) + sizeof(double) + sizeof(float));
        if (metric.value("sequence", false)) {
            payload.take(1, sizeof(double));
        }
    }
    payload.finish();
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

namespace {

nlohmann::json int_pair_json(const std::pair<int, int>& size) { return {size.first, size.second}; }
std::pair<int, int> int_pair_from(const nlohmann::json& text) {
    return {text.at(0).get<int>(), text.at(1).get<int>()};
}

// Serializes manual crop edges as [top, bottom, left, right].
nlohmann::json edges_json(const CropEdges& edges) {
    return nlohmann::json::array({edges.top, edges.bottom, edges.left, edges.right});
}

CropEdges edges_from(const nlohmann::json& text) {
    return {text.at(0).get<int>(), text.at(1).get<int>(), text.at(2).get<int>(), text.at(3).get<int>()};
}

template <class Visit, class Video>
void visit_video(Visit& field, Video& info) {
    field.custom(
        "path", info.path, [](const std::filesystem::path& p) { return platform::path_text(p); },
        [](const nlohmann::json& j) { return platform::path_from_text(j.get<std::string>()); });
    field("width", info.width);
    field("height", info.height);
    field("fps", info.fps);
    field("duration", info.duration);
    field("nb_frames", info.nb_frames);
    field("codec_name", info.codec_name);
    field("profile", info.profile);
    field("sar", info.sar);
    field("pix_fmt", info.pix_fmt);
    field("bit_rate", info.bit_rate);
    field("bit_rate_whole_file", info.bit_rate_whole_file);
    field("bit_rate_estimated", info.bit_rate_estimated);
    field("nominal_fps", info.nominal_fps);
    field("average_fps", info.average_fps);
    field("color_range", info.color_range);
    field("color_space", info.color_space);
    field("color_transfer", info.color_transfer);
    field("color_primaries", info.color_primaries);
    field("mastering_display", info.mastering_display);
    field("content_light", info.content_light);
    field("chroma_location", info.chroma_location);
    field("format_name", info.format_name);
    field("start_offset", info.start_offset);
    field("lead_in", info.lead_in);
    field("timed_raw", info.timed_raw);
    field("rotation", info.rotation);
    field("coded_at_another_size", info.coded_at_another_size);
    field("soft_pulldown", info.soft_pulldown);
    field("monochrome_h264", info.monochrome_h264);
    field("vvc_palette", info.vvc_palette);
    field.optional("scaled_to", info.scaled_to, int_pair_json, int_pair_from);
    field("keeps_its_size", info.keeps_its_size);
    field.optional("resample_via", info.resample_via, int_pair_json, int_pair_from);
    field.optional(
        "film_grain", info.film_grain, [](unsigned kinds) { return film_grain_names(kinds); },
        [](const nlohmann::json& j) { return film_grain_from_names(j.get<std::vector<std::string>>()); });
    field.optional(
        "with_film_grain", info.with_film_grain, [](bool on) { return on; },
        [](const nlohmann::json& j) { return j.get<bool>(); });
}

template <class Visit, class Options>
void visit_options(Visit& field, Options& options) {
    field("model", options.model);
    field("model_choice", options.model_choice);
    field("custom_model_path", options.custom_model_path);
    field("n_threads", options.n_threads);
    field("n_subsample", options.n_subsample);
    field("ssim_step", options.ssim_step);
    field("scale_algorithm", options.scale_algorithm);
    field.enum_int("scale_direction", options.scale_direction);
    field("model_choice_v1", options.model_choice_v1);
    field("model_v1", options.model_v1);
    field("model_choice_hdr", options.model_choice_hdr);
    field("model_hdr", options.model_hdr);
    field("range_start", options.range_start);
    field("range_end", options.range_end);
    field("gpu_decode", options.gpu_decode);
    field("vvc_on_gpu", options.vvc_on_gpu);
    field.enum_int("gpu_vendor", options.gpu_vendor);
    field("devices", options.devices);
    field.enum_int("crop_mode", options.crop_mode);
    field.custom("manual_source_crop", options.manual_source_crop, edges_json, edges_from);
    field.custom("manual_test_crop", options.manual_test_crop, edges_json, edges_from);
    field("source_lead_frames", options.leads.source);
    field("test_lead_frames", options.leads.test);
    field("source_lead_near", options.source_lead_near);
    field("test_lead_near", options.test_lead_near);
    field.optional(
        "resample_test", options.resample_test,
        [](const ResampleTarget& target) { return nlohmann::json(resample_target_to_dict(target)); },
        [](const nlohmann::json& j) { return resample_target_from_dict(j); });
}

}  // namespace

nlohmann::json video_json(const VideoInfo& info) {
    ipc_json::Out out;
    visit_video(out, info);
    if (info.lcevc) out.text["lcevc"] = true;
    return std::move(out.text);
}

VideoInfo video_from(const nlohmann::json& text) {
    VideoInfo info;
    ipc_json::In in{text};
    visit_video(in, info);
    info.lcevc = text.value("lcevc", false);
    if (info.frame_rate_unknown()) {
        info.forget_frame_rate();  // clear FFmpeg's guessed rate on untimed raw streams
    }
    return info;
}

nlohmann::json options_json(const VmafOptions& options) {
    ipc_json::Out out;
    visit_options(out, options);
    out.text["range_in_frames"] = options.range_unit == RangeUnit::frames;
    out.text["range_in_milliseconds"] = options.range_unit == RangeUnit::milliseconds;
    for (const MetricDefinition& metric : metrics()) {
        if (metric.has_switch()) {
            out.text[std::string(metric.ffmpeg_binding->bool_option)] = options.switches.on(metric);
        }
    }
    return std::move(out.text);
}

VmafOptions options_from(const nlohmann::json& text) {
    VmafOptions options;
    ipc_json::In in{text};
    visit_options(in, options);
    // If both flags are set, frames take precedence over milliseconds.
    options.range_unit = text.at("range_in_frames").get<bool>()         ? RangeUnit::frames
                         : text.at("range_in_milliseconds").get<bool>() ? RangeUnit::milliseconds
                                                                        : RangeUnit::seconds;
    for (const MetricDefinition& metric : metrics()) {
        if (metric.has_switch()) {
            options.switches.set(metric, text.at(std::string(metric.ffmpeg_binding->bool_option)).get<bool>());
        }
    }
    options.leads = Leads{options.leads.source, options.leads.test};
    options.source_lead_near = std::max(0.0, options.source_lead_near);
    options.test_lead_near = std::max(0.0, options.test_lead_near);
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

std::pair<DirectMetricRequest, CropPair> direct_request_from(const nlohmann::json& request) {
    PassPair pair = pair_from(request);
    DirectMetricRequest input{.environment = std::move(pair.environment),
                              .source = std::move(pair.source),
                              .distorted = std::move(pair.distorted),
                              .options = std::move(pair.options),
                              .backends = request.at("backends").get<MetricBackends>(),
                              .cvvdp = {}};
    return {std::move(input), std::move(pair.crops)};
}

}  // namespace vml
