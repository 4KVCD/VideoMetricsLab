#include "vml/run_file.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <variant>

#include "vml/build_info.h"
#include "vml/ffmpeg_run.h"
#include "vml/metrics.h"
#include "vml/model_select.h"
#include "vml/platform/system.h"
#include "vml/temp_files.h"
#include "vml/python_json.h"
#include "vml/python_text.h"
#include "vml/result_json.h"

namespace vml {

namespace {

// The run files' format, as the Python app's FORMAT_VERSION.
constexpr int format_version = 2;

using Json = nlohmann::ordered_json;

// A score as JSON allows it: NaN as null, the infinities as text.
Json json_float(double value) {
    if (std::isnan(value)) {
        return nullptr;
    }
    if (std::isinf(value)) {
        return value > 0 ? "Infinity" : "-Infinity";
    }
    return value;
}

// Python's float() of a text, which raises on anything but a number.
double float_or_throw(const std::string& text) {
    if (const std::optional<double> number = python_float(text)) {
        return *number;
    }
    throw std::invalid_argument("could not convert string to float: " + python_string_repr(text));
}

// A score read back from json_float's form.
double float_from_json(const nlohmann::json& value) {
    if (value.is_null()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (value.is_string()) {
        return float_or_throw(value.get<std::string>());
    }
    if (value.is_boolean()) {
        return value.get<bool>() ? 1.0 : 0.0;
    }
    return value.get<double>();
}

Json optional_text(const std::optional<std::string>& text) { return text ? Json(*text) : Json(nullptr); }

// The frame numbers, times and scores of a metric or of its timeline.
Json timeline_arrays(const std::vector<int>& frame, const std::vector<double>& time, const std::vector<float>& values) {
    Json frames = Json::array();
    for (const int number : frame) {
        frames.push_back(number);
    }
    Json times = Json::array();
    for (const double seconds : time) {
        times.push_back(json_float(seconds));
    }
    Json scores = Json::array();
    for (const float score : values) {
        scores.push_back(json_float(score));
    }
    return {{"frame", std::move(frames)}, {"time", std::move(times)}, {"values", std::move(scores)}};
}

Json metric_to_dict(const FrameMetricResult& metric) {
    Json data{{"key", metric.key}, {"provenance", provenance_to_dict(metric.provenance)}, {"kind", "frame"}};
    data.update(timeline_arrays(metric.frame, metric.time, metric.values));
    return data;
}

Json metric_to_dict(const SequenceMetricResult& metric) {
    Json data{{"key", metric.key},
              {"provenance", provenance_to_dict(metric.provenance)},
              {"kind", "sequence"},
              {"score", json_float(metric.score)}};
    if (metric.has_timeline()) {
        data["timeline"] = timeline_arrays(metric.frame, metric.time, metric.values);
    }
    return data;
}

// The frame numbers, times and scores read back, which must be as many each.
struct Timeline {
    std::vector<int> frame;
    std::vector<double> time;
    std::vector<float> values;
};

Timeline timeline_from(const nlohmann::json& frames, const nlohmann::json& times, const nlohmann::json& values,
                       const char* unequal) {
    Timeline timeline;
    for (const nlohmann::json& number : frames) {
        timeline.frame.push_back(number.get<int>());
    }
    for (const nlohmann::json& seconds : times) {
        timeline.time.push_back(float_from_json(seconds));
    }
    for (const nlohmann::json& score : values) {
        timeline.values.push_back(static_cast<float>(float_from_json(score)));
    }
    if (timeline.frame.size() != timeline.time.size() || timeline.time.size() != timeline.values.size()) {
        throw std::invalid_argument(unequal);
    }
    return timeline;
}

// A metric's result read back from metric_to_dict's form (_metric_from_dict).
std::variant<FrameMetricResult, SequenceMetricResult> metric_from_dict(const nlohmann::json& data) {
    if (!data.is_object()) {
        throw std::invalid_argument("metric result must be an object");
    }
    const nlohmann::json& key = python_item(data, "key");
    if (!key.is_string() || key.get_ref<const std::string&>().empty()) {
        throw std::invalid_argument("metric result key must be a non-empty string");
    }
    const nlohmann::json& provenance_data = python_item(data, "provenance");
    if (!provenance_data.is_object()) {
        throw std::invalid_argument("metric provenance must be an object");
    }
    const MetricProvenance provenance = provenance_from_dict(provenance_data);
    const nlohmann::json kind = data.value("kind", nlohmann::json());
    if (kind == "frame") {
        const nlohmann::json& frames = python_item(data, "frame");
        const nlohmann::json& times = python_item(data, "time");
        const nlohmann::json& values = python_item(data, "values");
        if (!frames.is_array() || !times.is_array() || !values.is_array()) {
            throw std::invalid_argument("frame metric arrays must be lists");
        }
        Timeline timeline =
            timeline_from(frames, times, values, "frame, time, and metric values must have equal lengths");
        return FrameMetricResult{key.get<std::string>(), std::move(timeline.frame), std::move(timeline.time),
                                 std::move(timeline.values), provenance};
    }
    if (kind == "sequence") {
        const double score = float_from_json(python_item(data, "score"));
        SequenceMetricResult result{key.get<std::string>(), score, provenance, {}, {}, {}};
        if (const auto timeline = data.find("timeline"); timeline != data.end() && timeline->is_object()) {
            Timeline read = timeline_from(python_item(*timeline, "frame"), python_item(*timeline, "time"),
                                          python_item(*timeline, "values"),
                                          "timeline frame, time, and values must have equal lengths");
            result.frame = std::move(read.frame);
            result.time = std::move(read.time);
            result.values = std::move(read.values);
        }
        return result;
    }
    throw std::invalid_argument("Unsupported metric result kind: " + python_repr_of(kind));
}

// A resolution test's target read back: ResampleTarget(**data).
std::optional<ResampleTarget> resample_target_from(const nlohmann::json& data) {
    if (data.is_null()) {
        return std::nullopt;
    }
    return resample_target_from_dict(data);
}

// Python's name of a JSON value's type, for the error it gives when a file
// holds something other than an object.
std::string python_type_name(const nlohmann::json& value) {
    switch (value.type()) {
        case nlohmann::json::value_t::null:
            return "NoneType";
        case nlohmann::json::value_t::boolean:
            return "bool";
        case nlohmann::json::value_t::number_integer:
        case nlohmann::json::value_t::number_unsigned:
            return "int";
        case nlohmann::json::value_t::number_float:
            return "float";
        case nlohmann::json::value_t::string:
            return "str";
        case nlohmann::json::value_t::array:
            return "list";
        default:
            return "dict";
    }
}

// A file saved while VMAF v1 was a model of the one VMAF column holds its v1
// scores as "vmaf": they become VMAF v1's, so that they show in the VMAF v1
// column and are never taken for VMAF v0.6.1's (_v1_from_old_vmaf_column).
void v1_from_old_vmaf_column(ComparisonResult& result) {
    const FrameMetricResult* vmaf = result.metric_results.frame("vmaf");
    const bool v1_choice = result.model_choice && !result.model_choice->empty() &&
                           is_builtin_model_choice(*result.model_choice);
    if (!v1_choice || vmaf == nullptr || result.metric_results.has("vmaf_v1")) {
        return;
    }
    MetricResultSet moved;
    for (const std::string& key : result.metric_results.keys()) {
        if (key == "vmaf") {
            moved.add(FrameMetricResult{"vmaf_v1", vmaf->frame, vmaf->time, vmaf->values, vmaf->provenance,
                                        vmaf->av1_grain_dav1d});
        } else if (const FrameMetricResult* frame = result.metric_results.frame(key)) {
            moved.add(*frame);
        } else if (const SequenceMetricResult* sequence = result.metric_results.sequence(key)) {
            moved.add(*sequence);
        }
    }
    result.metric_results = std::move(moved);
    result.model_v1 = result.model;
    result.model_choice_v1 = result.model_choice;
    result.model.clear();
    result.model_choice = std::string(auto_model_choice);
}

// The result's metrics in the registry's order (metrics()), then any other
// it has in its own order. A result keeps them in the order they came in,
// which a run's passes and its saved scores give differently: the same
// scores, saved after a run or from saved scores, would be different files.
std::vector<std::string> saved_order(const MetricResultSet& results) {
    std::vector<std::string> keys;
    for (const MetricDefinition& metric : metrics()) {
        if (results.has(std::string(metric.key))) {
            keys.emplace_back(metric.key);
        }
    }
    for (const std::string& key : results.keys()) {
        if (std::find(keys.begin(), keys.end(), key) == keys.end()) {
            keys.push_back(key);
        }
    }
    return keys;
}

// Whether `path`'s name ends as a variant's made-up one does (the
// synthetic_..._variant_path functions).
bool named_as_variant(const std::filesystem::path& path) {
    const std::string stem = platform::path_text(path.stem());
    return stem.ends_with(scale_direction_variant_suffix(ScaleDirection::source_to_distorted)) ||
           stem.ends_with(scale_direction_variant_suffix(ScaleDirection::distorted_to_source)) ||
           stem.ends_with(film_grain_variant_suffix(true)) || stem.ends_with(film_grain_variant_suffix(false)) ||
           cvvdp_display_variant_parent(path).has_value();
}

// The details' paths are the run's files. A run file of v2.6 or older, made
// from saved scores whose videos had been moved since, names the places they
// were scored at. A variant keeps its own: the run's path for it is made up,
// and only its details say which file it decodes.
void name_the_runs_files(ComparisonResult& result) {
    result.source_info.path = result.source;
    if (result.resample_target) {
        result.distorted_info.path = result.source;  // what the test decodes
    } else if (!named_as_variant(result.distorted)) {
        result.distorted_info.path = result.distorted;
    }
}

}  // namespace

std::string run_file_text(const ComparisonResult& result, const std::string& label) {
    Json metrics = Json::array();
    for (const std::string& key : saved_order(result.metric_results)) {
        if (const FrameMetricResult* frame = result.metric_results.frame(key)) {
            metrics.push_back(metric_to_dict(*frame));
        } else if (const SequenceMetricResult* sequence = result.metric_results.sequence(key)) {
            metrics.push_back(metric_to_dict(*sequence));
        }
    }
    Json payload{{"format_version", format_version},
                 {"label", label.empty() ? platform::path_text(result.distorted.stem()) : label},
                 {"source", python_path_text(result.source)},
                 {"distorted", python_path_text(result.distorted)},
                 {"fps", result.fps},
                 {"model", result.model},
                 {"model_choice", optional_text(result.model_choice)},
                 {"model_v1", result.model_v1},
                 {"model_choice_v1", optional_text(result.model_choice_v1)}};
    if (result.model_choice_hdr) {
        // Only with HDR VMAF, so every other run file stays as it was.
        payload["model_hdr"] = result.model_hdr;
        payload["model_choice_hdr"] = *result.model_choice_hdr;
    }
    payload["source_crop"] = crop_to_dict(result.source_crop);
    payload["distorted_crop"] = crop_to_dict(result.distorted_crop);
    payload["source_info"] = video_info_to_dict(result.source_info);
    payload["distorted_info"] = video_info_to_dict(result.distorted_info);
    payload["scale_direction"] = scale_direction_value(result.scale_direction);
    payload["scale_algorithm"] = result.scale_algorithm;
    payload["resample_target"] = resample_target_to_dict(result.resample_target);
    payload["compared_frame_count"] = result.compared_frame_count;
    if (result.scored_bit_rate) {
        // Only for scores of a part of the test video whose packets were read (KI-31).
        payload["scored_bit_rate"] = *result.scored_bit_rate;
    }
    if (result.source_bitrate || result.distorted_bitrate) {
        // Only where read for a report, so every other run file stays as it was.
        payload["bitrate"] = {{"source", bitrate_stats_json(result.source_bitrate)},
                              {"distorted", bitrate_stats_json(result.distorted_bitrate)}};
    }
    if (result.leads.any()) {
        // Only with a lead, so every other run file stays as it was.
        payload["lead_frames"] = {{"source", result.leads.source}, {"distorted", result.leads.test}};
    }
    payload["metric_results"] = std::move(metrics);
    // The build that saved the file (its scores say which made them)
    payload["saved_by"] = build_stamp();
    return python_json_line(payload);
}

void save_run(const ComparisonResult& result, const std::filesystem::path& path, const std::string& label) {
    const std::string text = run_file_text(result, label);
    write_file_whole(path, [&text](std::ostream& file) {
        file.write(text.data(), static_cast<std::streamsize>(text.size()));
    });
}

std::pair<ComparisonResult, std::string> run_from_text(std::string text) {
    nlohmann::json data;
    try {
        data = nlohmann::json::parse(python_json_readable(std::move(text)));
    } catch (const std::exception& error) {
        throw RunFileError(error.what());
    }
    return run_from_json(data);
}

std::pair<ComparisonResult, std::string> run_from_json(const nlohmann::json& data) {
    try {
        if (!data.is_object()) {
            throw std::invalid_argument("'" + python_type_name(data) + "' object has no attribute 'get'");
        }
        const nlohmann::json version = data.value("format_version", nlohmann::json());
        if (!version.is_number() || version.get<double>() != format_version) {
            throw std::invalid_argument("Unsupported analysis result format version: " + python_repr_of(version));
        }
        // Read where it is: a run of a film holds hundreds of thousands of
        // scores, not to be copied.
        const auto metric_data = data.find("metric_results");
        if (metric_data == data.end() || !metric_data->is_array()) {
            throw std::invalid_argument("metric_results must be a list");
        }
        ComparisonResult result;
        for (const nlohmann::json& item : *metric_data) {
            // A run file records no decoding marks (score_validity.h): its
            // scores say nothing of how their pair's AV1 film grain was added.
            std::visit(
                [&result](auto&& metric) {
                    metric.av1_grain_dav1d = false;
                    result.metric_results.add(std::move(metric));
                },
                metric_from_dict(item));
        }
        // In the order Python reads them, so that a file missing several
        // gives the same first complaint.
        result.source = platform::path_from_text(python_item(data, "source").get<std::string>());
        result.distorted = platform::path_from_text(python_item(data, "distorted").get<std::string>());
        result.fps = python_item(data, "fps").get<double>();
        result.model = python_item(data, "model").get<std::string>();
        result.source_crop = crop_from_dict(data.value("source_crop", nlohmann::json()));
        result.distorted_crop = crop_from_dict(data.value("distorted_crop", nlohmann::json()));
        result.source_info = video_info_from_dict(python_item(data, "source_info"));
        result.distorted_info = video_info_from_dict(python_item(data, "distorted_info"));
        result.scale_direction = scale_direction_from(python_item(data, "scale_direction").get<std::string>());
        result.scale_algorithm = python_item(data, "scale_algorithm").get<std::string>();
        result.resample_target = resample_target_from(python_item(data, "resample_target"));
        if (result.resample_target && result.resample_target->scaler == default_resample_scaler &&
            result.scale_algorithm != default_resample_scaler && is_scaler(result.scale_algorithm)) {
            // A test saved before tests had a scaling algorithm of their own
            // was made with the run's: the test and its path say so now, as
            // one added with it would.
            result.resample_target->scaler = result.scale_algorithm;
            result.distorted = synthetic_resample_distorted_path(result.source, *result.resample_target);
        }
        name_the_runs_files(result);
        result.compared_frame_count = python_item(data, "compared_frame_count").get<long long>();
        // 0 too: the part's packets were read and gave it no rate.
        if (const nlohmann::json rate = data.value("scored_bit_rate", nlohmann::json());
            rate.is_number_integer() && rate.get<long long>() >= 0) {
            result.scored_bit_rate = rate.get<long long>();
        }
        if (const nlohmann::json bitrate = data.value("bitrate", nlohmann::json()); bitrate.is_object()) {
            result.source_bitrate = bitrate_stats_from_json(bitrate.value("source", nlohmann::json()));
            result.distorted_bitrate = bitrate_stats_from_json(bitrate.value("distorted", nlohmann::json()));
        }
        read_lead_frames(data, result);  // a damaged one: the file is refused (RunFileError, below)
        const nlohmann::json& choice = python_item(data, "model_choice");
        result.model_choice = choice.is_null() ? std::nullopt : std::optional(choice.get<std::string>());
        const nlohmann::json model_v1 = data.value("model_v1", nlohmann::json());
        result.model_v1 = python_truthy(model_v1) ? model_v1.get<std::string>() : std::string();
        const nlohmann::json choice_v1 = data.value("model_choice_v1", nlohmann::json());
        result.model_choice_v1 = choice_v1.is_null() ? std::nullopt : std::optional(choice_v1.get<std::string>());
        if (const nlohmann::json model_hdr = data.value("model_hdr", nlohmann::json()); model_hdr.is_string()) {
            result.model_hdr = model_hdr.get<std::string>();
        }
        if (const nlohmann::json choice_hdr = data.value("model_choice_hdr", nlohmann::json()); choice_hdr.is_string()) {
            result.model_choice_hdr = choice_hdr.get<std::string>();
        }
        // A file that does not count its frames counts those its scores
        // have, as the Python app's ComparisonResult does.
        if (result.compared_frame_count <= 0) {
            if (const FrameScores frames = frame_scores_from_results(result.metric_results); !frames.frame.empty()) {
                result.compared_frame_count = frames.frame.back() + 1LL;
            }
        }
        v1_from_old_vmaf_column(result);
        return {std::move(result), python_str(python_item(data, "label"))};
    } catch (const RunFileError&) {
        throw;
    } catch (const std::exception& error) {
        throw RunFileError(error.what());
    }
}

std::pair<ComparisonResult, std::string> load_run(const std::filesystem::path& path) {
    std::optional<std::string> text = platform::read_file(path);  // (not const: moved out below)
    if (!text) {
        throw RunFileError("Could not read " + platform::path_text(path));
    }
    return run_from_text(std::move(*text));
}

}  // namespace vml
