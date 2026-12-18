#include "vml/results_document.h"

#include <algorithm>

#include "vml/build_info.h"
#include "vml/frame_pairing.h"
#include "vml/metrics.h"
#include "vml/platform/system.h"
#include "vml/results_summary.h"
#include "vml/score_summary.h"

namespace vml {

namespace {

using Json = nlohmann::ordered_json;

// Converts an optional path to a UTF-8 JSON string or null.
Json path_or_null(const std::optional<std::filesystem::path>& path) {
    return path ? Json(platform::path_text(*path)) : Json(nullptr);
}

// Attaches optional CLI-written output file paths to a video JSON entry.
void add_files(Json& entry, const std::optional<std::filesystem::path>& csv,
               const std::optional<std::filesystem::path>& frames_json,
               const std::optional<std::filesystem::path>& run_file) {
    if (csv) {
        entry["csv"] = platform::path_text(*csv);
    }
    if (frames_json) {
        entry["frames_json"] = platform::path_text(*frames_json);
    }
    if (run_file) {
        entry["run_file"] = platform::path_text(*run_file);
    }
}

void add_notes(Json& entry, const std::vector<std::string>& notes, const std::vector<std::string>& codes) {
    if (!notes.empty()) {
        entry["notes"] = notes;
        entry["note_codes"] = codes;
    }
}

void add_error(Json& entry, const std::string& error, const std::string& code) {
    if (!error.empty()) {
        entry["error"] = error;
        entry["error_code"] = code;
    }
}

Json display_json(const ResultsDisplay& display) {
    Json entry = cvvdp_display_entry(display.name, display.result);
    if (display.result != nullptr) {
        entry["from_saved_scores"] = display.from_saved_scores ? Json(*display.from_saved_scores) : Json(nullptr);
    }
    if (display.own_run) {
        Json record;
        add_video_record(record, display.facts, nullptr, display.name);
        entry["timings"] = record["timings"];
    }
    add_files(entry, display.csv, display.frames_json, display.run_file);
    add_notes(entry, display.notes, display.note_codes);
    add_error(entry, display.error, display.error_code);
    return entry;
}

void add_failures(Json& entry, const std::vector<ResultsFailure>& failures) {
    if (failures.empty()) {
        return;
    }
    Json failed = Json::object();
    Json codes = Json::object();
    for (const ResultsFailure& failure : failures) {
        failed[failure.metric] = failure.why;
        codes[failure.metric] = failure.code;
    }
    entry["failed_metrics"] = failed;
    // Only emit failed_metric_codes when all failures carry machine codes (GUI runs omit them).
    if (std::none_of(failures.begin(), failures.end(), [](const ResultsFailure& f) { return f.code.empty(); })) {
        entry["failed_metric_codes"] = codes;
    }
}

void add_scores(Json& entry, const ResultsEntry& video) {
    const ComparisonResult& result = *video.result;
    entry["from_saved_scores"] = video.from_saved_scores ? Json(*video.from_saved_scores) : Json(nullptr);
    entry["compared_frames"] = scored_frame_count(result);
    entry["frame_sync"] = frame_pairing_json(result);
    entry["vmaf_model"] = result.model;
    entry["reference_crop"] = summary_crop_json(result.source_crop);
    entry["test_crop"] = summary_crop_json(result.distorted_crop);
    Json scored = Json::object();  // preserve canonical metric order
    if (video.summaries != nullptr) {
        for (const MetricDefinition& metric : metrics()) {
            if (const auto found = video.summaries->find(std::string(metric.key)); found != video.summaries->end()) {
                scored[found->first] = found->second;
            }
        }
    }
    entry["metrics"] = scored;
}

}  // namespace

std::string results_status(bool complete, bool any_scored, bool failed, bool cancelled) {
    if (complete && !failed) {
        return "ok";
    }
    if (cancelled && !failed) {
        return "cancelled";
    }
    return any_scored ? "partial" : "failed";
}

Json results_head(bool cancelled) {
    return Json{{"app", "VideoMetricsLab"}, {"url", project_url},       {"version", VML_VERSION},
                {"commit", build_commit()}, {"format", results_format}, {"cancelled", cancelled}};
}

Json results_entry(const ResultsEntry& video) {
    Json entry{{"path", platform::path_text(video.path)},
               {"reference", platform::path_text(video.reference)},
               {"label", video.label},
               {"status", video.status}};
    if (video.info != nullptr) {
        add_media(entry, *video.info);
    }
    entry["bitrate"] = bitrate_stats_json(video.bitrate);
    add_error(entry, video.error, video.error_code);
    add_notes(entry, video.notes, video.note_codes);
    add_files(entry, video.csv, video.frames_json, video.run_file);
    if (!video.segment_files.empty()) {
        Json files = Json::array();
        for (const std::filesystem::path& file : video.segment_files) {
            files.push_back(platform::path_text(file));
        }
        entry["segment_files"] = files;
    }
    if (!video.alignment.is_null()) {
        entry["alignment"] = video.alignment;
    }
    if (!video.stills.is_null()) {
        entry["stills"] = video.stills;
    }
    add_failures(entry, video.failures);
    if (video.result != nullptr) {
        add_scores(entry, video);
    }
    entry["variant_of"] = path_or_null(video.variant_of);
    if (!video.cvvdp_display.empty()) {
        entry["cvvdp_display"] = video.cvvdp_display;
    }
    if (!video.displays.empty()) {
        Json displays = Json::array();
        for (const ResultsDisplay& display : video.displays) {
            displays.push_back(display_json(display));
        }
        entry["cvvdp_displays"] = displays;
    }
    add_video_record(entry, video.facts, video.result, video.cvvdp_display);
    if (!video.gate.is_null()) {
        entry["gate"] = video.gate;
    }
    return entry;
}

Json results_document(const VideoInfo* reference, const std::vector<ResultsEntry>& entries, bool cancelled,
                      const RunRecord* record, const std::optional<BitrateStats>& reference_bitrate) {
    Json document = results_head(cancelled);
    Json source = nullptr;
    if (reference != nullptr) {
        source = Json{{"path", platform::path_text(reference->path)}};
        add_media(source, *reference);
        source["bitrate"] = bitrate_stats_json(reference_bitrate);
    }
    document["reference"] = source;
    document["videos"] = Json::array();
    if (record != nullptr) {
        add_run_record(document, *record);
    }
    for (const ResultsEntry& entry : entries) {
        document["videos"].push_back(results_entry(entry));
    }
    return document;
}

}  // namespace vml
