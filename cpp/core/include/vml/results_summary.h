// Summary JSON/CSV formatters for comparison results (CLI `--json` and GUI
// Export Results; see docs/RESULTS_JSON.md).
#pragma once

#include <nlohmann/json.hpp>

#include <optional>
#include <string>
#include <vector>

#include "vml/cvvdp.h"
#include "vml/results.h"
#include "vml/video.h"

namespace vml {

// Results document schema version (additive updates keep version 2:
// `cvvdp_displays`, `run`, `machine`, `summary_rules`, per-video `run_record`).
inline constexpr int results_format = 2;

// Format version tags for auxiliary JSON exports (see docs/schemas/).
inline constexpr const char* segments_format = "segments-1";
inline constexpr const char* segments_report_format = "segments-report-1";
inline constexpr const char* frames_format = "frames-1";
inline constexpr const char* worst_frames_format = "worst-frames-1";
inline constexpr const char* worst_frames_report_format = "worst-frames-report-1";

// Standard header object: "app", "version", "commit", and "format".
nlohmann::ordered_json document_head(const nlohmann::ordered_json& format);

// Converts optional double to JSON ("inf"/"-inf" for infinities, null for nullopt/NaN) and back.
nlohmann::ordered_json json_number(const std::optional<double>& value);
std::optional<double> summary_number(const nlohmann::ordered_json& number);

// Builds the summary JSON object for metric `key` in `result` (score, frame
// count, backend, median/stddev/min/max, worst 10/5/1/0.1% percentiles,
// identical frames, score-band percentages, or `per_second` for CVVDP), or std::nullopt.
std::optional<nlohmann::ordered_json> metric_summary(const ComparisonResult& result, const std::string& key);

// Statistic names accepted by CLI options (`--stat`, quality gates, `diff`).
const std::vector<std::string>& summary_statistics();

// Parses the CvvdpSettings recorded in a CVVDP score's provenance, or std::nullopt.
std::optional<CvvdpSettings> cvvdp_display_of(const SequenceMetricResult& cvvdp);

// Builds one `"cvvdp_displays"` entry (name, score, parameters, full summary).
nlohmann::ordered_json cvvdp_display_entry(const std::string& name, const ComparisonResult* result);

// Serializes an optional CropBox as `{x, y, width, height}` or null.
nlohmann::ordered_json summary_crop_json(const std::optional<CropBox>& box);

// Appends video media metadata (geometry, codec, bitrate, color, film grain) to `entry`.
void add_media(nlohmann::ordered_json& entry, const VideoInfo& info);

// Flattens a results JSON document into UTF-8+BOM CRLF CSV (one row per video,
// dotted JSON paths as column headers like `"metrics.vmaf.median"`).
std::string results_csv(const nlohmann::ordered_json& document);

}  // namespace vml
