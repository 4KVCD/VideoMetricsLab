// Tabular score summaries (one row per metric with frame statistics and
// provenance), shared by the Saved Results details panel, GUI export menus, and
// CLI `--score-summary`.
#pragma once

#include <chrono>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "vml/bitrate_stats.h"
#include "vml/results.h"
#include "vml/stats.h"

namespace vml {

// Project homepage URL included in exported JSON headers.
inline constexpr const char* project_url = "https://github.com/4KVCD/VideoMetricsLab";

// Format identifier written to score-summary JSON's "format" field.
inline constexpr const char* score_summary_format = "score-summary-1";

// Optional column keys after metric and score (Settings::saved_details_columns),
// in display order: frame stats ("median", "stdev", "min", "max", "worst_10",
// "worst_5", "worst_1", "worst_0_1", "bands"), provenance ("model", "made",
// "device"), and timestamp ("saved").
const std::vector<std::string>& score_summary_column_keys();
// Known keys selected by the caller, once each in canonical order.
std::vector<std::string> score_summary_columns(const std::vector<std::string>& columns);
// English heading for a score-summary column (used in CSV and as translation source).
std::string score_summary_heading(const std::string& key);
// Subset of score_summary_column_keys() that are frame statistics ("median".."worst_0_1"),
// and accessor returning the corresponding value from `stats`.
const std::vector<std::string>& score_stat_keys();
double score_stat(const ScoreStats& stats, const std::string& key);

// One metric's summary row for a comparison.
struct ScoreSummaryRow {
    std::string key;
    std::optional<double> score;      // aggregate score using the metric's pooling
    std::optional<ScoreStats> stats;  // per-frame (or per-second for CVVDP) stats; nullopt if absent
    std::string device;               // "cpu" or "gpu"
    std::string made;                 // engine name and version
    std::string model;                // VMAF model or CVVDP display preset name (empty if N/A)
    std::optional<std::chrono::system_clock::time_point> saved;
};

// Builds summary rows for `result` in app metric order. `presets_json` resolves
// CVVDP display preset names; `saved` supplies optional per-metric timestamps.
std::vector<ScoreSummaryRow> score_summary(
    const ComparisonResult& result, const std::string& presets_json,
    const std::map<std::string, std::chrono::system_clock::time_point>& saved = {});

// One comparison's score summary entry for JSON/CSV export.
struct ScoreSummaryEntry {
    std::string label;
    std::filesystem::path test;
    std::filesystem::path reference;
    std::vector<ScoreSummaryRow> scores;
    // Bitrate statistics (bitrate_stats.h); nullopt if unavailable or unread.
    std::optional<BitrateStats> test_bitrate{};
    std::optional<BitrateStats> reference_bitrate{};
};

// Serializes `entries` as score-summary JSON containing only known `columns`
// (in canonical order) and per-comparison bitrate blocks (null if unknown).
nlohmann::ordered_json score_summary_json(const std::vector<ScoreSummaryEntry>& entries,
                                          const std::vector<std::string>& columns);
// Trailing CSV column headings for test-video bitrate statistics (duration,
// frames, average/min/max bitrate in kb/s).
const std::vector<std::string>& score_summary_bitrate_headings();
// Serializes `entries` as CSV (one row per metric) with values formatted at each
// metric's precision and test-video bitrate stats appended to each row.
std::string score_summary_csv(const std::vector<ScoreSummaryEntry>& entries, const std::vector<std::string>& columns);

}  // namespace vml
