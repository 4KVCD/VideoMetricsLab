// Multi-sequence BD-rate report generation (per-sequence, per-group, and
// overall mean/median) plus Markdown table, CSV, and JSON formatters.
#pragma once

#include <nlohmann/json.hpp>

#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "vml/rate_table.h"
#include "vml/scored_part.h"

namespace vml {

// Returns text columns eligible for grouping (all columns except sequence, kbps, and metrics).
std::vector<std::string> group_columns(const RateTable& table);

// Per-metric BD-rate percentages (nullopt if unavailable).
struct BdRateRow {
    std::map<std::string, std::optional<double>> percent;
};

struct BdRateSequence {
    std::string name;
    std::string group;  // group column value from anchor encodes
    std::size_t anchor_encodes = 0;
    std::size_t test_encodes = 0;
    BdRateRow row;
    std::map<std::string, std::string> why;  // per-metric reason when BD-rate is unavailable
};

// Aggregate mean and median across all sequences (`group` empty) or one group.
struct BdRateSummary {
    std::string group;
    std::size_t sequences = 0;
    BdRateRow mean;
    BdRateRow median;
};

struct BdRateReport {
    std::vector<std::string> metrics;       // metric columns in registry order
    std::optional<std::string> group_by;
    std::vector<BdRateSequence> sequences;  // sorted by name
    BdRateSummary all;
    std::vector<BdRateSummary> groups;      // sorted by name
    std::vector<std::string> warnings;
};

// Configuration for bd_rate_report().
struct BdRateOptions {
    // Explicit metric keys to include (nullopt = all metrics present in either table).
    std::optional<std::vector<std::string>> metrics;
    // Optional anchor text column name (from group_columns()) for subgroup summaries.
    std::optional<std::string> group_by;
    // Warn when neither table has data for a requested metric (disabled in GUI tab).
    bool warn_of_metrics_neither_has = true;
    // Collapse exact (kbps, score) duplicate points (used by GUI tab; CLI treats as tied).
    bool copies_once = false;
};

// Computes per-sequence and summary BD-rates of `test` vs. `anchor`.
// Throws std::runtime_error if `group_by` is missing from `anchor`.
BdRateReport bd_rate_report(const RateTable& anchor, const RateTable& test, const BdRateOptions& options);

// Formats a BD-rate as "+1.2%" / "-0.0%" (matching Python `{:+.1f}%`), or "n/a".
std::string bd_rate_percent_text(const std::optional<double>& value);

// Formats the report as a Markdown table with summary, group, and sequence rows.
std::string bd_rate_table(const BdRateReport& report, const std::string& anchor_name, const std::string& test_name);

// Formats the report as UTF-8 BOM + CRLF CSV with full-precision percentages.
std::string bd_rate_csv(const BdRateReport& report);

// Schema format identifier for bd_rate_json() output.
inline constexpr const char* bd_rate_format = "bdrate-1";

// Serializes the report as full-precision JSON (`anchor`/`test` identify sources;
// `anchor_name`/`test_name` are display names).
nlohmann::ordered_json bd_rate_json(const BdRateReport& report, const std::string& anchor, const std::string& test,
                                    const std::string& anchor_name, const std::string& test_name);

}  // namespace vml
