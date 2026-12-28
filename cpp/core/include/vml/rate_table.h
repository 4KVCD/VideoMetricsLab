// Rate-distortion encode tables loaded from CSV, results JSON, or run files
// as input to BD-rate calculations (bd_rate_report.h).
#pragma once

#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "vml/scored_part.h"

namespace vml {

// Collection of encodes (sequence, kbps, metric scores) for one encoder.
struct RateTable {
    struct Encode {
        std::string sequence;
        double kbps = 0;
        std::map<std::string, std::optional<double>> scores;  // metric key -> score (nullopt if blank)
        std::map<std::string, std::string> text;              // non-metric columns by lowercase name
        std::string reference;                                // reference path for scored comparisons
        // Distorted filename if `kbps` includes audio/container overhead (triggers warning); empty otherwise.
        std::string whole_file_video{};
        bool operator==(const Encode&) const = default;
    };
    std::vector<std::string> metric_keys;  // metric columns in registry order
    std::vector<std::string> columns;      // all lowercase column names
    std::vector<Encode> encodes;
};

// Parses an RFC 4180 CSV rate table (must include `sequence` and `kbps` columns).
// Throws std::runtime_error citing `name` on syntax or schema errors.
RateTable read_rate_table(std::string_view text, const std::string& name);

// Parses either JSON (results document, `--batch`, or `.metrics.json` run file)
// or CSV into a RateTable. `stat` selects which JSON summary statistic to read
// (default `"score"`; non-`"score"` throws for CSV). Skips ranged, failed, or
// bitrate-less entries and throws std::runtime_error if none remain.
RateTable read_rate_file(std::string_view text, const std::string& name, const std::string& stat = "score");

// Serializes `table` to CRLF CSV without a BOM (for `compare --scores-csv` and scripts).
std::string rate_table_csv(const RateTable& table);

// A scored video contributes one encode or a reason for leaving it out.
struct RateEncoding {
    std::optional<RateTable::Encode> encode;
    RateRefusal refusal;
};
RateEncoding rate_encode(const ComparisonResult& result, const std::string& stat = "score");

// Builds user-facing warnings for encodes whose bitrate reflects the whole file
// (including audio) rather than the video stream alone.
std::vector<std::string> whole_file_rate_warnings(const RateTable& table);

}  // namespace vml
