// Shared whole-stream bitrate summary statistics and JSON serialization used
// across results JSON, score summaries, run files, and `vml-cli bitrate --json`.
#pragma once

#include <map>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace vml {

struct BitrateData;

struct BitrateStats {
    double duration_s = 0;    // stream duration from first packet start to last packet end
    long long frames = 0;     // packet/frame count
    long long bytes = 0;      // video stream payload bytes (excluding container overhead)
    double average_kbps = 0;
    double minimum_kbps = 0;  // lowest 1-second bin bitrate
    double maximum_kbps = 0;  // highest 1-second bin bitrate

    bool operator==(const BitrateStats&) const = default;
};

BitrateStats bitrate_stats(const BitrateData& data);

// Serializes `stats` to JSON (rates rounded to 0.1 kbps matching float bin precision), or null.
nlohmann::ordered_json bitrate_stats_json(const std::optional<BitrateStats>& stats);

// Ordered JSON field names for a BitrateStats object.
const std::vector<std::string>& bitrate_stats_keys();

// Deserializes a BitrateStats JSON block, or nullopt if null/invalid.
std::optional<BitrateStats> bitrate_stats_from_json(const nlohmann::json& block);

// Session cache mapping (sampled hash + size/mtime key) to computed BitrateStats.
using SavedBitrateStats = std::map<std::string, std::optional<BitrateStats>>;

}  // namespace vml
