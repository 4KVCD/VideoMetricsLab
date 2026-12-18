// The `bitrate` subcommand: inspects video stream packets via ffprobe (matching
// the Bitrate Viewer tab, vml/bitrate.h) and outputs summary tables, JSON, or
// per-frame/per-second/per-GOP CSV files.
#pragma once

#include <filesystem>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "arguments.h"
#include "common.h"
#include "vml/bitrate.h"
#include "vml/difference.h"
#include "vml/video.h"

namespace vml::cli {

// Runs `bitrate` with `chosen` settings; returns exit code 0 on success,
// 1 on file write error, 2 on usage error, 4 if a video could not be read,
// or 130 on Ctrl+C.
int bitrate(const BitrateArguments& arguments, const ChosenSettings& chosen);

// Per-video result for `bitrate`: metadata and packet data, or an error.
struct BitrateVideo {
    std::filesystem::path path;
    std::optional<VideoInfo> info;
    std::optional<BitrateData> data;
    std::string error;
    std::string error_code{};  // Machine-readable code from codes.h.
};

// Bitrate delta for `--difference` (first video minus second, aligned from start).
struct BitrateDifference {
    std::filesystem::path first;
    std::filesystem::path second;
    double average_kbps = 0;                   // Overall average bitrate difference (kbps).
    std::optional<double> average_percent;     // Percentage difference vs second video (unset if second is 0).
    std::optional<DifferenceSummary> seconds;  // Per-second delta over overlapping seconds.
};

// Computes BitrateDifference when exactly two readable videos are given; otherwise std::nullopt.
std::optional<BitrateDifference> bitrate_difference(const std::vector<BitrateVideo>& videos);

// Formats readable videos as a text table (rates in Mb/s), followed by the difference table if present.
std::string bitrate_table(const std::vector<BitrateVideo>& videos,
                          const std::optional<BitrateDifference>& difference = std::nullopt);

// Serializes all video results (stats or error) and optional difference as JSON.
nlohmann::ordered_json bitrate_json(const std::vector<BitrateVideo>& videos,
                                    const std::optional<BitrateDifference>& difference = std::nullopt);

// Writes per-frame, per-second, and per-GOP difference CSVs into `folder`
// (`<first>_minus_<second>_bitrate_*.csv`) and returns the written paths.
// Throws std::runtime_error on write failure.
std::vector<std::filesystem::path> write_difference_csvs(const BitrateVideo& first, const BitrateVideo& second,
                                                         const std::filesystem::path& folder, bool adjust_start,
                                                         std::set<std::filesystem::path>& reserved);

// Writes frames, seconds, and GOPs bitrate CSVs for `video` into `folder`
// using collision-free filenames (unique_output_paths). Throws std::runtime_error on failure.
std::vector<std::filesystem::path> write_bitrate_csvs(const BitrateVideo& video, const std::filesystem::path& folder,
                                                      bool adjust_start, std::set<std::filesystem::path>& reserved);

}  // namespace vml::cli
