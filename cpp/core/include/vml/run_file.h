// Standalone `.metrics.json` run file reader and writer (metrics written in
// registry order with sorted provenance parameters for deterministic output).
#pragma once

#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include <nlohmann/json.hpp>

#include "vml/results.h"

namespace vml {

// Double extension distinguishing run files from unrelated JSON files in dialogs.
inline constexpr std::string_view result_suffix = ".metrics.json";

// Thrown when a `.metrics.json` run file cannot be read or parsed.
class RunFileError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Serializes `result` under `label` (defaults to distorted filename); throws
// std::invalid_argument on non-finite metadata such as NaN fps.
std::string run_file_text(const ComparisonResult& result, const std::string& label);

// Writes `result` to `path`; throws std::runtime_error on I/O error.
void save_run(const ComparisonResult& result, const std::filesystem::path& path, const std::string& label);

// Parses a run file from raw text, pre-parsed JSON, or disk path (migrating
// legacy VMAF v1 scores into `"vmaf_v1"`). Throws RunFileError on failure.
std::pair<ComparisonResult, std::string> run_from_text(std::string text);
std::pair<ComparisonResult, std::string> run_from_json(const nlohmann::json& data);
std::pair<ComparisonResult, std::string> load_run(const std::filesystem::path& path);

}  // namespace vml
