// Internal declarations shared across the metric_cache implementation files
// (metric_cache.cpp, metric_cache_load.cpp, metric_cache_lookup.cpp, saved_video_records.cpp,
// and metric_cache_maintenance.cpp). Private to vml_core.
#pragma once

#include <nlohmann/json.hpp>

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "folder_edit.h"
#include "saved_score_files.h"
#include "vml/analysis_request.h"
#include "vml/device.h"
#include "vml/results.h"

namespace vml::cache_parts {

// Subdirectory under the cache root holding v2 comparisons.
inline constexpr const char* format_folder = "v2";
// Dot-prefixed folder for set-aside mixed-scaler directories (ignored by comparison listings).
inline constexpr const char* replaced_folder = ".replaced";

// Extracts the metric key from a score filename "<key>_<hash>.npz", or nullopt for other files.
inline std::optional<std::string> score_file_key(std::string_view name) {
    const std::size_t hash = name.rfind('_');
    if (!name.ends_with(".npz") || hash == std::string_view::npos || hash == 0) {
        return std::nullopt;
    }
    return std::string(name.substr(0, hash));
}

// Computes the SHA-256 comparison folder name from source/distorted file identities and recipe JSON.
std::string hash_of(const std::string& source_identity, const std::string& distorted_identity,
                    const nlohmann::json& recipe_identity);

// Builds the pre-2026-10-03 recipe identity (always includes `scale_algorithm`, omits `resample_test.scaler`).
nlohmann::json older_identity(const ComparisonRecipe& recipe);

// Populates `model` and `choice` for VMAF / VMAF v1 / HDR VMAF from a loaded score's provenance and matching spec.
void loaded_model(const MetricResultSet& results, const std::vector<MetricRequestSpec>& specs, const std::string& key,
                  std::string& model, std::optional<std::string>& choice);

// Writes a comparison's identity.json (file identities, sampled hashes, video/stream fingerprints, test rate).
// When `only_if_missing` is true, preserves an existing identity.json.
void record_identity(FolderEdit& edit, const std::filesystem::path& directory, const std::filesystem::path& source,
                     const std::filesystem::path& distorted, const ComparisonRecipe& recipe,
                     bool only_if_missing);

// Persists stream-confirmed relocated file identities into `directory`/identity.json; returns true if any were added.
bool record_confirmed(const std::filesystem::path& directory);

// Updates paths in context.json and identity.json after files are relocated, preserving context.json's mtime.
// Throws std::runtime_error if files cannot be read or if a resolution test moves without its reference.
void rewrite_saved_paths(FolderEdit& edit, const std::filesystem::path& folder,
                         const std::optional<std::filesystem::path>& source,
                         const std::optional<std::filesystem::path>& distorted);

// True if `context` holds scores scaled with a different algorithm than `recipe` (legacy v2.4-v3.1.1 rename bug).
bool made_with_another_scaler(const nlohmann::json& context, const ComparisonRecipe& recipe);

// Cached comparison directory bundled with its parsed context.json and derived PairFacts.
struct SavedFolder {
    std::filesystem::path directory;
    nlohmann::json context;
    PairFacts pair;
};
// Finds `recipe`'s comparison folder if it is currently stored under another scaling algorithm's hash.
std::optional<SavedFolder> folder_under_another_scaler(const std::filesystem::path& base,
                                                       const std::filesystem::path& source,
                                                       const std::filesystem::path& distorted,
                                                       const ComparisonRecipe& recipe);

// Reconstructs a ComparisonResult and label directly from a context.json object.
std::optional<std::pair<ComparisonResult, std::string>> comparison_of(const nlohmann::json& context);

// Deletes existing .npz files in `directory` if its stored crops differ from the new `context`.
void forget_scores_of_another_picture(const std::filesystem::path& directory, const nlohmann::json& context);

// Loads cached sequence scores for `spec.key` saved with different parameters (e.g. other CVVDP display presets).
std::vector<std::pair<nlohmann::json, double>> other_parameters(const std::filesystem::path& directory,
                                                                const MetricRequestSpec& spec, bool ranged,
                                                                const ComparisonRecipe& recipe);

// Loads a single valid metric score from `folder` matching `spec` and preferred `backend` (skipping stale scores).
std::optional<LoadedMetric> load_metric(const SavedFolder& folder, const MetricRequestSpec& spec, Device backend);

}  // namespace vml::cache_parts
