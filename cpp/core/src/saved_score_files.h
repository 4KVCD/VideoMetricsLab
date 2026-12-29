// Reading and writing individual `<key>_<hash>.npz` cached score files. Private to vml_core.
#pragma once

#include <nlohmann/json.hpp>

#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "score_validity.h"
#include "vml/analysis_request.h"
#include "vml/npz.h"
#include "vml/results.h"

namespace vml::cache_parts {

// Returns the MetricProvenance stored in a loaded metric variant.
const MetricProvenance& provenance_of(const MetricResult& metric);

// Returns true if score metadata matches the current cache format version.
bool current_format(const nlohmann::json& metadata);

// Returns lowercase hex SHA-256 of `text` (used for cache folder and score file names).
std::string sha256_hex(const std::string& text);

// Parses MetricProvenance from JSON, or returns nullopt if malformed.
std::optional<MetricProvenance> provenance_from(const nlohmann::json& data);

// Maps a Y-plane request to its plain metric key (saved_as) so both share one .npz file.
MetricRequestSpec saved_spec(const MetricRequestSpec& spec);

// Legacy path named directly after `spec.key` (still checked for old Y-plane saves).
std::filesystem::path own_metric_path(const std::filesystem::path& directory, const MetricRequestSpec& spec);

// Storage spec for `spec`, pinning perceptual metrics to the producing implementation's ID.
MetricRequestSpec stored_spec(const MetricRequestSpec& spec, const MetricProvenance& provenance);

// Atomically write the result to the path resolved from `stored` by the caller.
void store_metric(const std::filesystem::path& path, const FrameMetricResult& result,
                  const MetricRequestSpec& stored, const DecodingMarks& marks);
void store_metric(const std::filesystem::path& path, const SequenceMetricResult& result,
                  const MetricRequestSpec& stored, const DecodingMarks& marks);

// Raw NPZ score file contents: parsed metadata JSON object and named NpyArrays.
struct SavedScoreRecord {
    nlohmann::json metadata;
    std::map<std::string, NpyArray> arrays;
};

enum class ScoreRead { all, scalar };

// Reads and validates a score .npz file; returns nullopt if unreadable or malformed.
std::optional<SavedScoreRecord> read_score(const std::filesystem::path& path, ScoreRead mode = ScoreRead::all);

// Extracts the scalar "score" value from a sequence metric record, or nullopt if absent.
std::optional<double> single_score(const SavedScoreRecord& record);

// Decodes `record` if it matches `spec`, current format, and `marks`; otherwise nullopt.
std::optional<MetricResult> answer_of(const SavedScoreRecord& record, const MetricRequestSpec& spec,
                                      const DecodingMarks& marks);
// Reads `path` and delegates to answer_of(); returns nullopt if missing or mismatched.
std::optional<MetricResult> load_metric_file(const std::filesystem::path& path, const MetricRequestSpec& spec,
                                             const DecodingMarks& marks);

// Single-pass score-file read for Saved Results audits (saved_audit.h), returning both raw
// metadata (even for older formats) and the decoded SavedScore checked against `pair`.
struct SavedScoreFileRead {
    nlohmann::json metadata;
    std::optional<SavedScore> score;
};
SavedScoreFileRead read_saved_score_file(const std::filesystem::path& file, const PairFacts& pair);

// Lists `<key>_*.npz` files in `directory`, sorted by path.
std::vector<std::filesystem::path> score_files(const std::filesystem::path& directory, const std::string& key);

// Candidate score file matched during a fallback scan (e.g. coarser subsampling or alternate backend).
struct FoundScore {
    std::filesystem::path file;
    MetricRequestSpec request;
    SavedScoreRecord record;
};
// Match result: (rank, lower is better; matched request spec), or nullopt to skip.
using ScoreMatch = std::optional<std::pair<int, MetricRequestSpec>>;

// Scans `<key>_*.npz` files in `directory` (skipping `but`), returning current-format matches
// accepted by `match`, sorted by rank ascending then filename.
std::vector<FoundScore> matching_scores(const std::filesystem::path& directory, const std::string& key,
                                        const std::function<ScoreMatch(const SavedScoreRecord&)>& match,
                                        const std::filesystem::path& but = {},
                                        ScoreRead mode = ScoreRead::all);

}  // namespace vml::cache_parts
