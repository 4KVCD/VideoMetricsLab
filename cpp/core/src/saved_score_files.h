// A saved score's own file, <key>_<hash>.npz: named by the request it answers, written
// and read back. Private to vml_core.
#pragma once

#include <nlohmann/json.hpp>

#include <filesystem>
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

using LoadedMetric = std::variant<FrameMetricResult, SequenceMetricResult>;

// The provenance a loaded score was saved with.
const MetricProvenance& provenance_of(const LoadedMetric& metric);

// Whether a score file's metadata is of the format this app writes.
bool current_format(const nlohmann::json& metadata);

// The SHA-256 of `text`, in hex: what the folders and files are named by.
std::string sha256_hex(const std::string& text);

// A provenance read back; nothing for one of another shape.
std::optional<MetricProvenance> provenance_from(const nlohmann::json& data);

// The request whose file holds `spec`'s scores (a YUV metric's Y plane's: its plain
// metric's).
MetricRequestSpec saved_spec(const MetricRequestSpec& spec);

// The file named after `spec` itself, where its Y plane was saved at first.
std::filesystem::path own_metric_path(const std::filesystem::path& directory, const MetricRequestSpec& spec);

// The request a perceptual score is saved under: the implementation's that made it.
MetricRequestSpec stored_spec(const MetricRequestSpec& spec, const MetricProvenance& provenance);

// Saves a score for `spec` in the comparison's folder.
void store_metric(const std::filesystem::path& directory, const FrameMetricResult& result,
                  const MetricRequestSpec& spec, const DecodingMarks& marks);
void store_metric(const std::filesystem::path& directory, const SequenceMetricResult& result,
                  const MetricRequestSpec& spec, const DecodingMarks& marks);

// A saved score's metadata and arrays, or nothing if the file cannot be read.
std::optional<std::pair<nlohmann::json, std::map<std::string, NpyArray>>> read_score(const std::filesystem::path& path);

// The score in `path` if it was saved for exactly `spec` and still holds.
std::optional<LoadedMetric> load_metric_file(const std::filesystem::path& path, const MetricRequestSpec& spec,
                                             const DecodingMarks& marks);

// A score file read once for Saved Results' reports (saved_audit.h): its
// metadata whatever its format (null where the file can't be read), and its
// score as read_saved_score gives it, what the comparison's context.json says of
// its pair given (`pair`, worked out once for all its files).
struct SavedScoreFileRead {
    nlohmann::json metadata;
    std::optional<SavedScore> score;
};
SavedScoreFileRead read_saved_score_file(const std::filesystem::path& file, const PairFacts& pair);

// The comparison's score files of one metric, by name.
std::vector<std::filesystem::path> score_files(const std::filesystem::path& directory, const std::string& key);

}  // namespace vml::cache_parts
