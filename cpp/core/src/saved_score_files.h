// A saved score's own file, <key>_<hash>.npz: named by the request it answers, written
// and read back. Private to vml_core.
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

// A score's file as read: its metadata, a JSON object, and its arrays.
struct SavedScoreRecord {
    nlohmann::json metadata;
    std::map<std::string, NpyArray> arrays;
};

// The score file `path` read, or nothing if it cannot be.
std::optional<SavedScoreRecord> read_score(const std::filesystem::path& path);

// The one score of a whole video that `record` holds (its "score" array),
// whatever its timeline is; nothing where it holds none.
std::optional<double> single_score(const SavedScoreRecord& record);

// The score of `record` if it was saved for exactly `spec`, from the pictures the
// pair is decoded to now (`marks`); nothing otherwise.
std::optional<LoadedMetric> answer_of(const SavedScoreRecord& record, const MetricRequestSpec& spec,
                                      const DecodingMarks& marks);
// The same of the file `path`, nothing too where it cannot be read.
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

// A score file that answers a request made another way: its file, the request
// its score was saved for, and what it holds.
struct FoundScore {
    std::filesystem::path file;
    MetricRequestSpec request;
    SavedScoreRecord record;
};
// What a scan takes a score as: its rank, the lower the better, and the request
// it was saved for; nothing for one it passes over.
using ScoreMatch = std::optional<std::pair<int, MetricRequestSpec>>;

// The comparison's scores of the metric `key`, of the format written now, that
// `match` takes, the best first and else by name. A file that cannot be read, or
// whose fields throw as `match` reads them, is passed over; so is `but`.
std::vector<FoundScore> matching_scores(const std::filesystem::path& directory, const std::string& key,
                                        const std::function<ScoreMatch(const SavedScoreRecord&)>& match,
                                        const std::filesystem::path& but = {});

}  // namespace vml::cache_parts
