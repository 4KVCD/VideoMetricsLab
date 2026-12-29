#include "saved_score_files.h"

#include <algorithm>
#include <exception>
#include <filesystem>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "saved_context.h"
#include "score_validity.h"
#include "vml/analysis_request.h"
#include "vml/metric_cache.h"
#include "vml/metrics.h"
#include "vml/npz.h"
#include "vml/platform/paths.h"
#include "vml/python_json.h"
#include "vml/result_json.h"
#include "vml/results.h"
#include "vml/sha256.h"

namespace vml {

namespace cache_parts {

std::string sha256_hex(const std::string& text) {
    Sha256 hash;
    hash.update(text.data(), text.size());
    return hash.hexdigest();
}

// Parses MetricProvenance from JSON, returning nullopt if malformed.
std::optional<MetricProvenance> provenance_from(const nlohmann::json& data) {
    if (!data.is_object()) {
        return std::nullopt;
    }
    try {
        return provenance_from_dict(data);
    } catch (const std::invalid_argument&) {
        return std::nullopt;
    }
}

namespace {

// Serializes score-file metadata JSON (format, kind, key, request identity, provenance,
// and decoding validity marks).
std::string metadata(const char* kind, const MetricRequestSpec& spec,
                     const MetricProvenance& provenance, const DecodingMarks& marks,
                     const std::optional<bool>& av1_grain_mark) {
    nlohmann::json data{{"format_version", metric_cache_format_version},
                        {"kind", kind},
                        {"key", spec.key},
                        {"request", spec.identity()},
                        {"provenance", provenance_to_dict(provenance)}};
    if (marks.inexact_codec) {
        data[exact_decoding] = exact_decoding_version;
    }
    if (marks.lossless_h264) {
        data[exact_lossless_h264] = exact_lossless_h264_version;
    }
    // Preserve an existing score's AV1 grain mark when re-saving; otherwise use pair marks.
    if (av1_grain_mark.value_or(marks.av1_grain || marks.av1_grain_unknown)) {
        data[av1_grain_dav1d] = av1_grain_dav1d_version;
    }
    return python_json_compact(data);
}

}  // namespace

// Maps a Y-plane request to its plain metric key (saved_as) so both share one .npz file.
MetricRequestSpec saved_spec(const MetricRequestSpec& spec) {
    MetricRequestSpec saved = spec;
    saved.key = std::string(saved_as(spec.key));
    return saved;
}

// Legacy path using `spec.key` directly (still checked when loading old Y-plane saves).
std::filesystem::path own_metric_path(const std::filesystem::path& directory, const MetricRequestSpec& spec) {
    return directory / platform::path_from_text(spec.key + "_" + metric_identity_hash(spec) + ".npz");
}

// Adjusts `spec` for storage: perceptual metrics record the actual implementation ID
// that produced the score (so CPU, Vship-fast, and stock Vship 5.1.2 scores stay separate).
MetricRequestSpec stored_spec(const MetricRequestSpec& spec, const MetricProvenance& provenance) {
    MetricRequestSpec stored = saved_spec(spec);
    if (spec.backend_id == "perceptual") {
        stored.implementation_compatibility_id = provenance.implementation_compatibility_id;
    }
    return stored;
}

namespace {

// PSNR and SSIM save full-precision double scores ("exact") so PSNR/SSIM YUV can reuse Y.
bool saves_exact(const std::string& key) { return key == "psnr" || key == "ssim"; }

}  // namespace

void store_metric(const std::filesystem::path& path, const FrameMetricResult& result,
                  const MetricRequestSpec& stored, const DecodingMarks& marks) {
    const std::string described =
        metadata("frame", stored, result.provenance, marks, result.av1_grain_dav1d);
    const bool with_exact =
        saves_exact(stored.key) && !result.exact.empty() && result.exact.size() == result.values.size();
    std::vector<std::pair<std::string, NpyArray>> arrays;
    arrays.reserve(with_exact ? 5 : 4);
    arrays.emplace_back("metadata", npy_text(described));
    arrays.emplace_back("frame", npy_int32(result.frame));
    arrays.emplace_back("time", npy_float64(result.time));
    arrays.emplace_back("values", npy_float32(result.values));
    if (with_exact) {
        arrays.emplace_back("exact", npy_float64(result.exact));
    }
    write_atomically(path, npz_bytes(arrays));
}

void store_metric(const std::filesystem::path& path, const SequenceMetricResult& result,
                  const MetricRequestSpec& stored, const DecodingMarks& marks) {
    const std::string described =
        metadata("sequence", stored, result.provenance, marks, result.av1_grain_dav1d);
    const bool with_timeline = result.has_timeline();
    std::vector<std::pair<std::string, NpyArray>> arrays;
    arrays.reserve(with_timeline ? 5 : 2);
    arrays.emplace_back("metadata", npy_text(described));
    arrays.emplace_back("score", npy_float64_scalar(result.score));
    if (with_timeline) {
        arrays.emplace_back("frame", npy_int32(result.frame));
        arrays.emplace_back("time", npy_float64(result.time));
        arrays.emplace_back("values", npy_float32(result.values));
    }
    write_atomically(path, npz_bytes(arrays));
}

std::optional<SavedScoreRecord> read_score(const std::filesystem::path& path, ScoreRead mode) {
    // Scalar display lookups still validate every member, but need not keep
    // the per-frame arrays of every matching display in memory.
    auto arrays = mode == ScoreRead::scalar ? read_npz(path, {"metadata", "score"}) : read_npz(path);
    if (!arrays || !arrays->contains("metadata")) {
        return std::nullopt;
    }
    const std::optional<std::string> text = npy_text_value(arrays->at("metadata"));
    if (!text) {
        return std::nullopt;
    }
    nlohmann::json metadata = nlohmann::json::parse(python_json_readable(*text), nullptr, false);
    if (!metadata.is_object()) {
        return std::nullopt;
    }
    return SavedScoreRecord{std::move(metadata), std::move(*arrays)};
}

namespace {

// Extracts equal-length (frame, time, values) arrays from an NPZ map, or nullopt if invalid.
std::optional<std::tuple<std::vector<int>, std::vector<double>, std::vector<float>>> timeline(
    const std::map<std::string, NpyArray>& arrays) {
    if (!arrays.contains("frame") || !arrays.contains("time") || !arrays.contains("values")) {
        return std::nullopt;
    }
    const auto frames = npy_numbers(arrays.at("frame"));
    auto times = npy_numbers(arrays.at("time"));
    const auto values = npy_numbers(arrays.at("values"));
    if (!frames || !times || !values || frames->size() != times->size() || frames->size() != values->size()) {
        return std::nullopt;
    }
    std::tuple<std::vector<int>, std::vector<double>, std::vector<float>> converted;
    auto& [indices, timestamps, scores] = converted;
    indices.reserve(frames->size());
    for (const double frame : *frames) {
        indices.push_back(static_cast<int>(frame));
    }
    timestamps = std::move(*times);
    scores.reserve(values->size());
    for (const double value : *values) {
        scores.push_back(static_cast<float>(value));
    }
    return converted;
}

// Decodes a SavedScoreRecord into a FrameMetricResult or SequenceMetricResult under `key`.
// Loads double-precision "exact" array only when `with_exact` is true.
std::optional<MetricResult> decoded_score(const SavedScoreRecord& record, const std::string& key, bool with_exact) {
    const auto& [metadata, arrays] = record;
    const std::optional<MetricProvenance> provenance = provenance_from(metadata.at("provenance"));
    const nlohmann::json& kind = metadata.at("kind");
    if (!provenance) {
        return std::nullopt;
    }
    const bool marked = metadata.value(av1_grain_dav1d, nlohmann::json()) == av1_grain_dav1d_version;
    if (kind == "frame") {
        auto frames = timeline(arrays);
        if (!frames) {
            return std::nullopt;
        }
        auto& [frame, time, values] = *frames;
        FrameMetricResult result{key, std::move(frame), std::move(time), std::move(values), *provenance, marked};
        if (with_exact && arrays.contains("exact")) {
            // Ignore missing or length-mismatched exact arrays (older saves only have float32 values).
            if (std::optional<std::vector<double>> exact = npy_numbers(arrays.at("exact"));
                exact && exact->size() == result.values.size()) {
                result.exact = std::move(*exact);
            }
        }
        return result;
    }
    if (kind == "sequence") {
        const std::optional<double> score = single_score(record);
        if (!score) {
            return std::nullopt;
        }
        SequenceMetricResult result{key, *score, *provenance, {}, {}, {}, marked};
        if (arrays.contains("values")) {
            auto frames = timeline(arrays);
            if (!frames) {
                return std::nullopt;
            }
            std::tie(result.frame, result.time, result.values) = std::move(*frames);
        }
        return result;
    }
    return std::nullopt;
}

}  // namespace

std::optional<double> single_score(const SavedScoreRecord& record) {
    const auto found = record.arrays.find("score");
    const std::optional<std::vector<double>> value =
        found != record.arrays.end() ? npy_numbers(found->second) : std::nullopt;
    return value && value->size() == 1 ? std::optional(value->front()) : std::nullopt;
}

std::optional<MetricResult> answer_of(const SavedScoreRecord& record, const MetricRequestSpec& spec,
                                      const DecodingMarks& marks) {
    const nlohmann::json& metadata = record.metadata;
    try {
        if (!current_format(metadata) || !decoded_as_now(metadata, marks) ||
            metadata.value("key", nlohmann::json()) != spec.key ||
            metadata.value("request", nlohmann::json()) != spec.identity()) {
            return std::nullopt;
        }
        std::optional<MetricResult> score = decoded_score(record, spec.key, true);
        if (auto* frames = score ? std::get_if<FrameMetricResult>(&*score) : nullptr) {
            if (auto subset = sampled_subset(*frames, spec.coverage ? spec.coverage->step : 1)) {
                *frames = std::move(*subset);
            }
        }
        return score;
    } catch (const nlohmann::json::exception&) {
        return std::nullopt;
    }
}

std::optional<MetricResult> load_metric_file(const std::filesystem::path& path, const MetricRequestSpec& spec,
                                             const DecodingMarks& marks) {
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error)) {
        return std::nullopt;
    }
    const std::optional<SavedScoreRecord> record = read_score(path);
    return record ? answer_of(*record, spec, marks) : std::nullopt;
}

// Lists all `<key>_*.npz` score files in `directory`, sorted by path.
std::vector<std::filesystem::path> score_files(const std::filesystem::path& directory, const std::string& key) {
    std::vector<std::filesystem::path> paths;
    std::error_code error;
    std::filesystem::directory_iterator entry(directory, error);
    for (; !error && entry != std::filesystem::directory_iterator(); entry.increment(error)) {
        const std::string name = platform::path_text(entry->path().filename());
        if (name.starts_with(key + "_") && name.ends_with(".npz")) {
            paths.push_back(entry->path());
        }
    }
    std::sort(paths.begin(), paths.end());
    return paths;
}

std::vector<FoundScore> matching_scores(const std::filesystem::path& directory, const std::string& key,
                                        const std::function<ScoreMatch(const SavedScoreRecord&)>& match,
                                        const std::filesystem::path& but, ScoreRead mode) {
    std::vector<std::pair<int, FoundScore>> ranked;
    for (const std::filesystem::path& path : score_files(directory, key)) {
        if (path == but) {
            continue;
        }
        try {
            std::optional<SavedScoreRecord> record = read_score(path, mode);
            if (!record || !current_format(record->metadata) ||
                record->metadata.value("key", nlohmann::json()) != key) {
                continue;
            }
            if (ScoreMatch taken = match(*record)) {
                ranked.emplace_back(taken->first, FoundScore{path, std::move(taken->second), std::move(*record)});
            }
        } catch (const nlohmann::json::exception&) {
            continue;
        }
    }
    std::stable_sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<FoundScore> found;
    found.reserve(ranked.size());
    for (auto& [rank, score] : ranked) {
        found.push_back(std::move(score));
    }
    return found;
}

namespace {

// Decodes `record` for Saved Results browsing and marks whether it is outdated for `pair`.
std::optional<SavedScore> saved_score_of(const SavedScoreRecord& record, const PairFacts& pair) {
    try {
        const nlohmann::json key = record.metadata.value("key", nlohmann::json());
        if (!current_format(record.metadata) || !key.is_string()) {
            return std::nullopt;
        }
        // Skip loading "exact" (8 B/frame) since browsing/reporting only needs float32 values.
        std::optional<MetricResult> score = decoded_score(record, key.get<std::string>(), false);
        if (!score) {
            return std::nullopt;
        }
        // Apply the same validity checks as load_metric() so Saved Results doesn't display
        // stale scores that the Videos tab would recalculate (issue #133).
        const bool outdated =
            !decoded_as_now(record.metadata, pair.marks) || stale_score(provenance_of(*score), pair);
        return SavedScore{std::move(*score), outdated};
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

using FolderFacts = std::optional<std::pair<std::filesystem::path, PairFacts>>;

std::optional<SavedScore> read_for_browsing(const std::filesystem::path& file, FolderFacts& facts) {
    try {
        const std::optional<SavedScoreRecord> record = read_score(file);
        if (!record || !current_format(record->metadata)) {
            return std::nullopt;  // skip reading context.json for invalid/old-format score files
        }
        const auto folder = file.parent_path();
        if (!facts || facts->first != folder) {
            facts.emplace(folder, pair_facts(read_json(folder / "context.json").value_or(nlohmann::json())));
        }
        return saved_score_of(*record, facts->second);
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

}  // namespace

const MetricProvenance& provenance_of(const MetricResult& metric) {
    return std::visit([](const auto& result) -> const MetricProvenance& { return result.provenance; }, metric);
}

bool current_format(const nlohmann::json& metadata) {
    const nlohmann::json version = metadata.value("format_version", nlohmann::json());
    return version.is_number() && version.get<double>() == metric_cache_format_version;
}

}  // namespace cache_parts

using namespace cache_parts;

std::optional<SavedScore> read_saved_score(const std::filesystem::path& file) {
    FolderFacts facts;
    return read_for_browsing(file, facts);
}

SavedScoreReader saved_score_reader() {
    return [facts = FolderFacts{}](const std::filesystem::path& file) mutable {
        return read_for_browsing(file, facts);
    };
}

SavedScoreFileRead cache_parts::read_saved_score_file(const std::filesystem::path& file, const PairFacts& pair) {
    SavedScoreFileRead read;
    try {
        if (std::optional<SavedScoreRecord> record = read_score(file)) {
            read.score = saved_score_of(*record, pair);
            read.metadata = std::move(record->metadata);
        }
    } catch (const std::exception&) {  // leave read empty on error
    }
    return read;
}

std::string metric_identity_hash(const MetricRequestSpec& spec) {
    return sha256_hex(python_json_compact(spec.identity()));
}

std::filesystem::path metric_path(const std::filesystem::path& directory, const MetricRequestSpec& spec) {
    return own_metric_path(directory, saved_spec(spec));
}

}  // namespace vml
