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

// A provenance read back (provenance_from_dict); nothing for one of another
// shape.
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

// The metadata saved with a score: the cache format, the kind of score, the
// request it answers and the score's provenance (with the version that made
// it, which the results name; no lookup reads it), and the pair's decoding
// marks: the AV1 grain mark as the score itself says where it was kept from
// an earlier result (av1_grain_dav1d), as the pair says for one made now.
std::string metadata(const std::string& key, const char* kind, const MetricRequestSpec& spec,
                     const MetricProvenance& provenance, const DecodingMarks& marks,
                     const std::optional<bool>& av1_grain_mark) {
    nlohmann::json data{{"format_version", metric_cache_format_version},
                        {"kind", kind},
                        {"key", key},
                        {"request", spec.identity()},
                        {"provenance", provenance_to_dict(provenance)}};
    if (marks.inexact_codec) {
        data[exact_decoding] = exact_decoding_version;
    }
    if (marks.lossless_h264) {
        data[exact_lossless_h264] = exact_lossless_h264_version;
    }
    // A score this run made: as its pair; one it kept: as it was saved.
    if (av1_grain_mark.value_or(marks.av1_grain || marks.av1_grain_unknown)) {
        data[av1_grain_dav1d] = av1_grain_dav1d_version;
    }
    return python_json_compact(data);
}

}  // namespace

// The request whose file holds `spec`'s scores: a YUV metric's Y plane is
// saved as the plain metric it equals (saved_as), one file for both.
MetricRequestSpec saved_spec(const MetricRequestSpec& spec) {
    MetricRequestSpec saved = spec;
    saved.key = std::string(saved_as(spec.key));
    return saved;
}

// The file named after `spec` itself, where a YUV metric's Y plane was
// saved before it was filed as its plain metric (metric_path): still read.
std::filesystem::path own_metric_path(const std::filesystem::path& directory, const MetricRequestSpec& spec) {
    return directory / platform::path_from_text(spec.key + "_" + metric_identity_hash(spec) + ".npz");
}

// The request a perceptual score is saved under: the implementation that
// made it, so that a CPU score never passes for a Vship GPU one, nor one
// Vship build's for the other's. A score the run's other build made (Vship
// 5.1.2 standing in for Vship-fast) is so kept for that build's requests.
MetricRequestSpec stored_spec(const MetricRequestSpec& spec, const MetricProvenance& provenance) {
    MetricRequestSpec stored = saved_spec(spec);
    if (spec.backend_id == "perceptual") {
        stored.implementation_compatibility_id = provenance.implementation_compatibility_id;
    }
    return stored;
}

namespace {

// Whether a score of `key` is saved with its scores as calculated (the
// "exact" array): PSNR's and SSIM's, the Y that PSNR YUV and SSIM YUV take
// from the save to calculate only their U and V (JobRun's make_611).
bool saves_exact(const std::string& key) { return key == "psnr" || key == "ssim"; }

}  // namespace

void store_metric(const std::filesystem::path& directory, const FrameMetricResult& result,
                  const MetricRequestSpec& spec, const DecodingMarks& marks) {
    const MetricRequestSpec stored = stored_spec(spec, result.provenance);
    const std::string described =
        metadata(stored.key, "frame", stored, result.provenance, marks, result.av1_grain_dav1d);
    std::vector<std::pair<std::string, NpyArray>> arrays{{"metadata", npy_text(described)},
                                                         {"frame", npy_int32(result.frame)},
                                                         {"time", npy_float64(result.time)},
                                                         {"values", npy_float32(result.values)}};
    if (saves_exact(stored.key) && !result.exact.empty() && result.exact.size() == result.values.size()) {
        arrays.emplace_back("exact", npy_float64(result.exact));
    }
    write_atomically(metric_path(directory, stored), npz_bytes(arrays));
}

void store_metric(const std::filesystem::path& directory, const SequenceMetricResult& result,
                  const MetricRequestSpec& spec, const DecodingMarks& marks) {
    const MetricRequestSpec stored = stored_spec(spec, result.provenance);
    std::vector<std::pair<std::string, NpyArray>> arrays{
        {"metadata",
         npy_text(metadata(stored.key, "sequence", stored, result.provenance, marks, result.av1_grain_dav1d))},
        {"score", npy_float64_scalar(result.score)}};
    if (result.has_timeline()) {
        arrays.emplace_back("frame", npy_int32(result.frame));
        arrays.emplace_back("time", npy_float64(result.time));
        arrays.emplace_back("values", npy_float32(result.values));
    }
    write_atomically(metric_path(directory, stored), npz_bytes(arrays));
}

std::optional<SavedScoreRecord> read_score(const std::filesystem::path& path) {
    std::optional<std::map<std::string, NpyArray>> arrays = read_npz(path);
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

// A saved timeline's arrays, or nothing if one is missing or their lengths
// differ.
std::optional<std::tuple<std::vector<int>, std::vector<double>, std::vector<float>>> timeline(
    const std::map<std::string, NpyArray>& arrays) {
    if (!arrays.contains("frame") || !arrays.contains("time") || !arrays.contains("values")) {
        return std::nullopt;
    }
    const auto frames = npy_numbers(arrays.at("frame"));
    const auto times = npy_numbers(arrays.at("time"));
    const auto values = npy_numbers(arrays.at("values"));
    if (!frames || !times || !values || frames->size() != times->size() || frames->size() != values->size()) {
        return std::nullopt;
    }
    std::tuple<std::vector<int>, std::vector<double>, std::vector<float>> converted;
    for (const double frame : *frames) {
        std::get<0>(converted).push_back(static_cast<int>(frame));
    }
    std::get<1>(converted) = *times;
    for (const double value : *values) {
        std::get<2>(converted).push_back(static_cast<float>(value));
    }
    return converted;
}

// The score `record` holds, whatever request it answers, under the key
// `key`. `with_exact`: a frame score with its scores as calculated too, where it
// was saved with them. Nothing where its arrays are not those of its kind;
// throws nlohmann::json::exception where its metadata has no kind or provenance.
std::optional<LoadedMetric> decoded_score(const SavedScoreRecord& record, const std::string& key, bool with_exact) {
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
            // A score saved before it had them, or cut short: none, the rounded scores stand alone.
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

std::optional<LoadedMetric> answer_of(const SavedScoreRecord& record, const MetricRequestSpec& spec,
                                      const DecodingMarks& marks) {
    const nlohmann::json& metadata = record.metadata;
    try {
        if (!current_format(metadata) || !decoded_as_now(metadata, marks) ||
            metadata.value("key", nlohmann::json()) != spec.key ||
            metadata.value("request", nlohmann::json()) != spec.identity()) {
            return std::nullopt;
        }
        std::optional<LoadedMetric> score = decoded_score(record, spec.key, true);
        if (auto* frames = score ? std::get_if<FrameMetricResult>(&*score) : nullptr) {
            *frames = sampled_every(std::move(*frames), spec.coverage ? spec.coverage->step : 1);
        }
        return score;
    } catch (const nlohmann::json::exception&) {
        return std::nullopt;
    }
}

std::optional<LoadedMetric> load_metric_file(const std::filesystem::path& path, const MetricRequestSpec& spec,
                                             const DecodingMarks& marks) {
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error)) {
        return std::nullopt;
    }
    const std::optional<SavedScoreRecord> record = read_score(path);
    return record ? answer_of(*record, spec, marks) : std::nullopt;
}

// The comparison's score files of one metric, by name: <key>_<hash>.npz.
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
                                        const std::filesystem::path& but) {
    std::vector<std::pair<int, FoundScore>> ranked;
    for (const std::filesystem::path& path : score_files(directory, key)) {
        if (path == but) {
            continue;
        }
        try {
            std::optional<SavedScoreRecord> record = read_score(path);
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

// A score file's score as read_saved_score gives it, of a comparison whose
// context.json says `pair`.
std::optional<SavedScore> saved_score_of(const SavedScoreRecord& record, const PairFacts& pair) {
    try {
        const nlohmann::json key = record.metadata.value("key", nlohmann::json());
        if (!current_format(record.metadata) || !key.is_string()) {
            return std::nullopt;
        }
        // Without its scores as calculated: 8 bytes a frame that browsing uses nowhere.
        std::optional<LoadedMetric> score = decoded_score(record, key.get<std::string>(), false);
        if (!score) {
            return std::nullopt;
        }
        // The checks load_metric makes of any score, whatever is asked.
        // Issue #133: without them, the tab showed, opened and exported
        // scores the Videos tab calculates again.
        const bool outdated =
            !decoded_as_now(record.metadata, pair.marks) || stale_score(provenance_of(*score), pair);
        return SavedScore{std::move(*score), outdated};
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

}  // namespace

const MetricProvenance& provenance_of(const LoadedMetric& metric) {
    return std::visit([](const auto& result) -> const MetricProvenance& { return result.provenance; }, metric);
}

bool current_format(const nlohmann::json& metadata) {
    const nlohmann::json version = metadata.value("format_version", nlohmann::json());
    return version.is_number() && version.get<double>() == metric_cache_format_version;
}

}  // namespace cache_parts

using namespace cache_parts;

std::optional<SavedScore> read_saved_score(const std::filesystem::path& file) {
    try {
        const std::optional<SavedScoreRecord> record = read_score(file);
        if (!record || !current_format(record->metadata)) {
            return std::nullopt;  // its context.json not read for it
        }
        const nlohmann::json context = read_json(file.parent_path() / "context.json").value_or(nlohmann::json());
        return saved_score_of(*record, pair_facts(context));
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

SavedScoreFileRead cache_parts::read_saved_score_file(const std::filesystem::path& file, const PairFacts& pair) {
    SavedScoreFileRead read;
    try {
        if (std::optional<SavedScoreRecord> record = read_score(file)) {
            read.score = saved_score_of(*record, pair);
            read.metadata = std::move(record->metadata);
        }
    } catch (const std::exception&) {  // none of it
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
