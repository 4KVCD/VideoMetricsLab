#include "vml/metric_cache.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

#include "folder_edit.h"
#include "metric_cache_parts.h"
#include "saved_context.h"
#include "saved_identity.h"
#include "saved_score_files.h"
#include "score_validity.h"
#include "vml/analysis_request.h"
#include "vml/app_log.h"
#include "vml/device.h"
#include "vml/geometry.h"
#include "vml/metrics.h"
#include "vml/model_select.h"
#include "vml/npz.h"
#include "vml/options.h"
#include "vml/platform/paths.h"
#include "vml/python_json.h"
#include "vml/python_text.h"
#include "vml/results.h"
#include "vml/settings.h"
#include "vml/temp_files.h"

namespace vml {

namespace cache_parts {

namespace {

// Parameters are checked separately. Legacy v1 also used a different key.
// Reject unknown fields and distinguish an absent field from an explicit null.
bool same_request(const nlohmann::json& stored, const nlohmann::json& wanted, bool legacy_v1 = false) {
    std::size_t expected = wanted.size();
    for (const auto& [name, value] : wanted.items()) {
        const auto found = stored.find(name);
        if (name == "parameters" || (legacy_v1 && name == "key")) {
            if (found == stored.end()) --expected;
        } else if (found == stored.end() || *found != value) {
            return false;
        }
    }
    return stored.size() == expected;
}

MetricRequestSpec stored_request(const MetricRequestSpec& spec, const std::string& key,
                                 const nlohmann::json& parameters) {
    return {key, spec.backend_id, parameters, spec.coverage, spec.implementation_compatibility_id};
}

// Returns cached perceptual scores matching an auto-device request, ranked with Vship before CPU.
std::vector<FoundScore> auto_direct_candidates(const std::filesystem::path& directory,
                                               const MetricRequestSpec& spec) {
    return matching_scores(directory, spec.key, [&spec](const SavedScoreRecord& record) -> ScoreMatch {
        const auto& request = field_of(record.metadata, "request");
        const auto& id = field_of(request, "implementation_compatibility_id");
        const auto& provenance = field_of(record.metadata, "provenance");
        if (!id.is_string() || field_of(provenance, "implementation_compatibility_id") != id) {
            return std::nullopt;
        }
        const auto& value = id.get_ref<const std::string&>();
        if (!auto_direct_compatible(spec, value)) {
            return std::nullopt;
        }
        MetricRequestSpec concrete{spec.key, spec.backend_id, spec.parameters, spec.coverage, value};
        if (request != concrete.identity()) {
            return std::nullopt;
        }
        return std::pair{is_vship_id(value) ? 0 : 1, std::move(concrete)};
    });
}

// Returns `object[name]` if it is a JSON object, otherwise an empty JSON object.
const nlohmann::json& member_object(const nlohmann::json& object, const char* name) {
    static const auto empty = nlohmann::json::object();
    const auto& value = field_of(object, name);
    return value.is_object() ? value : empty;
}

// Resolves the concrete VMAF model version used by a cached score (explicit choice, provenance, or legacy v1 cache).
std::optional<std::string> vmaf_model_ran(const nlohmann::json& request, const nlohmann::json& provenance) {
    const auto& parameters = member_object(request, "parameters");
    const nlohmann::json choice = parameters.value("model_choice", nlohmann::json());
    if (choice.is_string() && choice != "" && choice != std::string(auto_model_choice) &&
        choice != std::string(custom_model_choice)) {
        return choice.get<std::string>();
    }
    if (choice != std::string(auto_model_choice)) {
        return std::nullopt;
    }
    const nlohmann::json ran = member_object(provenance, "parameters").value("model", nlohmann::json());
    if (ran.is_string() && ran.get<std::string>().starts_with("version=")) {
        return ran.get<std::string>();
    }
    const nlohmann::json model = parameters.value("model", nlohmann::json());
    if (provenance.is_object() && provenance.value("implementation", nlohmann::json()) == "legacy-v1-cache" &&
        model.is_string() && model.get<std::string>().starts_with("version=")) {
        return model.get<std::string>();
    }
    return std::nullopt;
}

// Lazy callback returning the comparison's evaluated resolution (used to resolve Auto VMAF models).
using ComparedSize = std::function<std::optional<Size>()>;

// Lazily resolves the Auto VMAF model for a comparison's resolution via `pick`.
class AutoModel {
public:
    AutoModel(const ComparedSize& compared, std::string (*pick)(int, int)) : compared_(compared), pick_(pick) {}
    const std::optional<std::string>& operator()() {
        if (!model_) {
            const std::optional<Size> size = compared_();
            model_.emplace(size ? std::optional(pick_(size->first, size->second)) : std::nullopt);
        }
        return *model_;
    }

private:
    const ComparedSize& compared_;
    std::string (*pick_)(int, int);
    std::optional<std::optional<std::string>> model_;
};

// Finds cached VMAF scores under equivalent Auto/explicit model requests that used the same concrete model.
std::vector<FoundScore> vmaf_equivalents(const std::filesystem::path& directory, const MetricRequestSpec& spec,
                                         const ComparedSize& compared) {
    const nlohmann::json wanted = spec.identity();
    const nlohmann::json& parameters = wanted["parameters"];
    const nlohmann::json choice = parameters.value("model_choice", nlohmann::json());
    AutoModel auto_model(compared, model_for_resolution);
    const auto match = [&](const SavedScoreRecord& record) -> ScoreMatch {
        const auto& request = member_object(record.metadata, "request");
        const auto& stored = member_object(request, "parameters");
        if (!same_request(request, wanted) ||
            field_of(stored, "custom_model_sha256") != field_of(parameters, "custom_model_sha256") ||
            stored.value("custom_model", nlohmann::json("")) != parameters.value("custom_model", nlohmann::json(""))) {
            return std::nullopt;
        }
        const auto& stored_choice = field_of(stored, "model_choice");
        if (stored_choice == choice) {
            return std::pair{1, stored_request(spec, spec.key, stored)};
        }
        const std::optional<std::string> ran = vmaf_model_ran(request, member_object(record.metadata, "provenance"));
        if (!ran) {
            return std::nullopt;
        }
        const bool same_model =
            choice == std::string(auto_model_choice)
                ? auto_model() == ran
                : choice.is_string() && choice.get<std::string>().starts_with("version=") &&
                      stored_choice == std::string(auto_model_choice) &&
                      *ran == choice.get<std::string>();
        if (!same_model) return std::nullopt;
        return std::pair{2, stored_request(spec, spec.key, stored)};
    };
    return matching_scores(directory, "vmaf", match, metric_path(directory, spec));
}

// The request as versions before v3.5 saved it: a custom model by its path, size and time, without its hash.
std::optional<MetricRequestSpec> without_model_hash(const MetricRequestSpec& spec) {
    if (!spec.parameters.contains("custom_model_sha256")) return std::nullopt;
    MetricRequestSpec older = spec;
    older.parameters.erase("custom_model_sha256");
    return older;
}

bool is_v1_choice(const nlohmann::json& choice) {
    return choice.is_string() && !choice.get<std::string>().empty() && is_builtin_model_choice(choice.get<std::string>());
}

// Finds legacy VMAF v1 scores stored under key "vmaf" before VMAF v1 had its own key.
std::vector<FoundScore> old_v1_scores(const std::filesystem::path& directory, const MetricRequestSpec& spec,
                                      const ComparedSize& compared) {
    const nlohmann::json wanted = spec.identity();
    const nlohmann::json choice = wanted["parameters"].value("model_choice", nlohmann::json());
    AutoModel auto_model(compared, v1_model_for_resolution);
    return matching_scores(directory, "vmaf", [&](const SavedScoreRecord& record) -> ScoreMatch {
        const auto& request = member_object(record.metadata, "request");
        const auto& stored = member_object(request, "parameters");
        const auto& stored_choice = field_of(stored, "model_choice");
        if (!is_v1_choice(stored_choice) || !same_request(request, wanted, true)) {
            return std::nullopt;
        }
        const bool same_model = choice == std::string(auto_model_choice)
                                    ? auto_model() && stored_choice == *auto_model()
                                    : stored_choice == choice;
        if (!same_model) {
            return std::nullopt;
        }
        return std::pair{0, stored_request(spec, "vmaf", stored)};
    });
}

}  // namespace

std::string hash_of(const std::string& source_identity, const std::string& distorted_identity,
                    const nlohmann::json& recipe_identity) {
    return sha256_hex(python_json_compact(
        {{"source", source_identity}, {"distorted", distorted_identity}, {"recipe", recipe_identity}}));
}

nlohmann::json older_identity(const ComparisonRecipe& recipe) {
    nlohmann::json identity = recipe.identity();
    if (recipe.resample_test) {
        identity["scale_algorithm"] = recipe.resample_test->scaler;
        identity["resample_test"].erase("scaler");
    } else {
        identity["scale_algorithm"] = recipe.scale_algorithm;
    }
    return identity;
}

std::vector<std::pair<nlohmann::json, double>> other_parameters(const SavedFolder& folder,
                                                                const MetricRequestSpec& spec,
                                                                const ComparisonRecipe& recipe) {
    if (made_with_another_scaler(folder.context, recipe)) return {};
    const nlohmann::json wanted = spec.identity();
    const auto& pair = folder.pair;
    const bool ranged = recipe.range_end > 0;
    const auto match = [&](const SavedScoreRecord& record) -> ScoreMatch {
        const nlohmann::json& metadata = record.metadata;
        const auto& request = field_of(metadata, "request");
        const auto& parameters = field_of(request, "parameters");
        if (!decoded_as_now(metadata, pair.marks) || field_of(metadata, "kind") != "sequence" ||
            !parameters.is_object() || parameters == spec.parameters || !same_request(request, wanted)) {
            return std::nullopt;
        }
        const auto& made = field_of(metadata, "provenance");
        if (made.is_object()) {
            const std::optional<MetricProvenance> provenance = provenance_from(made);
            if (!provenance || stale_score(*provenance, pair) ||
                (ranged && !provenance->parameters.contains("range_frames"))) {
                return std::nullopt;
            }
        } else if (ranged) {
            return std::nullopt;
        }
        return std::pair{0, stored_request(spec, spec.key, parameters)};
    };
    std::vector<std::pair<nlohmann::json, double>> found;
    for (FoundScore& score : matching_scores(folder.directory, spec.key, match, {}, ScoreRead::scalar)) {
        // Read only the scalar score (per-second timelines may be truncated).
        if (const std::optional<double> value = single_score(score.record); value && std::isfinite(*value)) {
            found.emplace_back(std::move(score.request.parameters), *value);
        }
    }
    return found;
}

std::optional<MetricResult> load_metric(const SavedFolder& folder, const MetricRequestSpec& spec, Device backend) {
    // A model we couldn't read cannot establish a cache match.
    if (field_of(spec.parameters, "custom_model_sha256") == "") return std::nullopt;
    const std::filesystem::path& directory = folder.directory;
    const DecodingMarks& marks = folder.pair.marks;
    const auto stale = [&folder](const MetricResult& metric) {
        return stale_score(provenance_of(metric), folder.pair);
    };
    const ComparedSize compared = [&folder] { return compared_size(folder.context); };
    if (saved_as(spec.key) != spec.key) {
        // YUV metric luma plane: load from the shared plain-metric file, falling back to legacy own_metric_path().
        std::optional<MetricResult> result = load_metric(folder, saved_spec(spec), backend);
        if (!result) {
            result = load_metric_file(own_metric_path(directory, spec), spec, marks);
            return result && !stale(*result) ? result : std::nullopt;
        }
        std::visit([&spec](auto& metric) { metric.key = spec.key; }, *result);
        return result;
    }
    if (is_auto_direct_metric(spec)) {
        for (const FoundScore& found : auto_direct_candidates(directory, spec)) {
            if (backend == Device::cpu && is_vship_id(found.request.implementation_compatibility_id)) {
                continue;
            }
            std::optional<MetricResult> result = answer_of(found.record, found.request, marks);
            if (result && !stale(*result)) {
                return result;
            }
        }
        return std::nullopt;
    }
    std::optional<MetricResult> result = load_metric_file(metric_path(directory, spec), spec, marks);
    if (result && stale(*result)) {
        return std::nullopt;
    }
    // Fallback scores found under equivalent requests are not re-checked against `stale`.
    if (!result && spec.key == "vmaf" && spec.backend_id == "ffmpeg") {
        for (const FoundScore& found : vmaf_equivalents(directory, spec, compared)) {
            result = answer_of(found.record, found.request, marks);
            if (result) {
                break;
            }
        }
    }
    if (!result && spec.key == "vmaf_v1" && spec.backend_id == "ffmpeg") {
        for (const FoundScore& found : old_v1_scores(directory, spec, compared)) {
            std::optional<MetricResult> old = answer_of(found.record, found.request, marks);
            if (old && std::holds_alternative<FrameMetricResult>(*old)) {
                FrameMetricResult v1 = std::get<FrameMetricResult>(std::move(*old));
                v1.key = "vmaf_v1";
                return v1;
            }
        }
    }
    if (!result) {
        if (const auto older = without_model_hash(spec)) return load_metric(folder, *older, backend);
    }
    return result;
}

namespace {

// Moves a potentially mixed-scaler comparison folder into `v2/.replaced` (hidden from listings, cleared by Delete All).
std::error_code set_aside(const std::filesystem::path& base, const std::filesystem::path& folder) {
    const std::filesystem::path aside = base / format_folder / replaced_folder;
    std::error_code error;
    const std::filesystem::file_type type = std::filesystem::symlink_status(aside, error).type();
    if (type != std::filesystem::file_type::directory && type != std::filesystem::file_type::not_found) {
        return std::make_error_code(std::errc::not_a_directory);  // e.g. unexpected symlink or file.
    }
    std::filesystem::create_directories(aside, error);
    if (error) {
        return error;
    }
    std::random_device random;
    const std::filesystem::path moved =
        aside / platform::path_from_text(platform::path_text(folder.filename()) + "." + std::to_string(random()));
    error = rename_when_closed(folder, moved);
    if (!error) {
        app_log::write(app_log::Level::info, "vml.metric_cache",
                       "Saved scores that may be of two scaling algorithms were set aside, not deleted: " +
                           platform::path_text(moved));
    }
    return error;
}

// Restores a folder misnamed under another scaling algorithm (from v2.4-v3.1.1) back to its own scaler's hash,
// setting aside any colliding folder into `.replaced`. `further` bounds recursion depth.
std::error_code give_back_another_scalers_scores(const std::filesystem::path& base,
                                                 const std::filesystem::path& source,
                                                 const std::filesystem::path& distorted,
                                                 const ComparisonRecipe& recipe,
                                                 std::size_t further = scalers.size()) {
    const std::filesystem::path root = base / format_folder;
    const std::filesystem::path directory = root / recipe_hash(source, distorted, recipe);
    const std::filesystem::path context_file = directory / "context.json";
    bool unread = false;
    std::optional<nlohmann::json> context = read_json(context_file, unread);
    if (unread && wait_until_closed(context_file)) {
        unread = false;
        context = read_json(context_file, unread);  // Retry after transient lock (e.g. antivirus/backup).
    }
    if (unread) {
        return std::make_error_code(std::errc::device_or_resource_busy);
    }
    if (!context || further == 0 || !made_with_another_scaler(*context, recipe)) {
        return {};
    }
    const nlohmann::json& saved_recipe = field_of(*context, "recipe");
    const std::filesystem::path own =
        root / hash_of(file_identity(source), file_identity(distorted), saved_recipe);
    ComparisonRecipe own_recipe = recipe;
    own_recipe.scale_algorithm = field_of(saved_recipe, "scale_algorithm").get<std::string>();
    if (const std::error_code error =
            give_back_another_scalers_scores(base, source, distorted, own_recipe, further - 1)) {
        return error;
    }
    FolderEdit edit(std::vector{directory, own});
    std::error_code error;
    if (std::filesystem::exists(own, error)) {
        error = set_aside(base, own);
    }
    if (!error) {
        error = rename_when_closed(directory, own);
    }
    edit.changed(directory);
    edit.changed(own);
    if (!error) {
        app_log::write(app_log::Level::info, "vml.metric_cache",
                       "The scores of " + platform::path_text(distorted.filename()) + " made with " +
                           own_recipe.scale_algorithm + ", which an earlier version kept as " +
                           recipe.scale_algorithm + "'s, have a folder of their own again");
    }
    return error;
}

// Formats an error from own_directory() as a user-facing runtime_error.
std::runtime_error not_given_back(const std::error_code& error, const std::filesystem::path& directory) {
    if (error == std::errc::device_or_resource_busy) {
        return std::runtime_error("the saved scores there cannot be read now: " +
                                  platform::path_text(directory / "context.json"));
    }
    return std::runtime_error("the saved scores there are another scaling algorithm's and could not be moved: " +
                              python_os_error(error, directory));
}

// Resolves the target cache directory for storing/clearing `recipe`, first restoring any folders misnamed under
// another scaling algorithm. Sets `error` if a conflicting folder is locked or cannot be moved.
std::filesystem::path own_directory(const std::filesystem::path& base, const std::filesystem::path& source,
                                    const std::filesystem::path& distorted, const ComparisonRecipe& recipe,
                                    std::error_code& error) {
    error = give_back_another_scalers_scores(base, source, distorted, recipe);
    if (!recipe.resample_test) {
        for (const std::string_view scaler : scalers) {
            ComparisonRecipe other = recipe;
            other.scale_algorithm = scaler;
            if (scaler == recipe.scale_algorithm) {
                continue;
            }
            const std::error_code kept = give_back_another_scalers_scores(base, source, distorted, other);
            if (!error && kept == std::errc::device_or_resource_busy && recipe.scale_algorithm != default_scaler) {
                error = kept;
                return base / format_folder / recipe_hash(source, distorted, other);
            }
        }
    }
    if (const std::optional<SavedFolder> kept = folder_under_another_scaler(base, source, distorted, recipe)) {
        return kept->directory;
    }
    return recipe_directory(base, source, distorted, recipe);
}

}  // namespace

}  // namespace cache_parts

using namespace cache_parts;

std::filesystem::path default_cache_dir() {
    return app_data_folder() / "results_cache";
}

std::filesystem::path cache_folder_of(const Settings& settings) {
    if (auto folder = settings.cache_dir_path()) return std::move(*folder);
    return default_cache_dir();
}

std::string recipe_hash(const std::filesystem::path& source, const std::filesystem::path& distorted,
                        const ComparisonRecipe& recipe) {
    return hash_of(file_identity(source), file_identity(distorted), recipe.identity());
}

bool has_score_files(const std::filesystem::path& base, const std::filesystem::path& source,
                     const std::filesystem::path& test, const AnalysisRequest& request) {
    const auto directory = base / format_folder / recipe_hash(source, test, request.recipe);
    return !request.metrics.empty() && std::ranges::all_of(request.metrics, [&](const MetricRequestSpec& metric) {
        std::error_code error;
        return std::filesystem::is_regular_file(metric_path(directory, metric), error);
    });
}

bool run_takes(const std::filesystem::path& folder, const MetricRequestSpec& spec, const std::filesystem::path& file,
               const MetricProvenance& made, std::optional<Device> choice,
               const std::function<bool(const std::string&)>& gpu_can_score, const std::vector<ColourTags>& infos,
               bool resolution_test) {
    // Auto-device perceptual requests match against the score's concrete implementation file (stored_spec).
    const MetricRequestSpec read = is_auto_direct_metric(spec) ? stored_spec(spec, made) : spec;
    return file.filename() == metric_path(folder, read).filename() &&
           made_as_chosen(spec.key, choice, made, gpu_can_score) && answers(spec, made, infos, resolution_test);
}

std::filesystem::path store_result(const std::filesystem::path& base, const std::filesystem::path& source,
                                   const std::filesystem::path& distorted, const ComparisonRecipe& recipe,
                                   const ComparisonResult& result, const std::string& label,
                                   const std::vector<MetricRequestSpec>& specs, WrittenScores* written) {
    std::error_code error;
    const std::filesystem::path directory = own_directory(base, source, distorted, recipe, error);
    if (error) {
        throw not_given_back(error, directory);  // Abort save to avoid mixing two scalers' scores.
    }
    // FolderEdit ensures the index refreshes this directory on exit or next scan if interrupted.
    FolderEdit edit(directory);
    const std::string context = python_json_compact(context_json(result, label, recipe));
    forget_scores_of_another_picture(directory, nlohmann::json::parse(context));
    edit.write_context(directory, context);
    // Reject scores whose provenance does not satisfy `spec` (perceptual metrics store under their own implementation ID).
    const auto answers_request = [](const MetricRequestSpec& spec, const MetricProvenance& provenance) {
        if (spec.backend_id == "perceptual" || compatible(spec, provenance)) {
            return true;
        }
        app_log::write(app_log::Level::warning, "vml.metric_cache",
                       spec.key + " not saved: its score is " + provenance.implementation_compatibility_id +
                           "'s, the request asks for " + spec.implementation_compatibility_id + "'s");
        return false;
    };
    DecodingMarks marks =
        decoding_marks(result.source_info.codec_name, result.source_info.profile, result.distorted_info.codec_name,
                       result.distorted_info.profile);
    add_grain_marks(marks, result.source_info, result.distorted_info);
    // Never overwrite a current-format dav1d-marked AV1 score with an unmarked score (e.g. imported from a run file).
    const auto overwrites_marks = [&](const std::filesystem::path& path, const std::optional<bool>& mark) {
        if (!(marks.av1_grain || marks.av1_grain_unknown) || mark != false) {
            return false;
        }
        try {
            const auto saved = read_score(path);
            return saved && current_format(saved->metadata) &&
                   saved->metadata.value(av1_grain_dav1d, nlohmann::json()) == av1_grain_dav1d_version;
        } catch (const std::exception&) {
            return false;
        }
    };
    // Plain metrics and their YUV luma aliases share one file; write entries with exact unrounded arrays first.
    std::vector<const MetricRequestSpec*> ordered;
    for (const MetricRequestSpec& spec : specs) {
        ordered.push_back(&spec);
    }
    std::stable_partition(ordered.begin(), ordered.end(), [&result](const MetricRequestSpec* spec) {
        const FrameMetricResult* metric = result.metric_results.frame(spec->key);
        return metric != nullptr && !metric->exact.empty();
    });
    std::set<std::filesystem::path> done;
    for (const MetricRequestSpec* spec_of : ordered) {
        const MetricRequestSpec& spec = *spec_of;
        const auto* frame = result.metric_results.frame(spec.key);
        const auto* sequence = frame ? nullptr : result.metric_results.sequence(spec.key);
        if (!frame && !sequence) continue;
        const auto& provenance = frame ? frame->provenance : sequence->provenance;
        if (!answers_request(spec, provenance)) continue;
        const auto stored = stored_spec(spec, provenance);
        const auto path = own_metric_path(directory, stored);
        if (overwrites_marks(path, frame ? frame->av1_grain_dav1d : sequence->av1_grain_dav1d)) continue;
        const auto write = [&](const auto& metric) {
            store_metric(path, metric, stored, marks);
            if (written) written->insert_or_assign(path, spec.key);
        };
        if (sequence) {
            write(*sequence);
            continue;
        }
        // A luma alias replaces a saved plain score only when it brings exact values.
        const bool alias = stored.key != spec.key;
        const bool keep_saved = alias && frame->exact.empty() && std::filesystem::exists(path);
        if (!keep_saved && done.insert(path).second) write(*frame);
        if (alias) {
            std::error_code ignored;
            std::filesystem::remove(own_metric_path(directory, spec), ignored);
        }
    }
    // Record file identities and hashes so moved/renamed/remuxed files can still be recognized.
    record_identity(edit, directory, source, distorted, recipe, false);
    return directory;
}

namespace {

bool same_array(const SavedScoreRecord& saved, const char* name, const NpyArray& own) {
    const auto found = saved.arrays.find(name);
    return found != saved.arrays.end() && found->second.data == own.data;
}

// True if `saved` contains the exact same serialized score arrays as `scores`.
bool holds(const SavedScoreRecord& saved, const FrameMetricResult& scores) {
    return same_array(saved, "frame", npy_int32(scores.frame)) &&
           same_array(saved, "values", npy_float32(scores.values));
}
bool holds(const SavedScoreRecord& saved, const SequenceMetricResult& scores) {
    return same_array(saved, "score", npy_float64_scalar(scores.score));
}

// Removes `path` only if it still holds `scores` (not overwritten by another run); returns false if unreadable/undeletable.
template <class Scores>
bool delete_if_it_holds(const std::filesystem::path& path, const Scores& scores) {
    std::error_code error;
    if (!std::filesystem::exists(path, error) && !error) {
        return true;
    }
    wait_until_closed(path);  // Wait briefly if another reader holds the file open.
    try {
        const std::optional<SavedScoreRecord> saved = read_score(path);
        if (!saved) {
            return false;  // Unreadable; cannot verify ownership.
        }
        if (!holds(*saved, scores)) {
            return true;  // Overwritten by a newer run; leave it intact.
        }
    } catch (const std::exception&) {
        return false;
    }
    std::filesystem::remove(path, error);
    return !error;
}

// Removes a comparison folder once no valid .npz score files remain in it.
void drop_empty_folder(const std::filesystem::path& directory, FolderEdit& edit) {
    std::error_code error;
    for (std::filesystem::directory_iterator entry(directory, error);
         !error && entry != std::filesystem::directory_iterator(); entry.increment(error)) {
        // Ignore dot-prefixed temp files from interrupted legacy writes.
        if (entry->path().extension() == ".npz" && !platform::path_text(entry->path().filename()).starts_with('.')) {
            return;
        }
    }
    if (!error) {
        std::filesystem::remove_all(directory, error);
        edit.changed(directory);
    }
}

}  // namespace

WrittenScores withdraw_scores(const MetricResultSet& scores, const WrittenScores& written) {
    WrittenScores left;
    for (const auto& [file, key] : written) {
        const FrameMetricResult* frames = scores.frame(key);
        const SequenceMetricResult* sequence = scores.sequence(key);
        if (frames == nullptr && sequence == nullptr) {
            continue;
        }
        const std::filesystem::path directory = file.parent_path();
        FolderEdit edit(directory);
        if (!(frames != nullptr ? delete_if_it_holds(file, *frames) : delete_if_it_holds(file, *sequence))) {
            left.emplace(file, key);
        }
        drop_empty_folder(directory, edit);
    }
    return left;
}

int clear_metrics(const std::filesystem::path& base, const std::filesystem::path& source,
                  const std::filesystem::path& distorted, const ComparisonRecipe& recipe,
                  const std::vector<MetricRequestSpec>& specs) {
    std::error_code error;
    const std::filesystem::path directory = own_directory(base, source, distorted, recipe, error);
    if (error == std::errc::device_or_resource_busy) {
        throw not_given_back(error, directory);  // Cannot inspect locked folder to know whether it holds scores to clear.
    }
    if (error) {
        return 0;  // Folder belongs to another scaler and could not be moved; nothing of this recipe to clear.
    }
    FolderEdit edit(directory);
    const ComparedSize compared = [&directory] {
        return compared_size(read_json(directory / "context.json").value_or(nlohmann::json()));
    };
    int removed = 0;
    const auto remove = [&removed](const std::filesystem::path& path) {
        std::error_code error;
        if (std::filesystem::remove(path, error)) {
            ++removed;
        }
    };
    const auto clear = [&](const MetricRequestSpec& spec) {
        if (is_auto_direct_metric(spec)) {
            for (const FoundScore& found : auto_direct_candidates(directory, spec)) {
                remove(found.file);
            }
            return;
        }
        // Clear both the shared plain-metric file and any legacy Y-plane file.
        const MetricRequestSpec saved = saved_spec(spec);
        if (saved.key == "vmaf" && saved.backend_id == "ffmpeg") {
            for (const FoundScore& found : vmaf_equivalents(directory, saved, compared)) {
                remove(found.file);
            }
        } else if (saved.key == "vmaf_v1" && saved.backend_id == "ffmpeg") {
            for (const FoundScore& found : old_v1_scores(directory, saved, compared)) {
                remove(found.file);
            }
        }
        remove(metric_path(directory, spec));
        if (saved.key != spec.key) {
            remove(own_metric_path(directory, spec));
        }
    };
    for (const MetricRequestSpec& spec : specs) {
        clear(spec);
        if (const auto older = without_model_hash(spec)) clear(*older);
    }
    drop_empty_folder(directory, edit);
    return removed;
}

std::string lookup_token(const std::filesystem::path& source, const std::filesystem::path& distorted,
                         const AnalysisRequest& request) {
    nlohmann::json metrics = nlohmann::json::array();
    for (const MetricRequestSpec& spec : request.metrics) {
        metrics.push_back(spec.identity());
    }
    return sha256_hex(nlohmann::json{{"recipe", recipe_hash(source, distorted, request.recipe)},
                                     {"test_rate", rate_text(request.recipe.test_rate)},
                                     {"metrics", metrics},
                                     {"backends", request.metric_backends}}
                          .dump());
}

}  // namespace vml
