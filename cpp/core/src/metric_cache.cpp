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

// `object` without the keys `names`.
nlohmann::json without(nlohmann::json object, std::initializer_list<const char*> names) {
    if (object.is_object()) {
        for (const char* name : names) {
            object.erase(name);
        }
    }
    return object;
}

// The saved scores that answer a perceptual request which does not fix
// where the metric is calculated, each with the request carrying its
// implementation: the request's Vship build's first, then the CPU's.
std::vector<FoundScore> auto_perceptual_candidates(const std::filesystem::path& directory,
                                                   const MetricRequestSpec& spec) {
    return matching_scores(directory, spec.key, [&spec](const SavedScoreRecord& record) -> ScoreMatch {
        const nlohmann::json request = record.metadata.value("request", nlohmann::json::object());
        const nlohmann::json compatibility = request.value("implementation_compatibility_id", nlohmann::json());
        const nlohmann::json provenance = record.metadata.value("provenance", nlohmann::json::object());
        const std::string value = compatibility.is_string() ? compatibility.get<std::string>() : std::string();
        if (!auto_perceptual_compatible(spec, value) || !provenance.is_object() ||
            provenance.value("implementation_compatibility_id", nlohmann::json()) != compatibility) {
            return std::nullopt;
        }
        MetricRequestSpec concrete = spec;
        concrete.implementation_compatibility_id = value;
        if (request != concrete.identity()) {
            return std::nullopt;
        }
        return std::pair{is_vship_id(value) ? 0 : 1, std::move(concrete)};
    });
}

// An object's member, or {} when it is missing, null or not an object (the
// Python app's `x.get(name) or {}`).
nlohmann::json member_object(const nlohmann::json& object, const char* name) {
    const nlohmann::json value = object.is_object() ? object.value(name, nlohmann::json()) : nlohmann::json();
    return value.is_object() ? value : nlohmann::json::object();
}

// The model a saved VMAF score was calculated with, or nothing when that is
// not certain (_vmaf_model_ran): an explicitly chosen (or bundled) model is
// the model; for Auto, the model the score's provenance records, or the one
// a score migrated from the first cache format was saved under.
std::optional<std::string> vmaf_model_ran(const nlohmann::json& request, const nlohmann::json& provenance) {
    const nlohmann::json parameters = member_object(request, "parameters");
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

// The size a folder's comparison is compared at (compared_size), by which Auto
// picks VMAF's model: asked only where a saved score's answer needs it.
using ComparedSize = std::function<std::optional<Size>()>;

// The model Auto picks for a comparison, worked out once and only where a
// score's answer needs it: by the size it is compared at, `pick` the model.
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

// Saved VMAF scores of the same comparison under another request that were
// calculated with the same model, best match first: for a request on Auto,
// any other Auto score, or a score of the model Auto picks here; for an
// explicit model, an Auto score that certainly ran it.
std::vector<FoundScore> vmaf_equivalents(const std::filesystem::path& directory, const MetricRequestSpec& spec,
                                         const ComparedSize& compared) {
    const nlohmann::json wanted = spec.identity();
    const nlohmann::json& parameters = wanted["parameters"];
    const nlohmann::json choice = parameters.value("model_choice", nlohmann::json());
    const nlohmann::json rest = without(wanted, {"parameters"});
    AutoModel auto_model(compared, model_for_resolution);
    const auto match = [&](const SavedScoreRecord& record) -> ScoreMatch {
        const nlohmann::json request = member_object(record.metadata, "request");
        const nlohmann::json stored = member_object(request, "parameters");
        if (without(request, {"parameters"}) != rest ||
            stored.value("custom_model", nlohmann::json("")) != parameters.value("custom_model", nlohmann::json(""))) {
            return std::nullopt;
        }
        MetricRequestSpec concrete = spec;
        concrete.parameters = stored;
        if (stored.value("model_choice", nlohmann::json()) == choice) {
            return std::pair{1, std::move(concrete)};
        }
        const std::optional<std::string> ran = vmaf_model_ran(request, member_object(record.metadata, "provenance"));
        if (!ran) {
            return std::nullopt;
        }
        const bool same_model =
            choice == std::string(auto_model_choice)
                ? auto_model() == ran
                : choice.is_string() && choice.get<std::string>().starts_with("version=") &&
                      stored.value("model_choice", nlohmann::json()) == std::string(auto_model_choice) &&
                      *ran == choice.get<std::string>();
        return same_model ? ScoreMatch(std::pair{2, std::move(concrete)}) : std::nullopt;
    };
    return matching_scores(directory, "vmaf", match, metric_path(directory, spec));
}

bool is_v1_choice(const nlohmann::json& choice) {
    return choice.is_string() && !choice.get<std::string>().empty() && is_builtin_model_choice(choice.get<std::string>());
}

// VMAF v1 scores saved before VMAF v1 had a column of its own: under the key
// "vmaf", with a bundled v1 model as the model choice. They answer a VMAF v1
// request for that model, or one on Auto when it is the model Auto picks.
std::vector<FoundScore> old_v1_scores(const std::filesystem::path& directory, const MetricRequestSpec& spec,
                                      const ComparedSize& compared) {
    const nlohmann::json wanted = spec.identity();
    const nlohmann::json choice = wanted["parameters"].value("model_choice", nlohmann::json());
    const nlohmann::json rest = without(wanted, {"key", "parameters"});
    AutoModel auto_model(compared, v1_model_for_resolution);
    return matching_scores(directory, "vmaf", [&](const SavedScoreRecord& record) -> ScoreMatch {
        const nlohmann::json request = member_object(record.metadata, "request");
        const nlohmann::json stored = member_object(request, "parameters");
        const nlohmann::json stored_choice = stored.value("model_choice", nlohmann::json());
        if (!is_v1_choice(stored_choice) || without(request, {"key", "parameters"}) != rest) {
            return std::nullopt;
        }
        const bool same_model = choice == std::string(auto_model_choice)
                                    ? auto_model() && stored_choice == *auto_model()
                                    : stored_choice == choice;
        if (!same_model) {
            return std::nullopt;
        }
        MetricRequestSpec concrete = spec;
        concrete.key = "vmaf";
        concrete.parameters = stored;
        return std::pair{0, std::move(concrete)};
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

void loaded_model(const MetricResultSet& results, const std::vector<MetricRequestSpec>& specs, const std::string& key,
                  std::string& model, std::optional<std::string>& choice) {
    const FrameMetricResult* metric = results.frame(key);
    const auto spec =
        std::find_if(specs.begin(), specs.end(), [&key](const MetricRequestSpec& asked) { return asked.key == key; });
    if (metric == nullptr || spec == specs.end()) {
        return;
    }
    if (const std::optional<nlohmann::json> ran = parameter(metric->provenance, "model");
        ran && ran->is_string() && !ran->get<std::string>().empty()) {
        model = ran->get<std::string>();
    }
    if (const auto chosen = spec->parameters.find("model_choice"); chosen != spec->parameters.end()) {
        if (chosen->is_string()) {
            choice = chosen->get<std::string>();
        } else {
            choice.reset();
        }
    }
}

std::vector<std::pair<nlohmann::json, double>> other_parameters(const std::filesystem::path& directory,
                                                                const MetricRequestSpec& spec, bool ranged,
                                                                const ComparisonRecipe& recipe) {
    const nlohmann::json wanted = spec.identity();
    const nlohmann::json rest = without(wanted, {"parameters"});
    if (score_files(directory, spec.key).empty()) {
        return {};  // context.json not read for nothing
    }
    nlohmann::json context = read_json(directory / "context.json").value_or(nlohmann::json());
    if (made_with_another_scaler(context, recipe)) {
        return {};
    }
    with_profiles_read_now(context, recipe);
    const PairFacts pair = pair_facts(context);
    const auto match = [&](const SavedScoreRecord& record) -> ScoreMatch {
        const nlohmann::json& metadata = record.metadata;
        const nlohmann::json request = metadata.value("request", nlohmann::json::object());
        if (!decoded_as_now(metadata, pair.marks) || metadata.value("kind", nlohmann::json()) != "sequence" ||
            without(request, {"parameters"}) != rest ||
            request.value("parameters", nlohmann::json()) == wanted.at("parameters")) {
            return std::nullopt;
        }
        const nlohmann::json made = metadata.value("provenance", nlohmann::json());
        if (made.is_object()) {
            const std::optional<MetricProvenance> provenance = provenance_from(made);
            if (!provenance || stale_score(*provenance, pair) ||
                (ranged && !provenance->parameters.contains("range_frames"))) {
                return std::nullopt;
            }
        } else if (ranged) {
            return std::nullopt;
        }
        MetricRequestSpec other = spec;
        other.parameters = request.at("parameters");
        return other.parameters.is_object() ? ScoreMatch(std::pair{0, std::move(other)}) : std::nullopt;
    };
    std::vector<std::pair<nlohmann::json, double>> found;
    for (const FoundScore& score : matching_scores(directory, spec.key, match)) {
        // The score alone: its seconds' scores may be cut short.
        if (const std::optional<double> value = single_score(score.record); value && std::isfinite(*value)) {
            found.emplace_back(score.request.parameters, *value);
        }
    }
    return found;
}

std::optional<LoadedMetric> load_metric(const SavedFolder& folder, const MetricRequestSpec& spec, Device backend) {
    const std::filesystem::path& directory = folder.directory;
    const DecodingMarks& marks = folder.pair.marks;
    const auto stale = [&folder](const LoadedMetric& metric) {
        return stale_score(provenance_of(metric), folder.pair);
    };
    const ComparedSize compared = [&folder] { return compared_size(folder.context); };
    if (saved_as(spec.key) != spec.key) {
        // A YUV metric's Y: the plain metric's score, from its file, or from
        // the Y's own file of before (own_metric_path).
        std::optional<LoadedMetric> result = load_metric(folder, saved_spec(spec), backend);
        if (!result) {
            result = load_metric_file(own_metric_path(directory, spec), spec, marks);
            return result && !stale(*result) ? result : std::nullopt;
        }
        std::visit([&spec](auto& metric) { metric.key = spec.key; }, *result);
        return result;
    }
    if (is_auto_perceptual(spec)) {
        for (const FoundScore& found : auto_perceptual_candidates(directory, spec)) {
            if (backend == Device::cpu && is_vship_id(found.request.implementation_compatibility_id)) {
                continue;
            }
            std::optional<LoadedMetric> result = answer_of(found.record, found.request, marks);
            if (result && !stale(*result)) {
                return result;
            }
        }
        return std::nullopt;
    }
    std::optional<LoadedMetric> result = load_metric_file(metric_path(directory, spec), spec, marks);
    if (result && stale(*result)) {
        return std::nullopt;
    }
    // The scores found under another request are not held to `stale`, as a score
    // of the request itself is.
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
            std::optional<LoadedMetric> old = answer_of(found.record, found.request, marks);
            if (old && std::holds_alternative<FrameMetricResult>(*old)) {
                FrameMetricResult v1 = std::get<FrameMetricResult>(std::move(*old));
                v1.key = "vmaf_v1";
                return v1;
            }
        }
    }
    return result;
}

namespace {

// Moves `folder`, a comparison's, out of the saved comparisons, whole: into
// v2's replaced_folder, under a name of its own. Nothing there is listed or
// found by a lookup (two folders down, as what a delete moved aside);
// Settings' Delete all deletes it with the rest. Why it could not be moved, or
// none.
std::error_code set_aside(const std::filesystem::path& base, const std::filesystem::path& folder) {
    const std::filesystem::path aside = base / format_folder / replaced_folder;
    std::error_code error;
    const std::filesystem::file_type type = std::filesystem::symlink_status(aside, error).type();
    if (type != std::filesystem::file_type::directory && type != std::filesystem::file_type::not_found) {
        return std::make_error_code(std::errc::not_a_directory);  // a link someone made, say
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

// Where the folder named for `recipe`'s comparison holds scores made with
// another scaling algorithm (made_with_another_scaler), gives them back: the
// folder, whole, takes the name its own recipe gives. Nothing has the folder's
// old name then. Why it could not be done (a file held open), or why it is not
// known whose it is (its context.json cannot be read now), or none.
//
// A folder that has the name already is set aside first, unless it goes back
// to yet another algorithm itself. Its scores may be of two algorithms: v2.4
// to v3.1.1 renamed a third one's folder to the name, left free, and then
// saved in it. Nothing tells which are whose, so none of them is moved in; nor
// does anything tell it from a right one, which v2.4 to v2.6 could make there.
// `further`: how many more folders may be looked at so.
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
        context = read_json(context_file, unread);  // a scan or a backup held it for a moment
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

// What own_directory's `error` is told as.
std::runtime_error not_given_back(const std::error_code& error, const std::filesystem::path& directory) {
    if (error == std::errc::device_or_resource_busy) {
        return std::runtime_error("the saved scores there cannot be read now: " +
                                  platform::path_text(directory / "context.json"));
    }
    return std::runtime_error("the saved scores there are another scaling algorithm's and could not be moved: " +
                              python_os_error(error, directory));
}

// recipe_directory's folder for a save or a clear, the scores of each scaling
// algorithm given back to their own first: those kept under this algorithm's
// name, and this one's kept under another's. `error` says why the first could
// not be, none where nothing else is in this comparison's folder. The second,
// where they cannot be moved now, are used where they are, as the lookups do;
// where it cannot be read now whether a folder holds them, `error` says so and
// that folder is returned. (None holds the default algorithm's.)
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
    return settings.cache_dir_path().value_or(default_cache_dir());
}

std::string recipe_hash(const std::filesystem::path& source, const std::filesystem::path& distorted,
                        const ComparisonRecipe& recipe) {
    return hash_of(file_identity(source), file_identity(distorted), recipe.identity());
}

bool run_takes(const std::filesystem::path& folder, const MetricRequestSpec& spec, const std::filesystem::path& file,
               const MetricProvenance& made, std::optional<Device> choice,
               const std::function<bool(const std::string&)>& gpu_can_score, const std::vector<ColourTags>& infos,
               bool resolution_test) {
    // A SSIMULACRA2 or Butteraugli request that leaves the device open reads
    // each implementation's file (auto_perceptual_candidates): the one this
    // score's implementation is saved in (stored_spec).
    const MetricRequestSpec read = is_auto_perceptual(spec) ? stored_spec(spec, made) : spec;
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
        throw not_given_back(error, directory);  // nothing written: two algorithms' scores could be one comparison's
    }
    // Should this end half-way, the index reads the folder as it is: at once
    // where a file cannot be written (the exception ends `edit`), at its
    // next listing after a crash.
    FolderEdit edit(directory);
    const std::string context = python_json_compact(context_json(result, label, recipe));
    forget_scores_of_another_picture(directory, nlohmann::json::parse(context));
    edit.write_context(directory, context);
    // A score saved under a request it does not answer would answer it from
    // then on: loading checks the saved request, not the score. A perceptual
    // score is saved under its own implementation's id (stored_spec), which
    // answers only requests that take that implementation's scores.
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
    // A kept score that says nothing of its pair's AV1 grain (a run file's,
    // which Windows takes) never replaces a saved one of the current format
    // that says it; any other it replaces as before.
    const auto overwrites_marks = [&](const MetricRequestSpec& spec, const MetricProvenance& provenance,
                                      const std::optional<bool>& mark) {
        if (!(marks.av1_grain || marks.av1_grain_unknown) || mark != false) {
            return false;
        }
        try {
            const auto saved = read_score(metric_path(directory, stored_spec(spec, provenance)));
            return saved && current_format(saved->metadata) &&
                   saved->metadata.value(av1_grain_dav1d, nlohmann::json()) == av1_grain_dav1d_version;
        } catch (const std::exception&) {
            return false;
        }
    };
    // A plain metric and its YUV metric's Y share a file (metric_path): it is
    // written once, from the score that has its scores as calculated where
    // one has (saves_exact), and the Y's own file of before goes.
    std::vector<const MetricRequestSpec*> ordered;
    for (const MetricRequestSpec& spec : specs) {
        ordered.push_back(&spec);
    }
    std::stable_partition(ordered.begin(), ordered.end(), [&result](const MetricRequestSpec* spec) {
        const FrameMetricResult* metric = result.metric_results.frame(spec->key);
        return metric != nullptr && !metric->exact.empty();
    });
    std::set<std::filesystem::path> done;
    const auto wrote = [written](const std::filesystem::path& path, const std::string& key) {
        if (written != nullptr) {
            written->insert_or_assign(path, key);
        }
    };
    for (const MetricRequestSpec* spec_of : ordered) {
        const MetricRequestSpec& spec = *spec_of;
        if (const FrameMetricResult* metric = result.metric_results.frame(spec.key)) {
            if (!answers_request(spec, metric->provenance) ||
                overwrites_marks(spec, metric->provenance, metric->av1_grain_dav1d)) {
                continue;
            }
            // A Y never replaces its plain metric's saved score, which another route may have made (a CPU
            // MS-SSIM, 1e-6 from the GPU's on a few frames), except to add the scores as calculated (the CPU's
            // PSNR and SSIM, the same either way).
            const std::filesystem::path path = metric_path(directory, stored_spec(spec, metric->provenance));
            const bool alias = saved_as(spec.key) != spec.key;
            const bool keep_saved = alias && metric->exact.empty() && std::filesystem::exists(path);
            if (!keep_saved && done.insert(path).second) {
                store_metric(directory, *metric, spec, marks);
                wrote(path, spec.key);
            }
            if (alias) {
                std::error_code ignored;
                std::filesystem::remove(own_metric_path(directory, spec), ignored);
            }
        } else if (const SequenceMetricResult* sequence = result.metric_results.sequence(spec.key)) {
            if (answers_request(spec, sequence->provenance) &&
                !overwrites_marks(spec, sequence->provenance, sequence->av1_grain_dav1d)) {
                store_metric(directory, *sequence, spec, marks);
                wrote(metric_path(directory, stored_spec(spec, sequence->provenance)), spec.key);
            }
        }
    }
    // What the files are, to know them by when their paths change.
    record_identity(edit, directory, source, distorted, recipe, false);
    return directory;
}

namespace {

bool same_array(const SavedScoreRecord& saved, const char* name, const NpyArray& own) {
    const auto found = saved.arrays.find(name);
    return found != saved.arrays.end() && found->second.data == own.data;
}

// Whether `saved` holds these very scores, as store_metric writes them.
bool holds(const SavedScoreRecord& saved, const FrameMetricResult& scores) {
    return same_array(saved, "frame", npy_int32(scores.frame)) &&
           same_array(saved, "values", npy_float32(scores.values));
}
bool holds(const SavedScoreRecord& saved, const SequenceMetricResult& scores) {
    return same_array(saved, "score", npy_float64_scalar(scores.score));
}

// Deletes the score file `path` if it holds `scores`, once no other program has it open. False where it may hold them
// still: it cannot be read, or not be deleted.
template <class Scores>
bool delete_if_it_holds(const std::filesystem::path& path, const Scores& scores) {
    std::error_code error;
    if (!std::filesystem::exists(path, error) && !error) {
        return true;
    }
    wait_until_closed(path);  // and tried all the same: some readers let it go
    try {
        const std::optional<SavedScoreRecord> saved = read_score(path);
        if (!saved) {
            return false;  // whose scores it holds is not known
        }
        if (!holds(*saved, scores)) {
            return true;  // another run's, saved since
        }
    } catch (const std::exception&) {
        return false;
    }
    std::filesystem::remove(path, error);
    return !error;
}

// Deletes a comparison's folder once its last score is gone.
void drop_empty_folder(const std::filesystem::path& directory, FolderEdit& edit) {
    std::error_code error;
    for (std::filesystem::directory_iterator entry(directory, error);
         !error && entry != std::filesystem::directory_iterator(); entry.increment(error)) {
        // Not a save that a crash cut short (write_file_whole's ".name.N.npz" of old).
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
        throw not_given_back(error, directory);  // it may hold nothing to clear: not known
    }
    if (error) {
        return 0;  // not moved now: another algorithm's scores, none of this comparison's to clear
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
    for (const MetricRequestSpec& spec : specs) {
        if (is_auto_perceptual(spec)) {
            for (const FoundScore& found : auto_perceptual_candidates(directory, spec)) {
                remove(found.file);
            }
            continue;
        }
        // A YUV metric's Y goes with the plain metric's file that holds it,
        // and with its own file of before (own_metric_path).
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
                                     {"metrics", metrics}}
                          .dump());
}

}  // namespace vml
