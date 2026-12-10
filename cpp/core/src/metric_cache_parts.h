// What the files of metric_cache (metric_cache.h) share: metric_cache.cpp,
// which saves and clears a comparison's scores and finds the one saved for a
// metric's request; metric_cache_load.cpp, which loads a request's saved scores
// back; metric_cache_lookup.cpp, which finds the saved comparisons of files
// renamed, moved or remuxed; saved_video_records.cpp, which records what those
// are known by; and metric_cache_maintenance.cpp, the saved scores' size,
// clearing and paths. Apart from them: a score's own file
// (saved_score_files.h), a comparison's context.json (saved_context.h) and
// identity.json (saved_identity.h), the comparisons and the files as this
// process knows them (recorded_comparisons.h, known_files.h), and which saved
// scores still hold (score_validity.h).
// Private to vml_core: in a namespace of its own, so that no name here meets
// another file's own helper of the same name.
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

// The folder of this format's comparisons under the cache's base.
inline constexpr const char* format_folder = "v2";
// The folder in it of what was set aside (metric_cache.cpp's set_aside). Its
// name starts with a dot, as a delete's .deleted: no listing takes it for a
// comparison.
inline constexpr const char* replaced_folder = ".replaced";

// The metric key of a comparison folder's score file, named
// "<key>_<hash>.npz"; none for any other file. As the listings read a
// folder (saved_index's read_folder, list_saved_comparisons' walk).
inline std::optional<std::string> score_file_key(std::string_view name) {
    const std::size_t hash = name.rfind('_');
    if (!name.ends_with(".npz") || hash == std::string_view::npos || hash == 0) {
        return std::nullopt;
    }
    return std::string(name.substr(0, hash));
}

// A comparison's folder name: the hash of its two files' identities
// (file_identity) and its recipe's identity.
std::string hash_of(const std::string& source_identity, const std::string& distorted_identity,
                    const nlohmann::json& recipe_identity);

// A recipe's identity as folders were named by it before 2026-10-03: with
// its scaling algorithm always, a resolution test's its own. Today's
// (ComparisonRecipe::identity) names one only where it is not the default,
// so the two differ for the default alone, and for a resolution test.
nlohmann::json older_identity(const ComparisonRecipe& recipe);

// The model and model choice of VMAF, VMAF v1 or HDR VMAF (`key`) in a result of saved
// scores (the Python app's _loaded_model). When it was loaded: the model its
// score was made with, as its file records it, and the choice of the request
// it answers, as calculating that request would give them. Otherwise `model`
// and `choice` stay as they are, context.json's: those of the result saved
// last, which can be another display's CVVDP alone (model "") or VMAF with
// another model chosen.
void loaded_model(const MetricResultSet& results, const std::vector<MetricRequestSpec>& specs, const std::string& key,
                  std::string& model, std::optional<std::string>& choice);

// saved_video_records.cpp: writes a comparison folder's identity.json: each file's path identity and
// sampled_file_hash, the reference's video_fingerprint (where a
// fingerprinter is set) and its whole stream_fingerprint, the frame rate the
// test video was read at (`recipe`'s) and its stream_fingerprint, of its
// first packets and of all of them, the streams where they were read already
// (record_streams reads them), for recipe_directory to recognise them by
// when their paths change or they are remuxed. With `only_if_missing`, a folder that has one
// keeps it.
void record_identity(FolderEdit& edit, const std::filesystem::path& directory, const std::filesystem::path& source,
                     const std::filesystem::path& distorted, const ComparisonRecipe& recipe,
                     bool only_if_missing);

// Records in the identity.json of the comparison in `directory` the files
// this process found by their streams to be its reference or test video at
// other paths or times (identity.json's "confirmed"), so that the next
// process finds them by their paths without reading them whole again.
// Whether any was recorded.
bool record_confirmed(const std::filesystem::path& directory);

// metric_cache_maintenance.cpp: records that the reference (`source`) and/or the test video (`distorted`)
// of the comparison saved in `folder` are now at another path, the same
// files (saved_relocation.h checks that first): its context.json's paths and
// its identity.json's path identities are rewritten, nothing else of what
// they recorded (sampled hashes, fingerprints). context.json keeps its time,
// so the comparison keeps its saved date. Throws std::runtime_error (or a
// filesystem_error) where a file cannot be read or written; a comparison
// without an identity.json cannot be told to be the same files, and throws.
// A resolution test (its context.json's resample_target) is written as a new
// one's save writes it: `distorted` is the made-up path, its info and
// identity the reference's file (`source`, which must then be given too).
void rewrite_saved_paths(FolderEdit& edit, const std::filesystem::path& folder,
                         const std::optional<std::filesystem::path>& source,
                         const std::optional<std::filesystem::path>& distorted);

// metric_cache_load.cpp: whether `context`, of the folder of `recipe`'s
// comparison, is of one scaled with another algorithm. v2.4 to v3.1.1 renamed
// such a folder to the comparison's name when it had none of its own: the
// context's recipe still names the algorithm its scores were made with. False
// where nothing was scaled (the scores are the same), for a resolution test,
// and for what a version before those saved (no "saved_by"): until v2.3 all
// algorithms were one comparison by decision, and what was saved so stays so.
bool made_with_another_scaler(const nlohmann::json& context, const ComparisonRecipe& recipe);

// A comparison's folder with its context.json, its videos' profiles filled in
// (with_profiles_read_now), and what that says of its pair.
struct SavedFolder {
    std::filesystem::path directory;
    nlohmann::json context;
    PairFacts pair;
};
// metric_cache_load.cpp: the folder of `recipe`'s scores where it has another
// scaling algorithm's name (made_with_another_scaler), until a save or a clear
// gives it back. It comes before a folder of `recipe`'s own name, whose scores
// may be of two algorithms then (give_back_another_scalers_scores,
// metric_cache.cpp). Nothing is looked for with the default algorithm: no
// version renamed its folder to another's.
std::optional<SavedFolder> folder_under_another_scaler(const std::filesystem::path& base,
                                                       const std::filesystem::path& source,
                                                       const std::filesystem::path& distorted,
                                                       const ComparisonRecipe& recipe);

// metric_cache_load.cpp: the comparison a context.json's data describes, as
// saved_comparison gives a folder's.
std::optional<std::pair<ComparisonResult, std::string>> comparison_of(const nlohmann::json& context);

// Removes the scores saved in `directory` if its context cut other black bars
// than `context`, which replaces it: they would answer as this picture's.
void forget_scores_of_another_picture(const std::filesystem::path& directory, const nlohmann::json& context);

// The whole-video scores saved for `spec`'s metric with other parameters but
// otherwise the same request, each with those parameters
// (load_other_parameters): CVVDP's for other displays, by the same Vship
// build. In a range (`ranged`), only a ranged run's: a duration limit's,
// saved before ranges, pooled more frames than the range has. `recipe`
// gives the videos' profiles where the context has none
// (with_profiles_read_now).
std::vector<std::pair<nlohmann::json, double>> other_parameters(const std::filesystem::path& directory,
                                                                const MetricRequestSpec& spec, bool ranged,
                                                                const ComparisonRecipe& recipe);

// One saved metric score of `folder` (load_metric), or nothing. `backend` is where the
// user set a perceptual metric to be calculated: "cpu" accepts only a CPU
// score; "gpu" prefers the request's Vship build's score and also accepts a
// CPU one, which is what that choice makes on a PC without a suitable GPU. A
// score known to be wrong is passed over.
std::optional<LoadedMetric> load_metric(const SavedFolder& folder, const MetricRequestSpec& spec, Device backend);

}  // namespace vml::cache_parts
