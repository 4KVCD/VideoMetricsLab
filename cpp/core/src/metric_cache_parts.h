// What the files of metric_cache (metric_cache.h) share: metric_cache.cpp,
// which saves and clears a comparison's scores and finds the one saved for a
// metric's request; metric_cache_load.cpp, which loads a request's saved scores
// back; metric_cache_lookup.cpp, which finds the saved comparisons of files
// renamed, moved or remuxed; and metric_cache_maintenance.cpp, the saved scores'
// size, clearing and paths. Apart from them: a score's own file
// (saved_score_files.h), a comparison's context.json (saved_context.h), and
// which saved scores still hold (score_validity.h).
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

// Writes a comparison folder's identity.json: each file's path identity and
// sampled_file_hash, the reference's video_fingerprint (where a
// fingerprinter is set) and its whole stream_fingerprint, the frame rate the
// test video was read at (`recipe`'s) and its stream_fingerprint, of its
// first packets and of all of them, the streams where they were read already
// (record_streams reads them), for recipe_directory to recognise them by
// when their paths change or they are remuxed. With `only_if_missing`, a folder that has one
// keeps it.
// Records in the identity.json of the comparison in `directory` the files
// this process found by their streams to be its reference or test video at
// other paths or times (identity.json's "confirmed"), so that the next
// process finds them by their paths without reading them whole again.
// Whether any was recorded.
bool record_confirmed(const std::filesystem::path& directory);

void record_identity(const std::filesystem::path& directory, const std::filesystem::path& source,
                     const std::filesystem::path& distorted, const ComparisonRecipe& recipe,
                     bool only_if_missing);

// metric_cache_load.cpp: whether `context`, of the folder of `recipe`'s
// comparison, is of one scaled with another algorithm. v2.4 to v3.1.1 renamed
// such a folder to the comparison's name when it had none of its own: the
// context's recipe still names the algorithm its scores were made with. False
// where nothing was scaled (the scores are the same), for a resolution test,
// and for what a version before those saved (no "saved_by"): until v2.3 all
// algorithms were one comparison by decision, and what was saved so stays so.
bool made_with_another_scaler(const nlohmann::json& context, const ComparisonRecipe& recipe);

// A recipe's folder found for another recipe's lookup, with its context.json.
struct OtherRecipeFolder {
    std::filesystem::path directory;
    nlohmann::json context;
};
// metric_cache_load.cpp: the folder of `recipe`'s scores where it has another
// scaling algorithm's name (made_with_another_scaler), until a save or a clear
// gives it back. It comes before a folder of `recipe`'s own name, whose scores
// may be of two algorithms then (give_back_another_scalers_scores,
// metric_cache.cpp). Nothing is looked for with the default algorithm: no
// version renamed its folder to another's.
std::optional<OtherRecipeFolder> folder_under_another_scaler(const std::filesystem::path& base,
                                                             const std::filesystem::path& source,
                                                             const std::filesystem::path& distorted,
                                                             const ComparisonRecipe& recipe);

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

// One saved metric score (load_metric), or nothing. `backend` is where the
// user set a perceptual metric to be calculated: "cpu" accepts only a CPU
// score; "gpu" prefers the request's Vship build's score and also accepts a
// CPU one, which is what that choice makes on a PC without a suitable GPU. A
// score known to be wrong is passed over. `context` is the comparison's
// context.json.
std::optional<LoadedMetric> load_metric(const std::filesystem::path& directory, const MetricRequestSpec& spec,
                                        Device backend, const nlohmann::json& context);

// ---------------------------------------------- shared by metric_cache's files

// metric_cache_lookup.cpp: a saved file's member `name` of `object`, or null
// where `object` is not an object or has none (a file damaged, or edited by
// hand), never a throw: the one guarded read of the saved files' JSON.
const nlohmann::json& field_of(const nlohmann::json& object, const char* name);
// metric_cache_lookup.cpp: what this process knows of the saved comparisons'
// files (recorded_changed, recorded_forgotten, note_confirmed), a file's
// sampled hash, whether a file's stream is one recorded (stream_is), and
// identity.json's fields.
void recorded_changed(const std::filesystem::path& folder);
void recorded_forgotten(const std::filesystem::path& base);
std::optional<std::string> sampled_of(const std::filesystem::path& file);
std::optional<bool> stream_is(const std::filesystem::path& file, const std::string& recorded,
                              const std::string& head, const std::string& what, StreamReads& reads);
void note_confirmed(const std::filesystem::path& folder, bool reference, const std::string& identity);
bool known_as(const std::string& identity, const std::string& path, const std::vector<std::string>& confirmed);
std::string rate_text(double fps);
std::string text_at(const nlohmann::json& data, const char* side, const char* field);
std::vector<std::string> texts_at(const nlohmann::json& data, const char* side, const char* field);
bool stream_of_this_format(const nlohmann::json& data, const char* side);
// metric_cache_lookup.cpp: the identity.json of the comparison in `folder`,
// without the streams that may be a cover's (forget_cover_streams); nothing
// where it cannot be read.
std::optional<nlohmann::json> read_identity(const std::filesystem::path& folder);
// The same, and `unread` set where one of its files could not be read for
// the moment (read_json): it may then lack a stream that is the video's, and
// must not be written back.
std::optional<nlohmann::json> read_identity(const std::filesystem::path& folder, bool& unread);

}  // namespace vml::cache_parts
