// What the files of metric_cache (metric_cache.h) share: metric_cache.cpp,
// which keeps the saved scores' files; metric_cache_load.cpp, which loads a
// request's saved scores back; metric_cache_lookup.cpp, which finds the
// saved comparisons of files renamed, moved or remuxed; and
// metric_cache_maintenance.cpp, the saved scores' size, clearing and paths.
// Private to vml_core: in a namespace of its own, so that no name here meets
// another file's own helper of the same name.
#pragma once

#include <nlohmann/json.hpp>

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "vml/analysis_request.h"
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

using LoadedMetric = std::variant<FrameMetricResult, SequenceMetricResult>;

// A provenance parameter's value: the JSON its text holds.
std::optional<nlohmann::json> parameter(const MetricProvenance& provenance, const std::string& name);

// The model and model choice of VMAF, VMAF v1 or HDR VMAF (`key`) in a result of saved
// scores (the Python app's _loaded_model). When it was loaded: the model its
// score was made with, as its file records it, and the choice of the request
// it answers, as calculating that request would give them. Otherwise `model`
// and `choice` stay as they are, context.json's: those of the result saved
// last, which can be another display's CVVDP alone (model "") or VMAF with
// another model chosen.
void loaded_model(const MetricResultSet& results, const std::vector<MetricRequestSpec>& specs, const std::string& key,
                  std::string& model, std::optional<std::string>& choice);

// The provenance a loaded score was saved with.
const MetricProvenance& provenance_of(const LoadedMetric& metric);

// Whether a SSIMULACRA2 or Butteraugli score's compatibility id is a Vship
// build's (the GPU's), which comes before the CPU's.
bool is_vship_id(std::string_view id);

// Whether a request is a SSIMULACRA2 or Butteraugli one that does not fix
// where the metric is calculated: on the GPU by its Vship build, or on the
// CPU (score_identity.h).
bool is_auto_perceptual(const MetricRequestSpec& spec);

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

// A JSON file's data, or nothing for a file that is missing or not JSON.
std::optional<nlohmann::json> read_json(const std::filesystem::path& path);
// The same, and `unread` set where the file is there but could not be read
// (held open by another program: a scan, a backup), or whether it is there
// could not be told: worth reading again later, unlike one missing or not
// JSON.
std::optional<nlohmann::json> read_json(const std::filesystem::path& path, bool& unread);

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

// Whether a score file's metadata is of the format this app writes.
bool current_format(const nlohmann::json& metadata);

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

// Fills in a context.json's missing video profiles from `recipe`'s, as the
// videos are read now (in memory only). A comparison saved before 2.3 has
// none, and its H.264 scores would otherwise count as made from a maybe
// lossless 4:4:4 video (decoding_marks). Its folder is the same files' (by
// their identity in recipe_hash), so the profiles read now are theirs.
void with_profiles_read_now(nlohmann::json& context, const ComparisonRecipe& recipe);

// One saved metric score (load_metric), or nothing. `backend` is where the
// user set a perceptual metric to be calculated: "cpu" accepts only a CPU
// score; "gpu" prefers the request's Vship build's score and also accepts a
// CPU one, which is what that choice makes on a PC without a suitable GPU. A
// score known to be wrong is passed over. `context` is the comparison's
// context.json.
std::optional<LoadedMetric> load_metric(const std::filesystem::path& directory, const MetricRequestSpec& spec,
                                        Device backend, const nlohmann::json& context);

// A result's FramesShort as context.json keeps it (null without one), and
// read back (nothing from null, a missing key or anything malformed): a run
// that loads the scores then need not count the frames again. A verdict
// saved under an earlier "counts_rule" (frame_counts_rule_version), or
// none, loses its counts or refusal unless `source` and `test` (its videos'
// saved paths) are both MP4s: counted again, or "may be out of sync" until
// then.
nlohmann::json frames_short_json(const std::optional<FramesShort>& short_of);
std::optional<FramesShort> frames_short_from_json(const nlohmann::json& saved, const std::filesystem::path& source,
                                                  const std::filesystem::path& test);

// The rule a saved verdict's frame counts were made by ("counts_rule" in
// context.json's "frames_short"; none before 3). 3: an AVI counted by its
// packets, a packet without a presentation time left out only in Matroska
// and only where it has no decoding time either, and a count of 0 not
// taken as one.
inline constexpr int frame_counts_rule_version = 3;

// ---------------------------------------------- shared by metric_cache's files

// metric_cache.cpp: writes `bytes` to `path` through a temporary file renamed
// over it, so that a crash never leaves half a file.
void write_atomically(const std::filesystem::path& path, const std::string& bytes);
// metric_cache.cpp: the scale direction a comparison's context.json saved:
// its own "scale_direction", else its recipe's (every save writes both, from
// one value: a damaged one reads as the other). A context with neither
// (saved before either was) takes `unsaved` where given. Throws
// std::invalid_argument where none of these gives one: the comparison is
// then not read, rather than read with a direction it was not made with.
ScaleDirection saved_scale_direction(const nlohmann::json& context, std::optional<ScaleDirection> unsaved);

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
                              const std::string& head, const std::string& what);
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
