// A comparison's context.json (what its saved scores are of) written and read back,
// and the saved scores' JSON files. Private to vml_core.
#pragma once

#include <nlohmann/json.hpp>

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "score_validity.h"
#include "vml/analysis_request.h"
#include "vml/geometry.h"
#include "vml/metric_cache.h"
#include "vml/results.h"
#include "vml/video.h"

namespace vml::cache_parts {

// A JSON file's data, or nothing for a file that is missing or not JSON.
std::optional<nlohmann::json> read_json(const std::filesystem::path& path);
// The same, and `unread` set where the file is there but could not be read
// (held open by another program: a scan, a backup), or whether it is there
// could not be told: worth reading again later, unlike one missing or not
// JSON.
std::optional<nlohmann::json> read_json(const std::filesystem::path& path, bool& unread);

// A saved file's member `name` of `object`, or null where `object` is not an
// object or has none (a file damaged, or edited by hand), never a throw: the one
// guarded read of the saved files' JSON.
const nlohmann::json& field_of(const nlohmann::json& object, const char* name);

// Writes `bytes` to `path` through a temporary file renamed over it, so that a
// crash never leaves half a file.
void write_atomically(const std::filesystem::path& path, const std::string& bytes);

// The comparison's context.json: its files, crops, frame rate and recipe.
nlohmann::json context_json(const ComparisonResult& result, const std::string& label, const ComparisonRecipe& recipe);

// The scale direction a comparison's context.json saved:
// its own "scale_direction", else its recipe's (every save writes both, from
// one value: a damaged one reads as the other). A context with neither
// (saved before either was) takes `unsaved` where given. Throws
// std::invalid_argument where none of these gives one: the comparison is
// then not read, rather than read with a direction it was not made with.
ScaleDirection saved_scale_direction(const nlohmann::json& context, std::optional<ScaleDirection> unsaved);

// Whether a comparison's context.json is a resolution test's.
bool context_resolution_test(const nlohmann::json& context);

// The two videos' colour tags as a comparison's context.json has them.
std::vector<ColourTags> context_colour_tags(const nlohmann::json& context);

// What the rules on its scores ask of a comparison's pair, from its context.json
// (anything but an object: none is known). Asked once its videos' profiles are
// filled in (with_profiles_read_now): H.264 of no known profile counts as maybe
// lossless.
PairFacts pair_facts(const nlohmann::json& context);

// The size a comparison's frames are compared at, from its context.json.
std::optional<Size> compared_size(const nlohmann::json& context);

// Fills in a context.json's missing video profiles from `recipe`'s, as the
// videos are read now (in memory only). A comparison saved before 2.3 has
// none, and its H.264 scores would otherwise count as made from a maybe
// lossless 4:4:4 video (decoding_marks). Its folder is the same files' (by
// their identity in recipe_hash), so the profiles read now are theirs.
void with_profiles_read_now(nlohmann::json& context, const ComparisonRecipe& recipe);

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

}  // namespace vml::cache_parts
