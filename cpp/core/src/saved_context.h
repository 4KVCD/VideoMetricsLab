// Helpers for reading and writing a saved comparison's context.json. Private to vml_core.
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

// Reads and parses a JSON file; returns nullopt if missing or invalid JSON.
std::optional<nlohmann::json> read_json(const std::filesystem::path& path);
// Same as above, setting `unread` to true if the file exists (or cannot be stat'd)
// but could not be opened (e.g. locked by antivirus/backup) so callers can retry later.
std::optional<nlohmann::json> read_json(const std::filesystem::path& path, bool& unread);

// Safely looks up `name` on `object`; returns a static null JSON if `object` is not an
// object or lacks the key (never throws on malformed or hand-edited files).
const nlohmann::json& field_of(const nlohmann::json& object, const char* name);

// Durably writes `bytes` to `path` via write_file_durably() so crashes never leave partial files.
void write_atomically(const std::filesystem::path& path, const std::string& bytes);

// Serializes a comparison's context.json (paths, crops, video info, models, and recipe).
nlohmann::json context_json(const ComparisonResult& result, const std::string& label, const ComparisonRecipe& recipe);

// Reads ScaleDirection from context["scale_direction"], falling back to recipe["scale_direction"],
// or `unsaved` if neither key exists (legacy saves). Throws std::invalid_argument if present but invalid.
ScaleDirection saved_scale_direction(const nlohmann::json& context, std::optional<ScaleDirection> unsaved);

// Extracts PairFacts (color metadata, decoding marks, resolution-test flag) from context.json.
// Call with_profiles_read_now() first during lookups so pre-v2.3 H.264 entries don't lack profiles.
PairFacts pair_facts(const nlohmann::json& context);

// Computes the compared frame dimensions from context.json.
std::optional<Size> compared_size(const nlohmann::json& context);

// Backfills missing video profiles in pre-v2.3 context.json (in memory only) from `recipe`
// so H.264 entries aren't treated as potentially lossless 4:4:4 by decoding_marks().
void with_profiles_read_now(nlohmann::json& context, const ComparisonRecipe& recipe);

// Parses context.json's "frames_short" object. Discards cached frame counts from older
// counts_rule versions unless both `source` and `test` are MP4/MOV files.
std::optional<FramesShort> frames_short_from_json(const nlohmann::json& saved, const std::filesystem::path& source,
                                                  const std::filesystem::path& test);

// Schema version for context.json's frames_short.counts_rule.
// Version 3: counts AVI packets directly, ignores missing-PTS packets only in MKV when
// DTS is also absent, and rejects zero counts.
inline constexpr int frame_counts_rule_version = 3;

}  // namespace vml::cache_parts
