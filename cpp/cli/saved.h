// The `saved` (list/show/delete/rebuild/relocate/audit cached comparisons) and
// `report` (format `.metrics.json` run files) subcommands. Produces the same
// tables, JSON, CSVs, weak segments, and worst-frame reports as `compare`.
#pragma once

#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "arguments.h"
#include "vml/saved_relocation.h"
#include "vml/saved_results.h"
#include "vml/settings.h"

namespace vml::cli {

// JSON format version tags for `saved list` and `saved relocate`.
inline constexpr const char* saved_list_format = "saved-list-1";
inline constexpr const char* saved_relocate_format = "saved-relocate-1";

// Returns a saved comparison's 64-hex-digit cache folder ID.
std::string saved_id(const SavedComparison& comparison);

// Resolves `item` against `saved`: matches by hex ID prefix (>= `min_prefix`
// chars) or, unless `ids_only` is true (`delete`), by test video path.
// Throws UsageError if `item` is neither a valid ID prefix nor a file path.
std::vector<const SavedComparison*> saved_named(const std::vector<SavedComparison>& saved, const std::string& item,
                                                std::size_t min_prefix, bool ids_only = false);

// Formats `saved list` output as text or JSON (docs/schemas/saved-list.schema.json), newest first.
std::string saved_list_text(const std::vector<const SavedComparison*>& saved);
nlohmann::ordered_json saved_list_json(const std::vector<const SavedComparison*>& saved);

// Builds `saved relocate --json` output (docs/schemas/saved-relocate.schema.json)
// pairing each planned relocation with its execution result.
nlohmann::ordered_json saved_relocate_json(const std::filesystem::path& from, const std::filesystem::path& to,
                                           bool dry_run, const std::vector<PlannedRelocation>& plan,
                                           const std::vector<RelocationResult>& results);

// Populates `output` from saved weak-segment settings/profiles/presets for
// `saved show` and `report`, emitting notes via `message` for skipped conditions.
// Throws UsageError if a named preset is unknown or leaves no applicable conditions.
void take_saved_segments_of_scores(OutputArguments& output, const Settings& settings,
                                   const std::vector<std::string>& asked,
                                   const std::function<void(const std::string&)>& message);

// Loads a ComparisonResult from a `.metrics.json` file or a cached ID prefix
// (>= 6 hex digits), stripping hidden plane metrics per `settings`.
// Throws std::runtime_error if not found or ambiguous.
ComparisonResult read_comparison(const std::string& item, const std::filesystem::path& folder,
                                 const Settings& settings);

// Runs `saved`; returns 0 on success, 1 on write/read/delete failure, 2 on
// usage error, or 4 if an item matches no saved comparison.
int saved(const SavedArguments& arguments, const Settings& settings);

// Runs `report` on `.metrics.json` files; returns 0 on success, 1 on write
// failure, or 4 if any run file cannot be read (readable ones still report).
int report(const SavedArguments& arguments, const Settings& settings);

// Checks for output-vs-input or output-vs-output path collisions across
// `saved`, `report`, and `diff` options (`--json`, `--segments-report`, `--csv`).
std::optional<std::string> saved_outputs_refusal(const SavedArguments& arguments);

}  // namespace vml::cli
