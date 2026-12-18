// CLI formatting and export for `--worst` dips and `--segments` weak segments (issue #24).
#pragma once

#include <cstddef>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "arguments.h"
#include "report.h"
#include "test_video.h"
#include "vml/settings.h"
#include "vml/weak_frames.h"

namespace vml::cli {

// Builds SegmentRules from `--segments` and related OutputArguments flags.
SegmentRules segment_rules(const OutputArguments& arguments);

// Returns the saved-segments source string ("saved", "profile:NAME", or "preset:KEY").
std::string segments_source(const OutputArguments& arguments);

// Resolves `--segments saved`, `profile:NAME`, or `preset:KEY` from `settings`
// into `arguments`, keeping only conditions targeting metrics in `asked` and
// merging any explicit CLI conditions on top. Returns names of skipped
// conditions on uncompared metrics. For profiles (not presets) with no matching
// conditions, falls back to starting_condition_for() (stored in `fallback` if
// non-null). Throws std::invalid_argument if a preset has no matching conditions.
std::vector<std::string> take_saved_segments(OutputArguments& arguments, const Settings& settings,
                                             const std::vector<std::string>& asked,
                                             std::optional<WeakCondition>* fallback = nullptr);

// Formats the explanatory note when take_saved_segments() falls back to `condition`.
std::string starting_condition_note(const OutputArguments& arguments, const WeakCondition& condition);

// Returns an error message if any `--segments` condition references a metric not in `asked`.
std::optional<std::string> segments_refusal(const std::vector<WeakCondition>& conditions,
                                            const std::vector<std::string>& asked);

// Formats per-video tables of the `count` worst dips per metric.
std::string worst_text(const std::vector<TestVideo>& videos, std::size_t count);

// Formats per-video weak-segment tables (up to `shown` rows each, plus overflow count).
std::string segments_text(const std::vector<TestVideo>& videos, const SegmentRules& rules, std::size_t shown);

// Attaches per-video weak-segment JSON arrays to `document["videos"]` (no-op if `rules` has no conditions).
void add_segments_json(nlohmann::ordered_json& document, const std::vector<TestVideo>& videos,
                       const SegmentRules& rules);

// Writes a combined weak-segments report (JSON, or CSV if `file` ends in `.csv`)
// across all (TestVideo, reference) pairs. Returns false on write failure.
bool write_segments_report(const std::vector<std::pair<const TestVideo*, std::filesystem::path>>& videos,
                           const SegmentRules& rules, const std::filesystem::path& file, const std::string& whose,
                           const Reporter& reporter);

// Writes per-video `<video>.<metrics>.segments.json` and `.csv` files into
// `folder`, recording written paths in `video.segment_files`. Returns false on failure.
bool write_segment_files(std::vector<TestVideo>& videos, const SegmentRules& rules,
                         const std::filesystem::path& folder, const Reporter& reporter);

}  // namespace vml::cli
