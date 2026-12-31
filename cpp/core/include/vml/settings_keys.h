// Settings change-detection helpers and grouped settings.json key lists.
#pragma once

#include <array>
#include <set>
#include <span>
#include <string>
#include <string_view>

namespace vml {

struct Settings;

// Returns settings.json keys whose serialized values differ between `before` and `after`.
std::set<std::string> changed_settings(const Settings& before, const Settings& after);
// True if `changed` contains any key in `keys`.
bool changed_any(const std::set<std::string>& changed, std::span<const std::string_view> keys);

// Grouped settings.json keys used to trigger UI refreshes when any member changes.
inline constexpr std::array<std::string_view, 6> weak_segment_keys{
    "weak_segment_conditions",   "weak_segments_all",     "weak_segment_min_frames",
    "weak_segment_merge_frames", "weak_segment_profiles", "weak_segment_profile"};
inline constexpr std::array<std::string_view, 3> graph_readout_keys{"graph_readout", "graph_readout_corner",
                                                                    "graph_readout_flip"};
inline constexpr std::array<std::string_view, 2> graph_line_keys{"graph_palette", "graph_line_width"};
inline constexpr std::array<std::string_view, 2> readout_text_keys{"readout_text", "readout_text_custom"};
inline constexpr std::array<std::string_view, 3> video_name_keys{"video_names", "video_name_start", "video_name_end"};
inline constexpr std::array<std::string_view, 4> saved_score_keys{"saved_score_versions", "saved_score_pick",
                                                                  "saved_score_device", "saved_score_engine"};
inline constexpr std::array<std::string_view, 4> export_choice_keys{"export_dir", "export_items", "export_formats",
                                                                    "export_zip"};
inline constexpr std::array<std::string_view, 2> cvvdp_preset_keys{"cvvdp_presets", "cvvdp_default_preset"};
// Key prefix for per-metric default toggle settings (e.g. "default_compute_vmaf").
inline constexpr std::string_view default_compute_prefix = "default_compute_";

}  // namespace vml
