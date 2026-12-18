// Built-in weak-segment presets for different content types (used as starting
// points for user profiles in segment_profiles.h and via CLI `--segments preset:KEY`).
#pragma once

#include <string_view>
#include <vector>

#include "vml/weak_frames.h"

namespace vml {

struct SegmentPreset {
    std::string_view key;    // CLI identifier (e.g. "animation")
    const char* name;        // English display name (translated in GUI)
    const char* about;       // description of target content (translated in GUI)
    SegmentRules rules;
};

// All built-in presets in display order (animation, CGI, grain-free digital,
// grainy film, HDR, low-bitrate preview).
const std::vector<SegmentPreset>& segment_presets();

// Looks up a preset by key or English name (case-insensitive), or nullptr if not found.
const SegmentPreset* segment_preset(std::string_view name);

}  // namespace vml
