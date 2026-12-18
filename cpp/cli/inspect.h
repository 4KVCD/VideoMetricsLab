// The `inspect` subcommand: reports how VML reads each video (codec, pixel
// format, frame rate, interlacing, HDR transfer, early repeated timestamps via
// timestamps_repeat_early, and initial keyframes via keyframe_listing.h).
#pragma once

#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "arguments.h"
#include "common.h"
#include "vml/keyframe_listing.h"
#include "vml/video.h"

namespace vml::cli {

// Inspection results for one video, or the error if probing failed.
struct InspectedVideo {
    std::filesystem::path path;
    std::optional<VideoInfo> info;
    // True if packets repeat timestamps early (false if clean or ffprobe could not check;
    // unset for raw streams or unreadable videos).
    std::optional<bool> repeats_timestamps;
    // Initial keyframes listed by FFmpeg (unset if --keyframes 0 or listing failed).
    std::optional<std::vector<ListedKeyframe>> keyframes;
    std::string error;
    std::string error_code;
};

// JSON format version tag for `inspect --json`.
inline constexpr const char* inspect_format = "inspect-1";

// Infers interlacing from field_order: true for "tt"/"bb"/"tb"/"bt", false for
// "progressive", or std::nullopt if unknown/unset.
std::optional<bool> interlaced(const VideoInfo& info);

// Returns "pq" (SMPTE ST 2084 / HDR10) or "hlg", or std::nullopt for SDR/unknown.
std::optional<std::string> hdr_transfer(const VideoInfo& info);

// Builds the `inspect --json` document (docs/schemas/inspect.schema.json).
nlohmann::ordered_json inspect_json(const std::vector<InspectedVideo>& videos);

// Formats human-readable inspection blocks; notes missing keyframe listings when `keyframes_asked` is true.
std::string inspect_text(const std::vector<InspectedVideo>& videos, bool keyframes_asked);

// Runs `inspect`; returns 0 if all videos were read, 1 on JSON write failure,
// 2 on usage/FFmpeg error, or 4 if any video could not be read.
int inspect(const InspectArguments& arguments, const ChosenSettings& chosen);

}  // namespace vml::cli
