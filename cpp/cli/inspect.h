// The inspect command: the facts of a video that decide how the app reads
// it, as the app's own checks find them, for a bug report or a program
// making a clip that has them: its codec and format, frame rate,
// interlacing, HDR, whether its packets repeat timestamps
// (gpu_frames.h's timestamps_repeat_early, as scoring asks it) and what
// kind its first keyframes are (keyframe_listing.h).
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

// What the command found of one video: its details, or why it was not read.
struct InspectedVideo {
    std::filesystem::path path;
    std::optional<VideoInfo> info;
    // Whether its packets repeat timestamps (false also where ffprobe could not
    // say); nothing for a raw stream, or a video not read.
    std::optional<bool> repeats_timestamps;
    // Its first keyframes; nothing where none were asked for, or FFmpeg could not list them.
    std::optional<std::vector<ListedKeyframe>> keyframes;
    std::string error;
    std::string error_code;
};

// inspect --json's format.
inline constexpr const char* inspect_format = "inspect-1";

// Whether the video is interlaced, by its field order: true for fields
// ("tt", "bb", "tb", "bt"), false for "progressive", nothing where the
// stream does not say ("unknown", or none).
std::optional<bool> interlaced(const VideoInfo& info);

// Its HDR transfer: "pq" (SMPTE ST 2084, HDR10) or "hlg"; nothing for SDR
// or where the stream does not say.
std::optional<std::string> hdr_transfer(const VideoInfo& info);

// The command's --json document (docs/schemas/inspect.schema.json):
// document_head (inspect-1), then each video's facts, or its error and
// error_code.
nlohmann::ordered_json inspect_json(const std::vector<InspectedVideo>& videos);

// The command's lines for a person: a block for each video; with
// keyframes_asked, a video whose keyframes FFmpeg could not list says so.
std::string inspect_text(const std::vector<InspectedVideo>& videos, bool keyframes_asked);

// Runs the inspect command; returns the exit code: 0 every video read, 1 the
// JSON file not written, 2 a wrong command (FFmpeg cannot be used), 4 a
// video not read (the others are still given).
int inspect(const InspectArguments& arguments, const ChosenSettings& chosen);

}  // namespace vml::cli
