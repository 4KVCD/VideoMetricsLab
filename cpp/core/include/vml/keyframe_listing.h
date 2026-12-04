// A video's first keyframes and what kind each is (gpu_frames.h's
// keyframe_kind), for vml-cli inspect: whether a file opens with IDR
// pictures, clean random access pictures (an open GOP) or a Blu-ray's
// recovery points tells how the app can seek in it.
//
// FFmpeg copies the keyframes of the video the app reads (V:0, past cover
// art), and only them (the noise filter's drop=not(key)): their bytes to its
// standard output in Annex B form, for H.264, HEVC and VVC alone, and each
// one's timestamp and size to a framecrc listing. No picture is decoded, and
// a file whose packets repeat timestamps is read like any other.
#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace vml {

struct ListedKeyframe {
    // Its presentation time in seconds on the file's own timeline, as
    // ffprobe's pts_time, or its decoding time where it has none; none where
    // it has neither.
    std::optional<double> time;
    std::string kind;  // keyframe_kind's word
};

// The keyframes FFmpeg's framecrc `listing` and the packets' bytes
// (`packets`, one after another) describe, each with its kind for `codec`
// (FFmpeg's name). Nothing where the listing's sizes do not account for the
// bytes exactly. For a codec without NAL units (keyframe_kind's "keyframe")
// the bytes are not read: FFmpeg's listing alone.
std::optional<std::vector<ListedKeyframe>> keyframes_from_listing(std::string_view listing, std::string_view packets,
                                                                  std::string_view codec);

// The first `count` keyframes of `video`'s first video stream, read with
// `ffmpeg`. Nothing where FFmpeg cannot read them (within a minute).
std::optional<std::vector<ListedKeyframe>> first_keyframes(const std::string& ffmpeg, const std::filesystem::path& video,
                                                           std::string_view codec, int count);

}  // namespace vml
