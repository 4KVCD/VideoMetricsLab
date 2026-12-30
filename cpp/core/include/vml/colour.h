// Color metadata resolution for perceptual metrics: H.273 matrix, transfer,
// primaries, and range. Untagged fields are inferred using FFVship's rules.
//
// Both GPU (Vship) and CPU perceptual backends use these resolved values so
// both paths interpret colors identically and produce consistent scores.
#pragma once

#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "vml/video.h"

namespace vml {

// Returns true if a lowercased color range tag specifies full range.
// Untagged videos follow caller-specific defaults (VideoInfo::full_range, video_colour).
inline bool is_full_range_name(std::string_view lowered) {
    return lowered == "pc" || lowered == "jpeg" || lowered == "full";
}

// Thrown when a video carries an unrecognized or unsupported color tag.
class UnsupportedColourError : public std::invalid_argument {
public:
    // `kind` is "matrix", "transfer", "primaries", or "range"; `value` is the raw tag.
    UnsupportedColourError(std::string kind, std::string value);

    const std::string& kind() const { return kind_; }
    const std::string& value() const { return value_; }

private:
    std::string kind_;
    std::string value_;
};

// Returns true if a color tag is absent or carries no information
// (empty, "unknown", "unspecified", or "reserved", case-insensitive).
bool is_untagged_tag(std::string_view value);

// Resolved video color metadata as H.273 codes plus full/limited range.
struct VideoColour {
    int matrix = 1;  // 0 for RGB
    int transfer = 1;
    int primaries = 1;
    bool full_range = false;

    // Returns true if the transfer function is HDR (PQ, ST 428, or HLG).
    bool hdr() const;

    bool operator==(const VideoColour&) const = default;
};

// Resolves a video's color metadata. Untagged values follow FFVship's defaults:
// matrix from height (BT.709 above 650 lines, else BT.470BG), and transfer/primaries
// from the matrix (BT.470BG -> BT.470BG; BT.2020/ICtCp -> PQ + BT.2020; else BT.709).
// Untagged RGB (`rgb`) defaults to full-range sRGB. `full_range_untagged` marks
// pixel formats that imply full range when untagged (yuvj*). Throws
// UnsupportedColourError on unrecognized tags.
VideoColour video_colour(const VideoInfo& info, bool rgb, bool full_range_untagged = false);

// Returns true if an FFmpeg pixel format stores RGB rather than YUV.
bool is_rgb_format(const std::string& pix_fmt);

// Goes before an FFmpeg `scale` that ends in a gray format, so that the picture is the video's own luma. FFmpeg's
// gray counts as BT.601: a video stating another matrix would be converted between the two, which mixes its colours
// into the luma (up to 48 of 255 levels). Empty for RGB, whose luma has to be calculated.
std::string own_luma_filter(const VideoInfo& info);

// Resolves a video's colors, or returns std::nullopt if a tag is unsupported.
std::optional<VideoColour> colour_of(const VideoInfo& info);

// Harmonizes the color matrix across a source/distorted pair: if one video lacks
// a matrix tag it inherits the other's; if neither is tagged, both use the source's
// height-based guess. Without this, an untagged 540p encode of an untagged 720p
// source would be read as BT.470BG vs BT.709 and score badly. Pairs containing an
// RGB video are returned unchanged.
std::pair<VideoInfo, VideoInfo> with_shared_matrix(VideoInfo source, VideoInfo distorted);

// Returns true if with_shared_matrix changes either video's effective matrix.
bool matrix_shared(const VideoInfo& source, const VideoInfo& distorted);

// Returns true if the video specifies either a transfer or primaries tag.
bool has_colour_tags(const VideoInfo& info);

// Copies transfer, primaries, and (if missing) matrix from `from` to `to` when
// only `from` is tagged. Prevents untagged encodes of tagged sources (such as HLG)
// from falling back to the wrong guessed transfer (such as PQ). Returns true if modified.
bool take_colour_tags(VideoInfo& to, const VideoInfo& from);

// Harmonizes color tags across a pair: first lends transfer/primaries/matrix
// via take_colour_tags, then unifies the matrix via with_shared_matrix.
std::pair<VideoInfo, VideoInfo> with_shared_colours(VideoInfo source, VideoInfo distorted);

// Returns true if with_shared_colours changes either video's effective colors
// relative to with_shared_matrix alone (used to detect legacy saved scores).
bool colours_lent(const VideoInfo& source, const VideoInfo& distorted);

// Returns FFmpeg's `setparams colorspace=` name for an H.273 matrix code,
// or std::nullopt if FFmpeg cannot convert with that matrix.
std::optional<std::string_view> ffmpeg_matrix_name(int matrix);

// Returns the HDR family declared by the transfer tag ("HDR10 / PQ" or "HLG"),
// or std::nullopt. Never inferred from bit depth.
std::optional<std::string> hdr_kind(const VideoInfo& info);

}  // namespace vml
