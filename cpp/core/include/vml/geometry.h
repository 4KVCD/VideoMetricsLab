// Comparison geometry: post-crop dimensions, common comparison resolution,
// display aspect ratios, and pair compatibility validation.
#pragma once

#include <optional>
#include <string>
#include <utility>

#include "vml/options.h"
#include "vml/video.h"

namespace vml {

using Size = std::pair<int, int>;  // {width, height}

// Active picture dimensions after applying `crop` (or VideoInfo::frame_size if uncropped).
Size content_size(const VideoInfo& info, const std::optional<CropBox>& crop);

// Returns leading FFmpeg scale/setparams filters for videos with mid-stream
// size changes (VideoInfo::scaled_to), normalizing every frame to `scaled_to`
// in its native pixel format and probed range. Returns std::nullopt otherwise.
std::optional<std::string> size_change_scale(const VideoInfo& info, const std::string& scale_algorithm);

// Restores a size-changing video and its crop from `scaled_to` coordinates back
// to its probed native resolution (even-aligned) for viewers. No-op otherwise.
std::pair<VideoInfo, std::optional<CropBox>> at_own_size(const VideoInfo& info, const std::optional<CropBox>& crop);

// Target resolution at which metrics compare the pair after cropping and
// applying `scale_direction`.
Size compared_dimensions(const VideoInfo& source, const VideoInfo& distorted, ScaleDirection scale_direction,
                         const std::optional<CropBox>& source_crop = std::nullopt,
                         const std::optional<CropBox>& distorted_crop = std::nullopt);

// Convenience wrapper around compared_dimensions() using VmafOptions.
Size analysis_dimensions(const VideoInfo& source, const VideoInfo& distorted, const VmafOptions& options,
                         const std::optional<CropBox>& source_crop = std::nullopt,
                         const std::optional<CropBox>& distorted_crop = std::nullopt);

// Comparison resolution for a resolution test (the cropped source size, since
// the downscaled copy is upscaled back before scoring).
inline Size resample_analysis_dimensions(const VideoInfo& source, const std::optional<CropBox>& source_crop) {
    return content_size(source, source_crop);
}

// Returns true if either dimension is odd (incompatible with 4:2:0 chroma subsampling).
inline bool is_odd_size(int width, int height) { return (width & 1) != 0 || (height & 1) != 0; }

// Even height preserving `size`'s aspect ratio for a resolution test downscaled to `width`.
int resample_down_height(int width, Size size);
// Error shown when a resolution test target is not smaller than the cropped source.
inline constexpr const char* resample_not_smaller =
    "The chosen size is not smaller than the video without its black bars.";
// Intermediate downscale dimensions for a resolution test of `source` at `width`.
inline Size resample_via_size(const VideoInfo& source, const std::optional<CropBox>& crop, int width) {
    return {width, resample_down_height(width, resample_analysis_dimensions(source, crop))};
}
// Valid even target width bounds for a resolution test (below source width,
// both sides >= ~16 px; smallest > largest if the source is too small/extreme).
int resample_smallest_width(Size size);
int resample_largest_width(Size size);
// Snaps a user-entered target width or height to a valid even aspect-preserving
// resolution-test size (resulting height may differ by ~2 px to stay even).
Size resample_size_for_width(int width, Size size);
Size resample_size_for_height(int height, Size size);

// Parses a sample aspect ratio string (e.g., "4:3") into {num, den}; defaults to {1, 1}.
std::pair<int, int> sar_fraction(const std::string& sar);

// Display aspect ratio of `info` after applying `crop` and SAR.
double display_aspect_ratio(const VideoInfo& info, const std::optional<CropBox>& crop = std::nullopt);

// Returns an error message if post-crop display aspect ratios diverge enough
// that scaling would visibly stretch the picture, or std::nullopt if compatible.
std::optional<std::string> shape_problem(const VideoInfo& source, const VideoInfo& distorted,
                                         const std::optional<CropBox>& source_crop,
                                         const std::optional<CropBox>& distorted_crop);

// Describes a small (<2%) post-crop resize likely caused by cropping bars a few
// lines differently between source and encode (which shifts lines and degrades scores).
struct NearMissCrop {
    bool source_scaled = true;  // true if source is scaled to test, false if test to source
    Size scaled;                // cropped size of the scaled video
    Size target;                // target size it is scaled to
};

// Detects a NearMissCrop when at least one side is cropped and residual scaling
// is under 2% in both dimensions (within shape_problem's 1% DAR tolerance).
std::optional<NearMissCrop> near_miss_crop(const VideoInfo& source, const VideoInfo& distorted,
                                           const std::optional<CropBox>& source_crop,
                                           const std::optional<CropBox>& distorted_crop, ScaleDirection direction);

// Pre-run classification of mismatched video sizes:
// - scaled: matching DAR (within 1%) and more than a few lines apart (true resize).
// - bars_decide: black-bar detection is enabled and sizes differ in shape or by <2%.
// - refused: mismatched DAR with no black-bar detection to resolve it.
enum class UnrunSizes { scaled, bars_decide, refused };
UnrunSizes unrun_sizes(const VideoInfo& source, const VideoInfo& distorted, const std::optional<CropBox>& source_crop,
                       const std::optional<CropBox>& distorted_crop, bool finds_bars);

// Reason a video pair cannot be compared. `lengths_alone` is true when only
// duration differs, meaning content alignment (alignment.h) may resolve it.
struct PairProblem {
    std::string text;
    bool lengths_alone = false;
};

// Validates whether `source` and `distorted` can be compared over [range_start,
// range_end) seconds (0 = EOF), returning a PairProblem or std::nullopt.
std::optional<PairProblem> pair_problem(const VideoInfo& source, const VideoInfo& distorted, long long range_start,
                                        long long range_end);
// Overload validating a ComparedRange with per-video `leads`.
std::optional<PairProblem> pair_problem(const VideoInfo& source, const VideoInfo& distorted,
                                        const ComparedRange& range, const Leads& leads = {});

// When `leads` are set with no explicit range and post-lead durations differ,
// returns the overlapping frame range both videos cover; otherwise std::nullopt.
std::optional<ComparedRange> lead_common_range(const VideoInfo& source, const VideoInfo& distorted,
                                               const ComparedRange& range, const Leads& leads);

// Returns true if `range` + `leads` compares the pair all the way to their ends.
bool compares_to_the_end(const VideoInfo& source, const VideoInfo& distorted, const ComparedRange& range,
                         const Leads& leads);

// Returns true if both videos' lengths match within 0.1 s or 2 frames
// (measured from each video's first frame via VideoInfo::length_seconds).
bool durations_match(const VideoInfo& source, const VideoInfo& distorted);

// Formats the error message for a video with an unknown frame rate.
std::string frame_rate_unknown_problem(const VideoInfo& video);

// Video Compare pre-check: rejects raw streams with unknown, VFR, or mismatched
// frame rates (since raw frames are indexed by fps), while allowing other mismatches.
std::optional<std::string> untimed_pair_problem(const VideoInfo& source, const VideoInfo& distorted);

// Human-readable codec label for messages (e.g., "H.264", "HEVC", "MPEG-2").
std::string codec_label(const std::string& codec);

}  // namespace vml
