// The geometry of a comparison: the picture each video gives once its crop
// is applied, the size the two are compared at, their shapes on screen, and
// whether two videos can be compared at all. A port of
// vmaf_app/core/geometry.py.
#pragma once

#include <optional>
#include <string>
#include <utility>

#include "vml/options.h"
#include "vml/video.h"

namespace vml {

using Size = std::pair<int, int>;  // width, height

// The size of the picture that reaches the comparison: the crop's, or the
// whole video's (its frames' size, VideoInfo::frame_size).
Size content_size(const VideoInfo& info, const std::optional<CropBox>& crop);

// For a video whose size changes partway through (VideoInfo::scaled_to), the
// filters that come first in its chain, before its crop: every frame scaled
// to that size with `scale_algorithm`, in its own pixel format, its colour
// matrix tag cleared and its range tag set to its probed range (so the later
// frames of a video whose tags change stay as stored). Nothing for any other
// video.
std::optional<std::string> size_change_scale(const VideoInfo& info, const std::string& scale_algorithm);

// A video whose size changes as the viewers show it, at its own (probed)
// size, as decoded, and its crop, made in the pixels it was scored at
// (scaled_to), brought back to that size on even samples. Any other video
// and crop as they are.
std::pair<VideoInfo, std::optional<CropBox>> at_own_size(const VideoInfo& info, const std::optional<CropBox>& crop);

// The size frames are compared at: one video is scaled to the other's size
// (which one, by `scale_direction`) after their crops.
Size compared_dimensions(const VideoInfo& source, const VideoInfo& distorted, ScaleDirection scale_direction,
                         const std::optional<CropBox>& source_crop = std::nullopt,
                         const std::optional<CropBox>& distorted_crop = std::nullopt);

// compared_dimensions for a comparison's options.
Size analysis_dimensions(const VideoInfo& source, const VideoInfo& distorted, const VmafOptions& options,
                         const std::optional<CropBox>& source_crop = std::nullopt,
                         const std::optional<CropBox>& distorted_crop = std::nullopt);

// The size a resolution test compares at: the source's own (cropped) size,
// as the downscale is undone before the comparison.
inline Size resample_analysis_dimensions(const VideoInfo& source, const std::optional<CropBox>& source_crop) {
    return content_size(source, source_crop);
}

// Whether a picture has an odd width or height, which 4:2:0 cannot halve.
inline bool is_odd_size(int width, int height) { return (width & 1) != 0 || (height & 1) != 0; }

// The height a resolution test scales a picture of `size` down to, `width`
// wide: even, and the picture's own shape.
int resample_down_height(int width, Size size);
// Why a resolution test's size cannot be used: a size chosen against the whole
// frame may be no smaller once the bars are cut, and the test would scale the
// picture up or not at all.
inline constexpr const char* resample_not_smaller =
    "The chosen size is not smaller than the video without its black bars.";
// The size a resolution test first scales `source` down to, `width` wide.
inline Size resample_via_size(const VideoInfo& source, const std::optional<CropBox>& crop, int width) {
    return {width, resample_down_height(width, resample_analysis_dimensions(source, crop))};
}
// The widths a resolution test may have on a reference of `size`: below its
// own width, and neither side under about 16 pixels. The smallest is above
// the largest on a reference too small or too flat for any.
int resample_smallest_width(Size size);
int resample_largest_width(Size size);
// The size a resolution test has on the whole picture, from a width or a
// height typed: even, within those widths, the picture's own shape. So the
// height may not be the one typed, by 2 or so.
Size resample_size_for_width(int width, Size size);
Size resample_size_for_height(int height, Size size);

// A sample aspect ratio ("4:3") as a fraction; an unknown or unset one means
// square pixels.
std::pair<int, int> sar_fraction(const std::string& sar);

// The shape of the picture as displayed, after cropping.
double display_aspect_ratio(const VideoInfo& info, const std::optional<CropBox>& crop = std::nullopt);

// Why two videos cannot be compared because their pictures are different
// shapes after cropping, or nothing: scaling one to the other would stretch
// it, and the score would look like any other while meaning nothing. Every
// metric refuses such a pair.
std::optional<std::string> shape_problem(const VideoInfo& source, const VideoInfo& distorted,
                                         const std::optional<CropBox>& source_crop,
                                         const std::optional<CropBox>& distorted_crop);

// One video's picture scaled to the other's by a few lines: the same picture
// cropped a few lines apart, as when an encode was cropped otherwise than its
// source's bars were found. The scaling moves every line and lowers every
// score.
struct NearMissCrop {
    bool source_scaled = true;  // the source's picture scaled to the test video's, or the other way
    Size scaled;                // the scaled picture's size, cropped
    Size target;                // the size it is scaled to
};

// A NearMissCrop where a comparison cut black bars (a crop on either side)
// and still scales, by under 2 % in each dimension (the shapes then match
// within shape_problem's 1 %); none otherwise.
std::optional<NearMissCrop> near_miss_crop(const VideoInfo& source, const VideoInfo& distorted,
                                           const std::optional<CropBox>& source_crop,
                                           const std::optional<CropBox>& distorted_crop, ScaleDirection direction);

// What a comparison not yet run does with two videos of different sizes,
// as far as can be told before it runs. `finds_bars`: it looks for black
// bars (Auto, Source only), whose crops only the run knows; otherwise
// `source_crop` and `distorted_crop` are what it cuts (Manual's, or none).
// - scaled: their pictures are the same shape as displayed (shape_problem's
//   1 %) and more than a few lines apart, so one is scaled to the other: a
//   real resize, as of an anamorphic 1440x1080 (4:3 pixels) against a
//   1920x1080, though their heights match.
// - bars_decide: with bars to find, different shapes, or a few lines apart
//   (near_miss_crop's 2 %), which may be one picture once the bars are cut:
//   a letterboxed 1920x1080 and a 1918x958 encode cropped of its bars,
//   whose sizes differ both ways. The run's crops decide it.
// - refused: different shapes with no bars to find: the run refuses them.
enum class UnrunSizes { scaled, bars_decide, refused };
UnrunSizes unrun_sizes(const VideoInfo& source, const VideoInfo& distorted, const std::optional<CropBox>& source_crop,
                       const std::optional<CropBox>& distorted_crop, bool finds_bars);

// Why two videos cannot be compared over seconds [range_start, range_end)
// (range_end 0: to the end; their timelines do not match there), or nothing.
std::optional<std::string> pair_problem(const VideoInfo& source, const VideoInfo& distorted, long long range_start,
                                        long long range_end);
// The same for a range of seconds or of frames.
std::optional<std::string> pair_problem(const VideoInfo& source, const VideoInfo& distorted,
                                        const ComparedRange& range);
// The same with each video's lead (VmafOptions::source_lead_frames,
// test_lead_frames): the frames after the leads, paired from there, must
// hold the range, and for no range end last as long (durations_match's
// tolerance, in frames).
std::optional<std::string> pair_problem(const VideoInfo& source, const VideoInfo& distorted,
                                        const ComparedRange& range, long long source_lead, long long test_lead);

// With leads and no range: the frames both videos have after their leads, as a range of the reference's frames
// (frame_range.h), where what each has left differs (a sample cut from the reference, its lead given by
// hand). Nothing without leads, with a range, or where what is left lasts as long: those are paired to the end.
std::optional<ComparedRange> lead_common_range(const VideoInfo& source, const VideoInfo& distorted,
                                               const ComparedRange& range, long long source_lead,
                                               long long test_lead);

// Whether `range` with each video's lead compares the two to their ends: no
// range, or with leads only the range lead_common_range gives them (the
// frames both have after their leads, by their lengths).
bool compares_to_the_end(const VideoInfo& source, const VideoInfo& distorted, const ComparedRange& range,
                         long long source_lead, long long test_lead);

// Whether two videos last as long, to within a tenth of a second or two
// frames: compared to their end, neither has frames the other lacks. A run
// over the whole videos (no range end) needs it. Each from its first frame
// (VideoInfo::length_seconds), as their frames are paired: a cut whose first
// frame comes at 0.167 s lasts as long as its re-encode starting at 0.
bool durations_match(const VideoInfo& source, const VideoInfo& distorted);

// What is wrong with a video whose frame rate is not known
// (VideoInfo::frame_rate_unknown).
std::string frame_rate_unknown_problem(const VideoInfo& video);

// Video Compare's check: a raw stream whose frame rate is not known, or
// disagrees with the other video's (or either rate varies), is refused, as
// pair_problem refuses it. Video Compare shows other mismatched pairs anyway
// (different lengths too, raw streams' included), but it places a raw
// stream's frames by that rate, so it would show the wrong frame.
std::optional<std::string> untimed_pair_problem(const VideoInfo& source, const VideoInfo& distorted);

// A raw stream's codec as messages name it: "H.264", "HEVC", "MPEG-2"...
std::string codec_label(const std::string& codec);

}  // namespace vml
