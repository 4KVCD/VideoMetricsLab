#include "vml/geometry.h"

#include <algorithm>
#include <cmath>

#include "vml/frame_range.h"
#include "vml/number_format.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"

namespace vml {

bool durations_match(const VideoInfo& source, const VideoInfo& distorted) {
    const double frame_duration = 1.0 / std::max({source.fps, distorted.fps, 1.0});
    return std::abs(source.length_seconds() - distorted.length_seconds()) <= std::max(0.1, 2 * frame_duration);
}

namespace {

// The nearest even number; an odd whole number lies between two, and nearbyint's half-to-even picks the multiple of 4
// (5 -> 4, 7 -> 8). A saved resolution test records its width alone: its height is worked out with this
// (resample_down_height), and must stay the one it was scored at.
int nearest_even(double value) { return static_cast<int>(std::nearbyint(value / 2)) * 2; }

// Why the two videos' frames cannot be paired by number at one frame rate:
// either rate varies, or the two differ.
std::optional<std::string> frame_rate_problem(const VideoInfo& source, const VideoInfo& distorted) {
    if (source.is_variable_frame_rate() || distorted.is_variable_frame_rate()) {
        return "Variable-frame-rate video is not supported safely yet. Convert both videos "
               "to the same constant frame rate before comparing them.";
    }
    // Half the gap between a whole frame rate and its NTSC counterpart (24
    // and 23.976 are a thousandth apart), so those two are told apart, while
    // the rates two containers give one video (24000/1001 against 2997/125)
    // still match.
    const double fps_tolerance = std::max(0.005, std::max(source.fps, distorted.fps) * 0.0005);
    if (std::abs(source.fps - distorted.fps) > fps_tolerance) {
        return "Frame rates do not match (" + format_fixed(source.fps, 3) + " vs " + format_fixed(distorted.fps, 3) +
               " fps).";
    }
    return std::nullopt;
}

// Why the two videos' frame rates or durations do not allow a comparison of
// `range` (seconds or frames; an end of 0: to the end, where lengths that
// differ without leads are pair_problem's to say).
std::optional<std::string> timeline_problem(const VideoInfo& source, const VideoInfo& distorted,
                                            const ComparedRange& given, const Leads& leads) {
    if (given.end > 0 && given.end <= given.start) {
        return "The range ends before it starts.";
    }
    if ((!given.whole() || leads.any()) && (source.fps <= 0 || distorted.fps <= 0)) {
        return "A range needs the videos' frame rates, which are not known.";  // its seconds count frames
    }
    // Milliseconds as the frames they cover.
    const ComparedRange range = in_frames_at(given, source.fps);
    const long long range_start = range.start;
    const long long range_end = range.end;
    if (given.in_milliseconds() && range_end > 0 && range_end <= range_start) {
        return "The range contains no frame of the videos.";  // shorter than a frame
    }
    if (!range.in_frames() && range_end > 0 &&
        first_frame_of_second(range_start, source.fps) >= first_frame_of_second(range_end, source.fps)) {
        return "The range contains no frame of the videos.";  // below 1 fps, a second may have none
    }
    if (std::optional<std::string> problem = frame_rate_problem(source, distorted)) {
        return problem;
    }
    if (source.duration > 0 && distorted.duration > 0) {
        // Counted in frames, as the run counts them (frame_range.h): a
        // duration ends where the last frame's display does, so 288 frames
        // at 24000/1001 fps last 12.012 s and second 12 has none of them. An
        // end within the shorter video's last, partial second compares to
        // its end (0-13 for a 300-frame encode, 12.5 s), where every route
        // stops: the two videos' frames are paired until either ends.
        // Each from its lead on (frame_range.h): the frames paired. A range
        // counts the reference's frames, where the test video's end is moved
        // by the leads.
        const long long source_frames = source.estimated_frame_count() - leads.source;
        const long long test_frames = distorted.estimated_frame_count() - leads.test;
        if (leads.any() && (source_frames <= 0 || test_frames <= 0)) {
            return "The lead passes the end of one of the videos.";
        }
        const long long shorter_frames =
            leads.pairs_end(source.estimated_frame_count(), distorted.estimated_frame_count());
        // The pairs start at the reference's lead: a range that ends there or before has none.
        if (leads.any() && range_end > 0 &&
            (range.in_frames() ? range_end : first_frame_of_second(range_end, source.fps)) <= leads.source) {
            return "The range contains no frame of the videos.";
        }
        // Where a range may end: a frame, or a second, past the last.
        const long long last_end = range.in_frames() ? shorter_frames : end_second_of(shorter_frames, source.fps);
        if (range_start > 0 && range_start >= last_end) {
            return "The range starts after the end of one of the videos.";
        }
        if (range_end <= 0) {
            // With leads, the frames each has after its lead, to within
            // durations_match's tolerance.
            const double fps = std::max({source.fps, distorted.fps, 1.0});
            if (leads.any() && std::abs(source_frames - test_frames) > std::max(2.0, 0.1 * fps)) {
                return "Durations after the leads do not match (" +
                       format_fixed(static_cast<double>(source_frames) / fps, 3) + " vs " +
                       format_fixed(static_cast<double>(test_frames) / fps, 3) +
                       " seconds). Set a range within both files if comparing only a part they share.";
            }
        } else if (range_end > last_end) {
            return "The range extends beyond the end of one of the videos.";
        }
    }
    return std::nullopt;
}

}  // namespace

std::optional<ComparedRange> lead_common_range(const VideoInfo& source, const VideoInfo& distorted,
                                               const ComparedRange& range, const Leads& leads) {
    if (!leads.any() || !range.whole() || source.duration <= 0 || distorted.duration <= 0) {
        return std::nullopt;
    }
    const long long source_frames = source.estimated_frame_count() - leads.source;
    const long long test_frames = distorted.estimated_frame_count() - leads.test;
    // As pair_problem's tolerance: within it, they are paired to the end.
    const double fps = std::max({source.fps, distorted.fps, 1.0});
    if (source_frames <= 0 || test_frames <= 0 ||
        std::abs(source_frames - test_frames) <= std::max(2.0, 0.1 * fps)) {
        return std::nullopt;
    }
    return ComparedRange{leads.source, leads.source + std::min(source_frames, test_frames), RangeUnit::frames};
}

bool compares_to_the_end(const VideoInfo& source, const VideoInfo& distorted, const ComparedRange& range,
                         const Leads& leads) {
    return range.whole() || lead_common_range(source, distorted, ComparedRange{}, leads) == std::optional(range);
}

std::string codec_label(const std::string& codec) {
    if (codec == "h264") {
        return "H.264";
    }
    if (codec == "mpeg2video") {
        return "MPEG-2";
    }
    if (codec == "mpeg4") {
        return "MPEG-4";
    }
    if (codec == "mjpeg") {
        return "MJPEG";
    }
    return ascii_upper(codec);
}

Size content_size(const VideoInfo& info, const std::optional<CropBox>& crop) {
    return crop ? Size{crop->w, crop->h} : info.frame_size();
}

std::optional<std::string> size_change_scale(const VideoInfo& info, const std::string& scale_algorithm) {
    if (!info.scaled_to) {
        return std::nullopt;
    }
    // In the video's own pixel format: the conversion to the analysis format
    // stays where it is for every video, after the crop. Its colour matrix tag
    // is cleared and its range tag set to the probed one first: where a tag
    // changes partway through (which is what makes FFmpeg rebuild its filters
    // for a video that keeps its size), the scale filter would convert the
    // later frames to the first frames' matrix or levels, and they would no
    // longer be the pictures stored, which the app's decoders give.
    return std::string("setparams=colorspace=unknown:range=") + (info.full_range() ? "pc" : "tv") +
           ",scale=" + std::to_string(info.scaled_to->first) + ":" +
           std::to_string(info.scaled_to->second) +
           ":flags=" + scale_algorithm + ",format=" + info.pix_fmt;
}

std::pair<VideoInfo, std::optional<CropBox>> at_own_size(const VideoInfo& info, const std::optional<CropBox>& crop) {
    VideoInfo own = info;
    own.scaled_to.reset();
    own.keeps_its_size = false;
    if (!info.scaled_to || !crop || info.scaled_to->first <= 0 || info.scaled_to->second <= 0) {
        return {own, crop};
    }
    // Each edge at its place in the video's own pixels, the nearest even one.
    const auto edge = [](int at, int own_length, int scaled_length) {
        return 2 * static_cast<int>(std::lround(static_cast<double>(at) * own_length / scaled_length / 2));
    };
    const auto [scaled_width, scaled_height] = *info.scaled_to;
    const int left = edge(crop->x, info.width, scaled_width);
    const int top = edge(crop->y, info.height, scaled_height);
    const int right = std::min(info.width, edge(crop->x + crop->w, info.width, scaled_width));
    const int bottom = std::min(info.height, edge(crop->y + crop->h, info.height, scaled_height));
    return {own, CropBox{std::max(2, right - left), std::max(2, bottom - top), left, top}};
}

Size compared_dimensions(const VideoInfo& source, const VideoInfo& distorted, ScaleDirection scale_direction,
                         const std::optional<CropBox>& source_crop, const std::optional<CropBox>& distorted_crop) {
    const Size distorted_size = content_size(distorted, distorted_crop);
    const Size source_size = content_size(source, source_crop);
    if (source_size == distorted_size) {
        return distorted_size;
    }
    return scale_direction == ScaleDirection::distorted_to_source ? source_size : distorted_size;
}

Size analysis_dimensions(const VideoInfo& source, const VideoInfo& distorted, const VmafOptions& options,
                         const std::optional<CropBox>& source_crop, const std::optional<CropBox>& distorted_crop) {
    return compared_dimensions(source, distorted, options.scale_direction, source_crop, distorted_crop);
}

int resample_down_height(int width, Size size) {
    return std::max(2, nearest_even(static_cast<double>(width) * size.second / size.first));
}

int resample_smallest_width(Size size) {
    constexpr int smallest_side = 16;
    return std::max(smallest_side, nearest_even(static_cast<double>(smallest_side) * size.first / size.second));
}

int resample_largest_width(Size size) { return (size.first - 1) / 2 * 2; }

Size resample_size_for_width(int width, Size size) {
    // min after max, not std::clamp: the two limits can cross (resample_smallest_width).
    const int at_least_smallest = std::max(nearest_even(width), resample_smallest_width(size));
    const int kept = std::min(at_least_smallest, resample_largest_width(size));
    return {kept, resample_down_height(kept, size)};
}

Size resample_size_for_height(int height, Size size) {
    return resample_size_for_width(nearest_even(static_cast<double>(height) * size.first / size.second), size);
}

std::pair<int, int> sar_fraction(const std::string& sar) {
    if (sar.empty() || sar == "N/A" || sar == "0:1") {
        return {1, 1};
    }
    const std::size_t colon = sar.find(':');
    if (colon == std::string::npos) {
        return {1, 1};
    }
    const std::optional<long long> numerator = python_int(std::string_view(sar).substr(0, colon));
    const std::optional<long long> denominator = python_int(std::string_view(sar).substr(colon + 1));
    if (!numerator || !denominator || *numerator <= 0 || *denominator <= 0) {
        return {1, 1};
    }
    return {static_cast<int>(*numerator), static_cast<int>(*denominator)};
}

double display_aspect_ratio(const VideoInfo& info, const std::optional<CropBox>& crop) {
    const auto [width, height] = content_size(info, crop);
    if (height <= 0) {
        return 0.0;
    }
    const auto [numerator, denominator] = sar_fraction(info.sar);
    // Whole products, then one division: rounded once.
    return static_cast<double>(static_cast<long long>(width) * numerator) /
           static_cast<double>(static_cast<long long>(height) * denominator);
}

std::optional<std::string> shape_problem(const VideoInfo& source, const VideoInfo& distorted,
                                         const std::optional<CropBox>& source_crop,
                                         const std::optional<CropBox>& distorted_crop) {
    const double source_shape = display_aspect_ratio(source, source_crop);
    const double distorted_shape = display_aspect_ratio(distorted, distorted_crop);
    if (source_shape <= 0 || distorted_shape <= 0) {
        return std::nullopt;  // nothing meaningful to compare
    }
    // Wide enough for the rounding even sizes force (1918x1080 against
    // 1920x1080), far tighter than a real mismatch.
    if (std::abs(source_shape - distorted_shape) <= 0.01 * std::max(source_shape, distorted_shape)) {
        return std::nullopt;
    }
    const auto describe = [](const VideoInfo& info, const std::optional<CropBox>& crop, double shape) {
        const std::string size = crop ? std::to_string(crop->w) + "x" + std::to_string(crop->h) + " (cropped)"
                                      : std::to_string(info.frame_size().first) + "x" +
                                            std::to_string(info.frame_size().second);
        return size + ", " + format_fixed(shape, 3) + ":1";
    };
    return "The two videos are different shapes after cropping: reference " +
           describe(source, source_crop, source_shape) + " versus test video " +
           describe(distorted, distorted_crop, distorted_shape) +
           ". Scoring them would stretch one to fit the other and the scores would be meaningless. If one is "
           "letterboxed, set Black-bar handling to \"Auto-detect (recommended)\" so the bars are removed before "
           "comparison.";
}

std::optional<NearMissCrop> near_miss_crop(const VideoInfo& source, const VideoInfo& distorted,
                                           const std::optional<CropBox>& source_crop,
                                           const std::optional<CropBox>& distorted_crop, ScaleDirection direction) {
    if (!source_crop && !distorted_crop) {
        return std::nullopt;  // nothing cut: a real difference in size
    }
    const Size reference = content_size(source, source_crop);
    const Size test = content_size(distorted, distorted_crop);
    const auto within = [](int a, int b) { return std::abs(a - b) <= 0.02 * std::max(a, b); };
    if (reference == test || !within(reference.first, test.first) || !within(reference.second, test.second)) {
        return std::nullopt;
    }
    const bool source_scaled = direction == ScaleDirection::source_to_distorted;
    return NearMissCrop{source_scaled, source_scaled ? reference : test, source_scaled ? test : reference};
}

UnrunSizes unrun_sizes(const VideoInfo& source, const VideoInfo& distorted, const std::optional<CropBox>& source_crop,
                       const std::optional<CropBox>& distorted_crop, bool finds_bars) {
    if (!finds_bars) {
        return shape_problem(source, distorted, source_crop, distorted_crop) ? UnrunSizes::refused
                                                                             : UnrunSizes::scaled;
    }
    // Bars still to be found: the uncropped pictures, as they are now. A few
    // lines apart (near_miss_crop's 2 %), the same shape or not, is as
    // likely a thin bar the run cuts as a scaling.
    const Size reference = content_size(source, std::nullopt);
    const Size test = content_size(distorted, std::nullopt);
    const auto within = [](int a, int b) { return std::abs(a - b) <= 0.02 * std::max(a, b); };
    const bool few_lines = within(reference.first, test.first) && within(reference.second, test.second);
    return few_lines || shape_problem(source, distorted, std::nullopt, std::nullopt) ? UnrunSizes::bars_decide
                                                                                     : UnrunSizes::scaled;
}

std::optional<std::string> untimed_pair_problem(const VideoInfo& source, const VideoInfo& distorted) {
    if (!source.is_raw_stream() && !distorted.is_raw_stream()) {
        return std::nullopt;
    }
    // Only what misplaces a raw stream's frames: a pair of different lengths
    // is shown until the shorter ends, as any other pair is.
    for (const VideoInfo* video : {&source, &distorted}) {
        if (video->frame_rate_unknown()) {
            return frame_rate_unknown_problem(*video);
        }
    }
    return frame_rate_problem(source, distorted);
}

std::optional<PairProblem> pair_problem(const VideoInfo& source, const VideoInfo& distorted, long long range_start,
                                        long long range_end) {
    return pair_problem(source, distorted, ComparedRange{range_start, range_end, RangeUnit::seconds});
}

std::optional<PairProblem> pair_problem(const VideoInfo& source, const VideoInfo& distorted,
                                        const ComparedRange& range, const Leads& leads) {
    if (source.rotation != distorted.rotation) {
        return PairProblem{"The two videos are stored at different rotations: reference " +
                           std::to_string(source.rotation) + " degrees versus test video " +
                           std::to_string(distorted.rotation) +
                           " degrees. Compared as stored, one would be sideways or upside down against the other and "
                           "the scores would be meaningless.",
                           false};
    }
    for (const VideoInfo* video : {&source, &distorted}) {
        if (video->frame_rate_unknown()) {
            return PairProblem{frame_rate_unknown_problem(*video), false};
        }
    }
    if (std::optional<std::string> problem = timeline_problem(source, distorted, range, leads)) {
        return PairProblem{*std::move(problem), false};
    }
    if (range.end <= 0 && !leads.any() && source.duration > 0 && distorted.duration > 0 &&
        !durations_match(source, distorted)) {
        return PairProblem{"Durations do not match (" + format_fixed(source.length_seconds(), 3) + " vs " +
                               format_fixed(distorted.length_seconds(), 3) +
                               " seconds). Set a range within both files if comparing only a part they share.",
                           true};
    }
    return std::nullopt;
}

std::string frame_rate_unknown_problem(const VideoInfo& video) {
    return "The frame rate of " + platform::path_text(video.path.filename()) + " is not known.";
}

}  // namespace vml
