// One frame of a video as a PNG, for Video Compare's still frames (the Python
// app's core/frame_extract.py): cropped and scaled as a metric run would
// compare it, and converted for the display (PreviewColorSettings).
#pragma once

#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "vml/cancel.h"
#include "vml/geometry.h"
#include "vml/options.h"
#include "vml/results.h"
#include "vml/video.h"

namespace vml {

// The two sides of a comparison.
enum class FrameSide { source, distorted };

// How HDR video is converted for the window, which shows 8-bit SDR
// pictures: by the display's own HDR state, always to SDR at 100 nits
// (assuming PQ when the file has no tags), or not at all.
enum class PreviewColorMode { display_aware, hdr_to_sdr, unmanaged };

// The settings' text for a mode ("display_aware", "hdr_to_sdr",
// "unmanaged"), and the mode for a text (Display-aware for any other).
std::string_view preview_color_mode_value(PreviewColorMode mode);
PreviewColorMode preview_color_mode_from(std::string_view value);

// How Video Compare converts HDR frames for the display: the mode, and the
// display's HDR state where Windows says it (nothing where not).
struct PreviewColorSettings {
    PreviewColorMode mode = PreviewColorMode::display_aware;
    std::optional<bool> display_hdr_enabled;
    std::optional<double> display_sdr_white_nits;

    // The SDR white level, in nits, that HDR is mapped to: Windows' SDR
    // content brightness while its HDR is on (Display-aware), within 40 to
    // 1000 nits; otherwise 100.
    double target_nits() const;
    // What the converted picture depends on, for keeping it: the mode,
    // Windows' HDR state and the target, as the Python app's cache_token.
    std::string cache_token() const;
    bool operator==(const PreviewColorSettings&) const = default;
};

// A frame could not be extracted; the message says why.
class FrameExtractError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Everything needed to show one pair of comparable frames: the files, how
// each is cropped, and which is scaled to the other. Not the scores, on
// purpose: frames are worth comparing before anything has been measured.
struct FrameComparison {
    VideoInfo source_info;
    VideoInfo distorted_info;
    std::optional<CropBox> source_crop;
    std::optional<CropBox> distorted_crop;
    ScaleDirection scale_direction = ScaleDirection::source_to_distorted;
    std::string scale_algorithm = std::string(default_scaler);
    std::optional<ResampleTarget> resample_target;
    double fps = 0.0;
    // The frames shown, [0, frame_count) of the reference's (a reference lead's
    // frames included, before the pairs start).
    long long frame_count = 0;
    // Auto black bars are chosen but not yet detected: the frames are shown
    // uncropped, and the window says so.
    bool auto_crop_pending = false;
    // Black bars detected in the source only (CropMode::source_only): the
    // test video's full frame is compared, its own bars not looked for.
    bool test_full_frame = false;
    // Each video's lead (VmafOptions::source_lead_frames, test_lead_frames):
    // frames are the reference's (frame_range.h), its frame N shown with the
    // test video's N - source_lead + distorted_lead (video_frame). Frames
    // asked for (stills, playback, seeks) are the reference's.
    long long source_lead = 0;
    long long distorted_lead = 0;

    // The geometry a finished run used, its videos read as it read them
    // (read_with_shared_colours).
    static FrameComparison from_result(const ComparisonResult& result);
    bool operator==(const FrameComparison&) const = default;
};

// Reads `comparison`'s videos as the metrics read them (with_shared_colours):
// one without colour tags with the other's, both with one colour matrix. Every
// view of the pair (Video Compare's playback and still frames, their export,
// the command line's stills) then shows an untagged PQ encode of a PQ
// source tone-mapped as its source, not as SDR. A video's own tags stay in
// its scores' records.
void read_with_shared_colours(FrameComparison& comparison);

// The size of the pictures the metrics would compare.
Size comparison_dimensions(const FrameComparison& comparison);
// The file decoded for `side`: the source for both sides of a resolution
// test.
const std::filesystem::path& frame_input_path(const FrameComparison& comparison, FrameSide side);
// The details of the video shown on `side`.
const VideoInfo& frame_video_info(const FrameComparison& comparison, FrameSide side);
// How far the frame numbers of the video shown on `side` are from the
// reference's: 0 for the reference (and a resolution test), the leads'
// difference for the test video; and the reference's frame `frame` as that
// video's own number (below 0: before the test video's first frame).
long long side_lead(const FrameComparison& comparison, FrameSide side);
inline long long video_frame(const FrameComparison& comparison, FrameSide side, long long frame) {
    return frame + side_lead(comparison, side);
}

// FFmpeg's input -ss for `frame`, counted from the video's first frame as
// the metrics count it (the file's start can come before it), an eighth of
// a frame early so that seeking lands on the frame and not the next. The
// first frame is at the video's start_offset, or at `first_picture`
// (SeekTiming's) where that is given.
double seek_seconds(const VideoInfo& info, long long frame, double fps,
                    std::optional<double> first_picture = std::nullopt);

// What seeking to a frame of a video needs to know of its packets (seek_timing).
struct SeekTiming {
    // How much earlier than they are shown the video's keyframes are decoded,
    // at most (s): the largest gap between a packet's presentation and
    // decoding times among its first 200 packets. An MP4's or MOV's seek
    // finds keyframes by their decoding time, so -ss can land this much late
    // (seek_point).
    double lead = 0.0;
    // Where FFmpeg puts the video's first decoded picture, in seconds from
    // the file's start as -ss counts them, for a video whose packets have no
    // presentation times (a VC-1 Blu-ray remux in Matroska): FFmpeg stamps
    // each picture with a later packet's decoding time, as the decoder holds
    // one back, so the first is a frame after the start the container states
    // (VideoInfo::start_offset), and a frame sought from that start would
    // come out as the one before. Nothing for a video whose packets have
    // them: its start_offset.
    std::optional<double> first_picture;

    bool operator==(const SeekTiming&) const = default;
};

// The video's SeekTiming, read by `ffmpeg`: its first 200 packets (not
// decoded), and for packets without presentation times its first picture,
// decoded. Kept for each file once found; nothing found (a lead of 0) where
// FFmpeg cannot read them. Throws Cancelled once `cancel` ends it.
SeekTiming seek_timing(const std::string& ffmpeg, const std::filesystem::path& path,
                       const CancelToken& cancel = CancelToken());

// seek_timing's reading of FFmpeg's framecrc `listing` of the packets
// ("#tb 0: N/D", then "0, dts, pts, ..." a packet): the largest pts - dts
// in seconds, from packets that have both, at most 10 s; 0 for none.
double keyframe_lead_from_listing(std::string_view listing);

// Whether that listing has a packet without a presentation time (FFmpeg's
// smallest 64-bit number) but with a decoding time.
bool packets_lack_pts(std::string_view listing);

// The time of the first picture in FFmpeg's framecrc `listing` of decoded
// pictures ("#tb 0: N/D", then "0, dts, pts, ..."), in seconds; nothing
// where it has none with a time.
std::optional<double> first_picture_from_listing(std::string_view listing);

// Where a command starts, to give the frames from `seconds` (seek_seconds)
// on of a video whose keyframes are decoded up to `lead` seconds before they
// are shown (SeekTiming's): the time for -ss, and how long after it the
// frames to give start (a trim filter's start, first in the filters, by the
// frames' times: before a filter that numbers them anew) where -ss must
// seek earlier.
struct SeekPoint {
    double seek = 0.0;
    double skip = 0.0;
};
SeekPoint seek_point(double seconds, double lead);

// The trim filter that drops the frames before `start` (SeekPoint::skip), or
// nothing for none.
std::optional<std::string> trim_filter(const SeekPoint& start);

// The filter that gives a raw stream's frames from number `frame` on. It has no
// timestamps for -ss to seek by: FFmpeg would ignore -ss and start at its first
// frame. So it is decoded from its start, and its frames are counted.
std::string raw_stream_start_filter(long long frame);

// Whether a video's frames are found by counting from its start rather than by a seek and a time: a raw
// stream, or a file whose packets repeat timestamps (gpu_frames.h's timestamps_repeat_early, asked of
// `ffmpeg`), where two pictures on one time would put the wrong one at a frame.
bool counted_from_start(const std::string& ffmpeg, const VideoInfo& info);

// The HDR family a video's transfer tag declares ("HDR10 / PQ", "HLG"), or
// nothing: never guessed from the bit depth.
std::optional<std::string> hdr_kind(const VideoInfo& info);

// Whether scaling `info` (cropped by `crop`) to the output size would change
// its shape: only while its black bars are still to be detected.
bool would_distort(const FrameComparison& comparison, const VideoInfo& info, const std::optional<CropBox>& crop,
                   int output_width, int output_height);

// The filter chain for one side: crop, the metrics' pixel format, scaling,
// square pixels, and the conversion for the display.
std::string frame_filter(const FrameComparison& comparison, FrameSide side, const PreviewColorSettings& colors = {},
                         std::optional<Size> output_size = std::nullopt);

// How a still's PNG is written; the pixels are the same either way: stored
// for the tab's own pictures, written and read sooner (24 MB for 4K), or
// compressed for a file the user keeps (9 MB for 4K, about 80 ms more).
enum class PngEncoding { stored, compressed };

// A still's size: as the metrics compare it (the default: both sides on one
// canvas, to flip between), or each video's own picture, its black bars
// cropped as compared but not scaled to the other's (still_output_size).
enum class StillSize { compared, native };

// The size `side`'s still is made at for `size`: nothing for the compared
// size (frame_filter's own), its own cropped picture's for native.
std::optional<Size> still_output_size(const FrameComparison& comparison, FrameSide side, StillSize size);

// The FFmpeg command that writes frame `frame` of `side` (that video's own
// number: video_frame) as a PNG to its standard output, sought by the video's `timing` (seek_timing). Throws
// FrameExtractError when the video has no usable frame rate, std::invalid_argument for a negative frame.
std::vector<std::string> build_frame_command(const std::string& ffmpeg, const FrameComparison& comparison,
                                             FrameSide side, long long frame,
                                             const PreviewColorSettings& colors = {}, const SeekTiming& timing = {},
                                             PngEncoding png = PngEncoding::stored,
                                             StillSize size = StillSize::compared);

// Whether a still of `info` is made from the app's decoder's pictures
// (grain_feed.h's windows_from_the_app, where the app can decode it here),
// with its grain as it is scored, rather than by FFmpeg from the file.
bool still_from_the_app(const VideoInfo& info);

// What a still of `info`'s film grain depends on, for keeping the still:
// the decoder that makes it and how it is told the grain.
std::string still_grain(const VideoInfo& info);

// The reference's frame `frame` of `side` (the test video's own by the
// leads: video_frame; its first where that is before it) as PNG bytes: from the app's decoder's pictures
// (still_from_the_app), else from FFmpeg's decoding of the file
// (build_frame_command; logged for a codec the app decodes elsewhere).
// Throws FrameExtractError (a missing file, FFmpeg's error, no frame there,
// the app's decoder failing on it, a codec only the app decodes that it
// cannot here), and Cancelled once `cancel` ends it.
std::string extract_frame_png(const std::string& ffmpeg, const FrameComparison& comparison, FrameSide side,
                              long long frame, const CancelToken& cancel, const PreviewColorSettings& colors = {},
                              PngEncoding png = PngEncoding::stored, StillSize size = StillSize::compared);

}  // namespace vml
