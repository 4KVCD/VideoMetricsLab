// Detecting black bars (letterbox and pillarbox) as HandBrake does (libhb/scan.c, black_bars_rule.h): ten previews
// across the video, each judged on one picture, line by line: a line is a bar's when it is dark and even (not a bright
// detail in black, as a packed alpha matte is), and the median of each edge's bars wins. A video's previews are the
// keyframes before them, several decoded at once in this process whatever the codec, each by the decoder the app scores
// it with (VVC by VVdeC, AV2 by splot); the two videos of a comparison are detected at the same time. The answer for a
// file is kept, in this process and between sessions (black_bars.json beside the saved scores), and so is where a
// pair's test picture sits when pictures of both had to say (crops_placed). The previews of a VVC
// or AV2 video that its keyframes cannot give are sampled from its decoder's pictures (samples_through_the_app).
#pragma once

#include <chrono>
#include <filesystem>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "vml/black_bars_rule.h"
#include "vml/cancel.h"
#include "vml/picture_placement.h"
#include "vml/video.h"

namespace vml {

// Black bars could not be detected; the message says why.
class CropDetectError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Keeps the answers between sessions in `store` (a folder can move, so it is
// asked for each time); nothing keeps them only in this process. With
// `writes` false, the store's answers are read but nothing is written to it
// (the command line's --no-save).
void set_crop_store(std::function<std::filesystem::path()> store, bool writes = true);

// The store's file, kept with the saved scores.
inline constexpr std::string_view black_bars_file = "black_bars.json";

// Forgets the answers this process holds, and reads the store again when
// next asked: clearing the saved results, which deletes the store too, then
// starts afresh.
void forget_crop_answers();

// Forgets the answer kept for one video, in the store too: a run that found
// it from the GPU's pictures while the GPU's video decoding was found wrong
// (gpu_decoding_distrusted) finds it again on the CPU.
void forget_crop_answer(const VideoInfo& info);

// A video's black-bar answer as the store keeps it.
struct CropAnswer {
    CropBox box;
    // What it was decided from (handbrake_box); none for an answer an older
    // version kept.
    std::optional<BarFindings> findings;
    std::string found_utc;  // when it was found (utc_text); "" for an older answer
    double seconds = 0.0;   // how long finding it took
};

// The answer kept for `info` now, or nothing: the one this process holds,
// else the store's, read again (a run's process of its own may have found
// it). The results file says what a run's black bars were decided from.
std::optional<CropAnswer> kept_crop_answer(const VideoInfo& info);

// The box that cuts the video's black bars. `hwaccel` is the decoder the
// run will use for this video (only how fast the answer comes depends on
// it). A video whose size changes (VideoInfo::scaled_to) is sampled scaled
// with `scale_algorithm`, as the run scales it, and its box is not kept.
// Throws CropDetectError when it cannot be found, Cancelled, and
// VideoSizeChanged (size_changes.h) when FFmpeg rebuilt its filters partway
// through a sample.
CropBox detect_crop(const std::string& ffmpeg, const VideoInfo& info, const CancelToken& cancel,
                    const std::optional<std::string>& hwaccel, const std::string& scale_algorithm);

// Whether a video's black bars are sampled from the pictures the app's own
// decoder makes (its keyframes decoded in this process, else its frames fed
// to FFmpeg: grain_feed.h), never from FFmpeg's decoder of its codec: a codec
// app_decoders.h lists (FFmpeg's vvc fails on VVenC's --fga 3 encodes at 10
// bits, so their bars were not found). Not a raw stream (sampled from bytes,
// not seeked to). A preview the app cannot feed is sampled by FFmpeg where
// FFmpeg decodes the codec, and fails where it does not.
bool samples_through_the_app(const VideoInfo& info);

// How far a black-bar detection of a file in this process has got: its
// previews decoded (or failed) of all, and when it began, once a decoder
// was free for it (decoder slots are shared by the app's detections).
struct DetectionProgress {
    int done = 0;
    int total = 0;
    std::chrono::steady_clock::time_point began{};
};

// The detection of `path` under way in this process (detect_crop: the
// answer's caller, which other callers for the file wait for), the
// furthest where several are; nothing when none is.
std::optional<DetectionProgress> detection_progress(const std::filesystem::path& path);

// Both videos' boxes, detected at the same time.
std::pair<CropBox, CropBox> detect_pair(const std::string& ffmpeg, const VideoInfo& source,
                                        const VideoInfo& distorted, const CancelToken& cancel,
                                        const std::optional<std::string>& source_hwaccel,
                                        const std::optional<std::string>& distorted_hwaccel,
                                        const std::string& scale_algorithm);

// The two videos' boxes, made to cover the same picture where the two show
// the same picture at one size or two (an encode's soft bar edge can put its
// box a row from the source's): the boxes' overlap, in each video's own
// pixels (as scaled_to, where set), on even samples. The test video's frame
// shows the source's whole frame, or the source's box where the test was cut
// to its bars when it was made (then scaled or not; unscaled, with the thin
// dark edges the box cut and the encode kept). Where the sizes are one exact fraction apart
// (3840x2160 and 2560x1440), the source's box is the test video's scaled by it, so that the scaled
// test picture lines up with the source's row for row; otherwise to within a sample of the larger
// video. Boxes that agree, or that are not the same picture, are kept.
std::pair<std::optional<CropBox>, std::optional<CropBox>> common_picture(const VideoInfo& source,
                                                                         const VideoInfo& distorted,
                                                                         std::optional<CropBox> source_crop,
                                                                         std::optional<CropBox> distorted_crop);

// What Source only cuts from the test video, which is compared at its full frame:
// nothing, but for the odd line a box on even samples leaves out of an odd-sized
// frame. Kept, it would stretch the source by a pixel to fit, moving every line.
std::optional<CropBox> test_crop_beside_source_box(const CropBox& source_box, const VideoInfo& test);

// The box a crop entered by hand (`edges`) leaves of `video`'s frame (as scaled_to, where set): none where nothing
// is cut. Its size is rounded down to even, as a detected box's is, so 0:0:0:0 still cuts an odd-sized frame's odd
// line. Throws CropEntryError, naming the video as `which` ("the source"), where an edge is negative or odd (4:2:0's
// colour comes in pairs of lines, and FFmpeg's crop would move an odd one silently) or less than 16x16 of the
// picture is left.
std::optional<CropBox> box_from_edges(const CropEdges& edges, const VideoInfo& video, std::string_view which);

// What `box` cuts from each edge of `video`'s frame, each rounded down to even: the crop box_from_edges gives
// `box` back from (an odd-sized frame's box leaves an odd line at its right or bottom).
CropEdges edges_of_box(const CropBox& box, const VideoInfo& video);

// A crop as the command line takes it, "top:bottom:left:right" in lines (HandBrake's order): none where it is not
// four whole numbers of 0 or more.
std::optional<CropEdges> parse_crop_edges(std::string_view text);

// A crop written as parse_crop_edges reads it ("22:22:0:0").
std::string crop_edges_text(const CropEdges& edges);

// The source's own crop, for a resolution test (both of whose videos come
// from the source): the crop entered for it (manual), its detected box (Auto
// and Source only: detect_crop), or none.
std::optional<CropBox> source_own_crop(const CropChoice& choice, const std::string& ffmpeg, const VideoInfo& source,
                                       const CancelToken& cancel, const std::optional<std::string>& hwaccel,
                                       const std::string& scale_algorithm);

// The crop entered for a video cannot be cut from it (box_from_edges).
struct CropEntryError : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

// The two videos' crops as `choice` asks: none for CropMode::none; for automatic, both videos' boxes (detect_pair)
// made to cover the same picture (crops_placed); for source_only, the source's box (detect_crop) and the test
// video's full frame, as an encode cropped when it was made shows the source's picture without its bars (placed
// where it kept a thin edge or was cut into the picture: crops_placed); for
// manual, each video's box from the crop entered for it (box_from_edges), nothing detected and the two boxes kept
// as asked.
std::pair<std::optional<CropBox>, std::optional<CropBox>> crops_for(const CropChoice& choice, const std::string& ffmpeg,
                                                                    const VideoInfo& source,
                                                                    const VideoInfo& distorted,
                                                                    const CancelToken& cancel,
                                                                    const std::optional<std::string>& source_hwaccel,
                                                                    const std::optional<std::string>& distorted_hwaccel,
                                                                    const std::string& scale_algorithm);

// The crops black bars `mode` (Auto or Source only) cuts from the boxes detected in the videos, as crops_for and,
// for a resolution test, source_own_crop give them: the source's box on both sides of a resolution test; the
// source's box beside the test's frame (test_crop_beside_source_box) for Source only; for Auto, the two boxes
// (`test_box`: the test video's) made to cover the same picture (common_picture).
std::pair<std::optional<CropBox>, std::optional<CropBox>> crops_from_detected(CropMode mode, bool resolution_test,
                                                                              const VideoInfo& source,
                                                                              const VideoInfo& test,
                                                                              const CropBox& source_box,
                                                                              const std::optional<CropBox>& test_box);

// Whether crops_placed decodes pictures of the two videos for this pair: its boxes leave the test video's picture
// more than one place in the source's frame (picture_placement.h).
bool placed_by_content(CropMode mode, const VideoInfo& source, const VideoInfo& test, const CropBox& source_box,
                       const std::optional<CropBox>& test_box);

// crops_from_detected's crops (not for a resolution test), but where the test video's frame is the source's cut
// smaller when it was made (it kept a thin dark edge the source's box cut, was cut into the picture, or was cut to
// the box's size a few lines off it, where the test's own black bars show dark lines past its picture at an edge:
// shifted_places) or scaled with such an edge or bars thinner than a sample: there the test's picture is placed in
// the source's frame, by pictures of both videos where the boxes leave several places (placed_by_content; decided
// once per pair, and kept with the black-bar answers between sessions), and the two compared where they meet.
// Where the pictures cannot say, crops_from_detected's crops, with a warning in the log (none for the shifts of a
// box the test's picture fits, which stays the box unless the pictures clearly show another). Throws Cancelled.
std::pair<std::optional<CropBox>, std::optional<CropBox>> crops_placed(
    CropMode mode, const std::string& ffmpeg, const VideoInfo& source, const VideoInfo& test,
    const CropBox& source_box, const std::optional<CropBox>& test_box, const CancelToken& cancel,
    const std::optional<std::string>& source_hwaccel, const std::optional<std::string>& test_hwaccel,
    const std::string& scale_algorithm);

// The crops black bars `mode` (Auto or Source only) compares for a pair from each file's own box (detect_crop;
// either may be unknown: its detection failed), as crops_for gives a run: crops_placed's, where that needs no
// pictures decoded (crops_need_pictures) or `ffmpeg` is given to decode them; otherwise crops_from_detected's, the
// boxes alone. With the source's box unknown, Source only cuts nothing and Auto gives common_picture's. A pair of
// one file with itself (a resolution test) keeps each box. Frame Compare's for a video not scored yet. Throws
// Cancelled.
std::pair<std::optional<CropBox>, std::optional<CropBox>> crops_of_files(
    CropMode mode, const VideoInfo& source, const VideoInfo& test, const std::optional<CropBox>& source_box,
    const std::optional<CropBox>& test_box, const std::string* ffmpeg = nullptr, const CancelToken* cancel = nullptr);

// How a compared pair's test picture sits off the source's picture (picture_shift): from the crops compared
// (`test_crop` none: the test's whole frame) and the source's box as detected (kept_crop_answer), for black bars
// Auto and Source only. Nothing for other modes, a source not cut, or a source whose box is not kept.
std::optional<PictureShift> compared_picture_shift(CropMode mode, const VideoInfo& source, const VideoInfo& test,
                                                   const std::optional<CropBox>& source_crop,
                                                   const std::optional<CropBox>& test_crop);

// Whether crops_of_files decodes pictures of the two videos for these boxes (placed_by_content): a caller that
// must not wait for them asks for them on a thread of its own.
bool crops_need_pictures(CropMode mode, const VideoInfo& source, const VideoInfo& test,
                         const std::optional<CropBox>& source_box, const std::optional<CropBox>& test_box);

}  // namespace vml
