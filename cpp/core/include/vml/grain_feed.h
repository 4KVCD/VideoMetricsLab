// A video's pictures decoded by the app and fed to an FFmpeg as a rawvideo
// input through a pipe: how FFmpeg's routes (its libvmaf and xpsnr filters,
// the resolution test, the PNG pairs) score a video whose film grain only the
// app's own decoder adds as it should (VVC's H.274, by VVdeC:
// film_grain_scoring.h's only_the_app_adds). Every other input, filter and
// output of the command is as for a video FFmpeg decodes itself.
//
// The decoder runs in a process of its own (isolated.h, task "grain-feed"),
// as the app's other decoding for scores does: one that crashes ends that
// process and fails the run, not the window. It makes the pipe, says so,
// decodes the video from its start (or a window of it: black-bar detection's
// samples and Frame Compare's stills, FeedWindow) and writes each picture;
// FFmpeg is started once the pipe is there.
#pragma once

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "vml/cancel.h"
#include "vml/decode_plan.h"
#include "vml/ffmpeg_run.h"
#include "vml/film_grain_scoring.h"
#include "vml/frame_sync.h"
#include "vml/gpu_decoders.h"
#include "vml/gpu_frames.h"
#include "vml/hardware_decoding.h"
#include "vml/isolated.h"
#include "vml/range_seek.h"
#include "vml/video.h"

namespace vml {

// A feeding that decoded VVC with vvdec-vulkan failed or crashed (PictureFeed::finish): vvdec-vulkan is then off for
// the rest of the run (turn_off_vvdec), and the FFmpeg run that read it is to be made again, its pictures decoded by
// VVdeC on the CPU, which decodes the same ones.
class VvdecFeedFailed : public GpuDecodeFailedError {
public:
    explicit VvdecFeedFailed(const std::string& message) : GpuDecodeFailedError(message, std::string(vvdec_decoder)) {}
};

// Says so (logged, and a status), before the FFmpeg run is made again.
void report_vvdec_feed_failed(const VvdecFeedFailed& error, const StatusCallback& on_status);

// A feeding from a GPU's decoder (PictureFeed's `decoder`) failed, refused or crashed: the FFmpeg run that read it is
// to be made again with FFmpeg decoding the file. gpu_decoder(): the decoding had started and failed (the GPU's video
// decoding is then not to be trusted again in the run: distrust_failed_decoder); otherwise it did not start.
class GpuFeedFailed : public GpuDecodeFailedError {
public:
    GpuFeedFailed(const std::string& message, const std::string& decoder, bool started,
                  DecodeFailure kind = DecodeFailure::other)
        : GpuDecodeFailedError(message, decoder, started, kind) {}
};

// Whether FFmpeg gets `info`'s pictures from the app (its film grain only the
// app adds as it is scored), rather than decoding the file itself. With
// VML_FEED=all, every video the app's software decoder takes, for proving
// that a fed video scores as the file does.
bool fed_to_ffmpeg(const VideoInfo& info);

// Why `info`'s pictures cannot be fed (a size or format the app's software
// decoder does not take, its decoder missing, a video scaled on the way), or
// nothing when they can: the whole video or a window of it (FeedWindow).
// FFmpeg's routes refuse the metric with it (FilmGrainRefusal).
std::optional<std::string> feed_refusal(const VideoInfo& info);

// feed_refusal without the software decoder's part: why `info`'s pictures
// cannot be fed as rawvideo whichever decoder gives them (a GPU's: PictureFeed's
// `decoder`), or nothing.
std::optional<std::string> feed_format_refusal(const VideoInfo& info);

// The GPU's decoder (decoder_here) that feeds `info`'s pictures where GPU
// decoding `hwaccel` is planned for it: none where none is, where the app's
// own decoder feeds it already (fed_to_ffmpeg), or where rawvideo cannot
// carry its pictures (feed_format_refusal), all of which FFmpeg then decodes.
std::optional<std::string> gpu_feed_decoder(const VideoInfo& info, const std::optional<std::string>& hwaccel);

// Whether windows of `info`'s pictures (FeedWindow) are to come from the
// app's decoder rather than FFmpeg's decoding of the file: a codec
// app_decoders.h lists, read from a file FFmpeg seeks in (not a raw stream,
// whose windows start from bytes), or one FFmpeg does not decode, which the
// app reads itself (AV2). Black-bar detection's samples and Frame Compare's
// stills.
bool windows_from_the_app(const VideoInfo& info);

// Where the app could not feed `info`'s pictures (`refusal`): the message
// their use fails with where FFmpeg does not decode the codec either (a codec
// only the app decodes, app_decoders.h), or nothing where FFmpeg decodes the
// file instead.
std::optional<std::string> unfed_failure(const VideoInfo& info, const FilmGrainRefusal& refusal);

// A window of a video's pictures fed instead of the whole video: from `start`
// seconds, as FFmpeg's -ss starts there (to the microsecond), `length`
// seconds long, as its -t (to the millisecond; 0: the first picture alone);
// the pictures in its first `skip` seconds left out, as FFmpeg's trim=start
// leaves them out (a still's: seek_timing.h's SeekPoint).
struct FeedWindow {
    double start = 0;
    double length = 0;
    double skip = 0;
};

// Which of a window's pictures are fed, as FFmpeg's -ss, trim=start and -t
// give them to what reads them (crop_previews.cpp's previews, which end with
// the frame at or past the end; a still's one frame):
// those stamped from the window's start (0, its packets being read from
// there) and from `skip` on, the ones before skipped; up to and including the
// first at or past its length, which ends it.
class WindowCut {
public:
    // The pictures' timestamps in `time_base`; `length` to the millisecond,
    // as FFmpeg's -t takes it, and `skip` as trim=start takes it: to the
    // microsecond, cut there, then to the nearest tick.
    WindowCut(Rational time_base, double length, double skip = 0);

    enum class Take { skip, feed, feed_and_end };
    // The picture stamped `pts`, in order.
    Take take(long long pts) const;

private:
    Rational time_base_;
    long long length_ms_ = 0;
    long long skip_pts_ = 0;
};

// How many ticks of `time_base` below window `from`'s a picture of window
// `to` is stamped, both windows' pictures read from one seek to `from`
// rather than `to`'s own (FeedWindow::start, read as FFmpeg's -ss reads it,
// to the microsecond). FFmpeg stamps a seek's pictures from its start plus
// the file's, rounded to a tick, and whole ticks added before that rounding
// move its result by as many: so where the gap between the starts is a whole
// number of ticks, the pictures are stamped as `to`'s own seek stamps them.
// Nothing where it is not.
std::optional<long long> ticks_between_starts(Rational time_base, double from, double to);

// The input options of a fed video's pictures, before "-i" and the pipe's
// path: rawvideo of its size, format and frame rate, with its colour tags,
// as FFmpeg's decoding of the file would give them. Nothing when a tag has no
// name the rawvideo decoder takes.
std::optional<std::vector<std::string>> feed_input_options(const VideoInfo& info);

// The filter small pictures are scaled with, as FFmpeg's scale filter names it. Bilinear: two encodes of one film at
// different sizes then differ as little as with FFmpeg's `area` (46.5 and 47.0 dB, 4K against 1080p, both 640 wide);
// bicubic's sharpening sets them 2 dB further apart.
constexpr const char* small_luma_scaler = "bilinear";

// Runs of a video's frames as small pictures, for a reader that only looks at them (lining up by content,
// alignment_reader.h): the luma alone, its crop scaled to width x height by the decoder with small_luma_scaler,
// without film grain.
struct SmallLuma {
    std::optional<CropBox> crop;
    int width = 0;
    int height = 0;
    // Each run's first frame, counted from the video's start, and the frame after its last: in order, apart.
    std::vector<std::pair<long long, long long>> runs;
    // Each run read from a seek of its own, which the file proves to reach its first frame (small_luma_seek); else
    // all in one reading from the video's start.
    bool from_seeks = false;
};
// How the app decodes them: 8-bit samples, or 10 bits in the low bits of 16. Throws GpuDecodeUnavailableError where
// none of the app's decoders takes the video.
DecodePlan small_luma_plan(VideoInfo info, const SmallLuma& luma);
// The seek to `first` for such a reading, or none: one proof of the whole file serves every read of it.
std::optional<RangeSeek> small_luma_seek(const VideoInfo& info, const SmallLuma& luma, long long first,
                                         const std::string& ffmpeg, const std::string& ffprobe,
                                         const CancelToken& cancel);

// One feeding of a video's pictures to one FFmpeg (a pipe has one reader:
// each FFmpeg run, retries too, has its own). Made before the FFmpeg is
// started, and destroyed after it has ended: a feeder blocked on a pipe whose
// reader never came is let go then.
class PictureFeed {
public:
    // Starts the feeding process and waits for its pipe: the whole video, or
    // `windows` of it, one after another (black-bar detection's previews:
    // one decoding goes on from a window to the next where that gives the
    // pictures a seek to it gives, and is quicker; fed_per_window says how
    // many each gave). With `vvdec`, a VVC video vvdec-vulkan takes
    // (vvdec_chosen) is decoded by it, on the GPU it picks, or by VVdeC on
    // the CPU where it refuses to start (vvdec-vulkan then off for the run);
    // its statuses (vvdec_used, vvdec_off) go to `on_status`. Throws
    // FilmGrainRefusal with feed_refusal's reason, Cancelled, and what the
    // feeding process threw before its pipe was there. `decoder`: a GPU's
    // (decoder_here) decodes the video instead of the app's software decoder,
    // on the GPU the run uses; its every failure, here or in finish(), is a
    // GpuFeedFailed (FFmpeg can decode the file instead).
    PictureFeed(const VideoInfo& info, const std::string& ffmpeg, const std::string& ffprobe,
                const CancelToken& cancel, const std::vector<FeedWindow>& windows = {}, bool vvdec = false,
                const StatusCallback& on_status = {}, const std::string& decoder = std::string(software_decoder));
    // The frames of `luma`, run after run, for this process to read itself, from pipe_path(), once the decoder is
    // open. Throws as above, GpuDecodeUnavailableError where the decoders do not scale as `ffmpeg` does, and
    // SeekRefused where a stream's pictures are not those its file proves. A GPU's decoder that fails here says nothing
    // of a run's (it is not distrusted: gpu_decoder() tells the caller).
    PictureFeed(const VideoInfo& info, const SmallLuma& luma, const std::string& decoder, const std::string& ffmpeg,
                const std::string& ffprobe, const CancelToken& cancel);
    ~PictureFeed();
    PictureFeed(const PictureFeed&) = delete;
    PictureFeed& operator=(const PictureFeed&) = delete;

    // The pipe, which its one reader opens as a file.
    const std::string& pipe_path() const;

    // The FFmpeg arguments of the fed input: feed_input_options, "-i" and
    // the pipe's path (given to FFmpeg as it is: opening it to look at it
    // would be its one reader).
    const std::vector<std::string>& input_arguments() const;

    // Once the FFmpeg has ended: waits for the feeding process. Throws
    // FilmGrainRefusal when the video could not be decoded to its end (the
    // app's decoder is the only one for its pictures, so no other route is
    // tried, and FFmpeg, finding its input's end, would have scored part of
    // the video as the whole), VvdecFeedFailed where vvdec-vulkan decoded it
    // (the run is made again without it), and Cancelled. FFmpeg stopping to
    // read first (a range's end, or its own failure, its caller's to report)
    // is no error of the feeding.
    void finish();

    // After finish(): the pictures fed from each window, or run of SmallLuma's,
    // in order (those after the reader stopped reading have none listed).
    std::vector<long long> fed_per_window() const;

private:
    // Runs the feeding of `request` (picture_feed_task's) and waits for its pipe.
    void start(nlohmann::json request, const std::string& decoder, ChildGpu gpu, const CancelToken& cancel);

    struct State;
    std::unique_ptr<State> state_;
};

// The feeding of one FFmpeg run's two videos (either may be nothing), each
// one fed_to_ffmpeg says, and each other one `gpu` names a GPU decoder for
// (its hwaccel: decoder_here), fed from that decoder: made before the FFmpeg
// and kept until it has ended. `vvdec` and `on_status` as PictureFeed's.
class PairFeeds {
public:
    PairFeeds(const VideoInfo* source, const VideoInfo* distorted, const std::string& ffmpeg,
              const std::string& ffprobe, const CancelToken& cancel, bool vvdec, const StatusCallback& on_status,
              const HardwareDecoding& gpu = {});

    // Each video's feed, or nothing where FFmpeg decodes the file.
    const PictureFeed* source() const { return source_ ? &*source_ : nullptr; }
    const PictureFeed* distorted() const { return distorted_ ? &*distorted_ : nullptr; }

    // `decoding` for the run: no GPU decoding for a fed video (FFmpeg reads
    // its pictures as they come).
    HardwareDecoding decoding(HardwareDecoding decoding) const;

    // Once the FFmpeg has ended, before anything it wrote is read: each
    // feed's finish().
    void finish();

private:
    std::optional<PictureFeed> distorted_;
    std::optional<PictureFeed> source_;
};

// The feeding process's side (isolated_tasks.cpp's task "grain-feed"): makes the
// pipe, sends {"ready": true}, then decodes and writes, sending {"status":
// ...} as vvdec-vulkan opens or refuses (status_json). Its result: the
// pictures written, and whether the reader closed its end first.
nlohmann::json picture_feed_task(const nlohmann::json& request,
                                 const std::function<void(const nlohmann::json&)>& send);

}  // namespace vml
