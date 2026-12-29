// Rawvideo pipe feeding from the app's own decoders into FFmpeg, enabling
// FFmpeg-based routes (libvmaf, xpsnr, resolution tests, PNG extraction,
// black-bar previews) to consume frames with accurate H.274 film grain (VVdeC)
// or app-only codecs (AV2). Runs in an isolated child process ("grain-feed").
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

// Thrown when a vvdec-vulkan picture feed fails or crashes; caller disables
// vvdec-vulkan for the run and retries with CPU VVdeC.
class VvdecFeedFailed : public GpuDecodeFailedError {
public:
    explicit VvdecFeedFailed(const std::string& message) : GpuDecodeFailedError(message, std::string(vvdec_decoder)) {}
};

// Logs and emits a status update before retrying an FFmpeg run without vvdec-vulkan.
void report_vvdec_feed_failed(const VvdecFeedFailed& error, const StatusCallback& on_status);

// Thrown when a GPU-decoded picture feed fails or crashes; caller retries with
// FFmpeg decoding directly (distrusting GPU decoding if `started` is true).
class GpuFeedFailed : public GpuDecodeFailedError {
public:
    GpuFeedFailed(const std::string& message, const std::string& decoder, bool started,
                  DecodeFailure kind = DecodeFailure::other)
        : GpuDecodeFailedError(message, decoder, started, kind) {}
};

// Returns true if `info` must be fed to FFmpeg via PictureFeed (grain requiring
// only_the_app_adds(), or all supported software-decoded videos when VML_FEED=all).
bool fed_to_ffmpeg(const VideoInfo& info);

// Returns a reason if `info` cannot be fed via the software decoder, or std::nullopt.
std::optional<std::string> feed_refusal(const VideoInfo& info);

// Returns a reason if `info`'s pixel format/geometry cannot be carried over a
// rawvideo pipe (regardless of decoder), or std::nullopt.
std::optional<std::string> feed_format_refusal(const VideoInfo& info);

// Returns the GPU decoder backend to feed `info` for `hwaccel`, or std::nullopt
// if unaccelerated, already handled by fed_to_ffmpeg(), or refused by rawvideo.
std::optional<std::string> gpu_feed_decoder(const VideoInfo& info, const std::optional<std::string>& hwaccel);

// Returns true if windowed previews/stills of `info` should be decoded by the
// app's decoder rather than FFmpeg (app_decoders.h codecs, excluding raw streams
// except AV2).
bool windows_from_the_app(const VideoInfo& info);

// Formats a terminal failure message when feeding failed for an app-only codec
// that FFmpeg cannot decode, or std::nullopt if FFmpeg can decode instead.
std::optional<std::string> unfed_failure(const VideoInfo& info, const FilmGrainRefusal& refusal);

// Time window for partial video feeding (black-bar previews and still frames):
// seeks to `start` (s), skips `skip` (s) like `trim=start`, and feeds `length`
// (s) like `-t` (0 = single frame).
struct FeedWindow {
    double start = 0;
    double length = 0;
    double skip = 0;
};

// Frame filter replicating FFmpeg's `-ss`, `trim=start`, and `-t` boundaries:
// skips frames before `skip`, feeds frames up to and including the first frame
// at or past `length`, then stops.
class WindowCut {
public:
    WindowCut(Rational time_base, double length, double skip = 0);

    enum class Take { skip, feed, feed_and_end };
    // Classifies an incoming frame timestamp (in presentation order).
    Take take(long long pts) const;

private:
    unsigned long long end_pts_;
    unsigned long long skip_pts_;
};

// Returns the exact tick offset between two FeedWindow starts when `to - from`
// is an integer number of `time_base` ticks (allowing consecutive windows to
// reuse one seek with identical timestamps), or std::nullopt.
std::optional<long long> ticks_between_starts(Rational time_base, double from, double to);

// Builds FFmpeg rawvideo input options (size, pix_fmt, fps, color tags) before
// `-i <pipe>`, or std::nullopt if a color tag has no rawvideo name.
std::optional<std::vector<std::string>> feed_input_options(const VideoInfo& info);

// Scaling filter for small-luma alignment/placement reads (bilinear avoids
// bicubic sharpening drift across resolutions).
constexpr const char* small_luma_scaler = "bilinear";

// Specification for decoding one or more cropped, downscaled luma frame runs
// (without film grain) for content alignment (alignment_reader.h).
struct SmallLuma {
    std::optional<CropBox> crop;
    int width = 0;
    int height = 0;
    // Disjoint, ascending [first, end) frame ranges from frame 0.
    std::vector<std::pair<long long, long long>> runs;
    // True to seek per run using verified seeks (small_luma_seek); false to decode from start.
    bool from_seeks = false;
};
// Builds the 8/10-bit luma DecodePlan for `luma`; throws GpuDecodeUnavailableError if unsupported.
DecodePlan small_luma_plan(VideoInfo info, const SmallLuma& luma);
// Plans a verified RangeSeek to frame `first` for SmallLuma. A proof of the whole file serves every run; a film that
// lost pictures at its end is proved up to `first` instead.
std::optional<RangeSeek> small_luma_seek(const VideoInfo& info, const SmallLuma& luma, long long first,
                                         const std::string& ffmpeg, const std::string& ffprobe,
                                         const CancelToken& cancel);

// Manages an isolated "grain-feed" child process streaming rawvideo frames
// through a single-reader pipe. Construct before launching the reader (FFmpeg
// or in-process reader) and destroy after the reader exits.
class PictureFeed {
public:
    // Launches a full-video or multi-window (`windows`) feed using `decoder`
    // (or vvdec-vulkan for VVC when `vvdec` is true, falling back to CPU VVdeC
    // on refusal). Throws FilmGrainRefusal, GpuFeedFailed, or Cancelled.
    PictureFeed(const VideoInfo& info, const std::string& ffmpeg, const std::string& ffprobe,
                const CancelToken& cancel, const std::vector<FeedWindow>& windows = {}, bool vvdec = false,
                const StatusCallback& on_status = {}, const std::string& decoder = std::string(software_decoder));
    // Launches a SmallLuma feed to be read directly from pipe_path() in-process.
    // Throws as above, plus GpuDecodeUnavailableError or SeekRefused.
    PictureFeed(const VideoInfo& info, const SmallLuma& luma, const std::string& decoder, const std::string& ffmpeg,
                const std::string& ffprobe, const CancelToken& cancel);
    ~PictureFeed();
    PictureFeed(const PictureFeed&) = delete;
    PictureFeed& operator=(const PictureFeed&) = delete;

    // Pipe path to be opened once by the consumer.
    const std::string& pipe_path() const;

    // Complete FFmpeg input arguments (feed_input_options + "-i" + pipe_path()).
    const std::vector<std::string>& input_arguments() const;

    // Waits for the feeder child after the reader exits. Throws FilmGrainRefusal
    // on truncated/failed software decode, VvdecFeedFailed on vvdec-vulkan
    // failure, GpuFeedFailed on GPU decoder failure, or Cancelled. Early reader
    // close (e.g., range end) is not treated as a feeder error.
    void finish();

    // Per-window (or per-SmallLuma-run) frame counts delivered (valid after finish()).
    std::vector<long long> fed_per_window() const;

private:
    // Spawns the "grain-feed" child and blocks until its pipe is ready.
    void start(nlohmann::json request, const std::string& decoder, ChildGpu gpu, const CancelToken& cancel);

    struct State;
    std::unique_ptr<State> state_;
};

// Coordinates optional PictureFeeds for both videos of an FFmpeg run (for
// fed_to_ffmpeg() videos and any GPU-fed inputs specified by `gpu`).
class PairFeeds {
public:
    PairFeeds(const VideoInfo* source, const VideoInfo* distorted, const std::string& ffmpeg,
              const std::string& ffprobe, const CancelToken& cancel, bool vvdec, const StatusCallback& on_status,
              const HardwareDecoding& gpu = {});

    // Active PictureFeed for each side, or nullptr if FFmpeg decodes the file directly.
    const PictureFeed* source() const { return source_ ? &*source_ : nullptr; }
    const PictureFeed* distorted() const { return distorted_ ? &*distorted_ : nullptr; }

    // Compute the FFmpeg plan before launching feeds. An early worker report must
    // not be overwritten by a later announcement of the initial plan.
    static HardwareDecoding decoding(HardwareDecoding decoding, const VideoInfo* source, const VideoInfo* distorted);

    // Calls finish() on each active feed after FFmpeg exits.
    void finish();

private:
    std::optional<PictureFeed> distorted_;
    std::optional<PictureFeed> source_;
};

// Child-process entry point for task "grain-feed": opens the pipe, emits
// {"ready": true}, streams decoded frames (forwarding vvdec status messages),
// and returns frame counts and whether the reader closed early.
nlohmann::json picture_feed_task(const nlohmann::json& request,
                                 const std::function<void(const nlohmann::json&)>& send);

}  // namespace vml
