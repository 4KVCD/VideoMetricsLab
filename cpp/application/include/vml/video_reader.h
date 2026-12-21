// Shared two-stage media prober (Session::videos): stage 1 runs ffprobe, counts
// raw-stream frames, and scans initial frames for film grain / monochrome H.264
// (scan_stream_start); stage 2 samples packet bitrates for files lacking
// bitrate metadata. Runs concurrently on a shared TaskPool with reads
// prioritized ahead of bitrate sampling.
#pragma once

#include <condition_variable>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "vml/cancel.h"
#include "vml/task_pool.h"
#include "vml/video.h"

namespace vml {

// Controls which codecs get an initial-frame scan (scan_stream_start):
// `every_codec` for newly added videos (also enables bitrate sampling);
// `h264_and_vvc` when refreshing decoder-relevant metadata for saved runs.
enum class StreamScan { every_codec, h264_and_vvc };

// Per-batch probing configuration (external tools and raw-input overrides).
struct ReadRules {
    std::string ffprobe;
    std::string ffmpeg;  // Empty skips initial-frame scanning.
    StreamScan scan = StreamScan::every_codec;
    // Overrides for raw bitstreams (fps) and raw YUV files (fps, size, pix_fmt).
    std::optional<double> fps;
    std::optional<std::string> size;
    std::optional<std::string> pix_fmt;
    // Also check for repeated early packet timestamps (timestamps_repeat_early).
    bool timestamps_repeat = false;
    // Sample missing bitrates during stage 1 instead of stage 2 (avoids a
    // second ffprobe wave for CLI callers that wait for bitrates anyway).
    bool rate_sample_now = false;
    long long raw_end = 0;  // Exclusive frame limit, zero requests exact totals.
};

// Thrown when probing a `.yuv` file without `--size`, `--pix-fmt`, and `--fps`.
class RawYuvDetailsMissing : public std::runtime_error {
public:
    RawYuvDetailsMissing();
};

// Outcome of probing a single video file.
struct VideoRead {
    std::filesystem::path path;
    std::optional<VideoInfo> info;
    std::exception_ptr failure;  // Populated when `info` is empty (ProbeError, RawYuvDetailsMissing, etc.).
    std::string error() const;
};

// Tracks one two-stage batch of media reads on a TaskPool.
class VideoReads : public std::enable_shared_from_this<VideoReads> {
public:
    // Callbacks fired on pool threads in strict stage order:
    //   read() per video (any order, skipped if cancelled) -> all_read() once
    //   -> sampled() per bitrate estimate -> done() once (before wait() returns).
    struct Listener {
        std::function<void(std::size_t index, const VideoRead& read)> read;
        std::function<void()> all_read;
        // `estimate` carries the sampled bitrate to apply via VideoInfo::take_bit_rate.
        std::function<void(std::size_t index, const VideoInfo& estimate)> sampled;
        std::function<void()> done;
    };
    using Read = std::function<VideoInfo(std::size_t index, const CancelToken& cancel)>;
    using Sample = std::function<std::optional<VideoInfo>(std::size_t index, const CancelToken& cancel)>;

    static std::shared_ptr<VideoReads> start(TaskPool& pool, std::vector<std::filesystem::path> paths, Read read,
                                             Sample sample, Listener listener);

    // Cancels in-flight probes/samples without invoking listener callbacks on
    // the caller's thread.
    void cancel();
    // Blocks until all probes, samples, and listener callbacks finish.
    void wait();
    // Returns the completed read (with sampled bitrate applied) after wait().
    const VideoRead& result(std::size_t index) const { return results_.at(index); }

    // Passkey restricting construction to start() (required by std::make_shared).
    struct Private {};
    VideoReads(Private, TaskPool& pool, std::vector<std::filesystem::path> paths, Read read, Sample sample,
               Listener listener);

private:
    void read_next();
    void sample_next();
    void settle();
    static void tell(const std::function<void()>& call);

    TaskPool& pool_;
    Read read_;
    Sample sample_;
    Listener listener_;
    CancelToken cancel_token_;
    std::vector<VideoRead> results_;  // Updated under mutex_ during read, then sample.

    std::mutex mutex_;
    std::condition_variable done_changed_;
    std::size_t next_read_ = 0;
    std::size_t reads_ended_ = 0;
    std::vector<std::size_t> to_sample_;  // Indices queued for bitrate sampling after stage 1.
    std::size_t next_sample_ = 0;
    std::size_t samples_ended_ = 0;
    std::size_t running_ = 0;  // Active reads, samples, and listener invocations.
    bool all_read_told_ = false;
    bool cancelled_ = false;
    bool done_ = false;
};

// Process-wide media reader (Session::videos).
class VideoReader {
public:
    VideoReader();

    std::shared_ptr<VideoReads> read(std::vector<std::filesystem::path> paths, ReadRules rules,
                                     VideoReads::Listener listener = {});

private:
    TaskPool pool_;
};

}  // namespace vml
