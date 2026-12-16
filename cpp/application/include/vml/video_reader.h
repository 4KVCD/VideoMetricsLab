// The process's video reads, by one set of rules for the window and the
// command line (Session::videos): each video's details (ffprobe), a raw
// stream's frames counted and timed, its first frames read for film grain
// and whether H.264 is monochrome (scan_stream_start), and, once every video
// of a batch has been read, the bit rate of each that states none sampled
// from its packets. Reads mostly wait for ffprobe and FFmpeg, so a few run
// at once, on threads shared by every batch (TaskPool): reads first, then
// rate samples, which nothing waits for.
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

// Which videos' first frames are read (scan_stream_start): every one's, for a
// video added; only H.264's and VVC's, for a saved run's details read again (the
// window's take_read_details), which take only what decides their decoder.
// Rates are sampled only with every_codec.
enum class StreamScan { every_codec, h264_and_vvc };

// How a batch's videos are read: the tools (`ffmpeg` empty: no first frames
// read), and what a file does not record, which whoever adds the video gives
// (the command line's --fps, --size and --pix-fmt; the window gives none yet).
struct ReadRules {
    std::string ffprobe;
    std::string ffmpeg;
    StreamScan scan = StreamScan::every_codec;
    // A raw stream's frame rate, which beats the one it stores; a raw YUV
    // file's, with its picture size ("1920x1080") and pixel format.
    std::optional<double> fps;
    std::optional<std::string> size;
    std::optional<std::string> pix_fmt;
    // Whether its first packets repeat a timestamp (timestamps_repeat_early),
    // asked beside its other reads, where a run will ask it next (the command
    // line's; the window asks as it adds a row).
    bool timestamps_repeat = false;
    // Whether a video that states no rate of its own has its rate's packet sample read with its other reads
    // (RateSample::now), not after them: for a caller that waits for the sample anyway (the command line), which
    // then waits for one wave of ffprobes instead of two. The same videos are sampled, read alike.
    bool rate_sample_now = false;
};

// A raw YUV file (.yuv) read without its picture size, pixel format and frame
// rate (ReadRules), which it does not record.
class RawYuvDetailsMissing : public std::runtime_error {
public:
    RawYuvDetailsMissing();
};

// One video's read: its details, or why it could not be read.
struct VideoRead {
    std::filesystem::path path;
    std::optional<VideoInfo> info;
    std::exception_ptr failure;  // with no info: ProbeError, RawYuvDetailsMissing...
    // What `failure` says.
    std::string error() const;
};

// One batch of videos read together (VideoReader::read), or, for its own
// test, any work done in the same two stages.
class VideoReads : public std::enable_shared_from_this<VideoReads> {
public:
    // Told on the pool's threads, each call ended before the next stage
    // starts: every video's read as it ends (none for one cancelled), in any
    // order; then `all_read` once (also after a cancel); then each rate
    // sampled (none after a cancel); then `done` once (also after a cancel),
    // the batch's last call, as wait() returns.
    struct Listener {
        std::function<void(std::size_t index, const VideoRead& read)> read;
        std::function<void()> all_read;
        // `estimate`: the video's details with its sampled rate, of which
        // only the rate is to be taken (VideoInfo::take_bit_rate).
        std::function<void(std::size_t index, const VideoInfo& estimate)> sampled;
        std::function<void()> done;
    };
    // The two stages of one video: its read (it throws why it cannot be read,
    // or Cancelled), and its rate's sample (nothing: no better rate).
    using Read = std::function<VideoInfo(std::size_t index, const CancelToken& cancel)>;
    using Sample = std::function<std::optional<VideoInfo>(std::size_t index, const CancelToken& cancel)>;

    // Starts reading `paths` on `pool`.
    static std::shared_ptr<VideoReads> start(TaskPool& pool, std::vector<std::filesystem::path> paths, Read read,
                                             Sample sample, Listener listener);

    // Ends the batch: the ffprobe or FFmpeg of a read under way is ended, and
    // nothing more is read or sampled. Never calls the listener on this
    // thread.
    void cancel();
    // Waits until every read and sample has ended, the listener's calls too.
    void wait();
    // Video `index`'s read, with its sampled rate taken, once wait() returned.
    const VideoRead& result(std::size_t index) const { return results_.at(index); }

    // (For start: make_shared needs a public constructor.)
    struct Private {};
    VideoReads(Private, TaskPool& pool, std::vector<std::filesystem::path> paths, Read read, Sample sample,
               Listener listener);

private:
    void read_next();
    void sample_next();
    void settle();
    // Calls `call` (a listener's), logging what it throws.
    static void tell(const std::function<void()>& call);

    TaskPool& pool_;
    Read read_;
    Sample sample_;
    Listener listener_;
    CancelToken cancel_token_;
    std::vector<VideoRead> results_;  // each changed by its own read, then sample, under mutex_

    std::mutex mutex_;
    std::condition_variable done_changed_;
    std::size_t next_read_ = 0;
    std::size_t reads_ended_ = 0;
    std::vector<std::size_t> to_sample_;  // the videos read, once all are
    std::size_t next_sample_ = 0;
    std::size_t samples_ended_ = 0;
    std::size_t running_ = 0;  // reads, samples and listener calls under way
    bool all_read_told_ = false;
    bool cancelled_ = false;
    bool done_ = false;
};

// The process's reader (Session::videos).
class VideoReader {
public:
    VideoReader();

    // Starts reading `paths` as `rules` say, telling `listener` (VideoReads).
    std::shared_ptr<VideoReads> read(std::vector<std::filesystem::path> paths, ReadRules rules,
                                     VideoReads::Listener listener = {});

private:
    TaskPool pool_;
};

}  // namespace vml
