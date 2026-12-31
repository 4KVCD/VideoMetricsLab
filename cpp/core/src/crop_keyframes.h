// Parallel background keyframe prefetching for crop detection (crop_previews.h).
// Private to crop_detect's translation units.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <exception>
#include <filesystem>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "crop_detect_parts.h"
#include "crop_previews.h"
#include "vml/cancel.h"
#include "vml/joining_thread.h"
#include "vml/video.h"

namespace vml::crop_parts {

// Builds the FFmpeg prefix to software-decode a single keyframe at or before
// `start`. Uses -noaccurate_seek + -skip_frame nokey + slice threading to avoid
// decoding trailing GOP frames or paying GPU decoder startup overhead for 1 frame.
std::vector<std::string> one_keyframe_command(const std::string& ffmpeg, const std::string& path,
                                              const std::vector<std::string>& input, double start,
                                              const std::string& filters);

// Builds the full FFmpeg command for a single luma keyframe preview.
std::vector<std::string> keyframe_preview_command(const std::string& ffmpeg, const std::string& path,
                                                  const std::vector<std::string>& input, double start,
                                                  const BeforeSampling& before);

// Default concurrent keyframe preview workers: half the CPU threads, clamped to [1, 5]
// (keeps 10 previews to two rounds without oversubscribing when two videos run together).
unsigned keyframe_preview_jobs();

// Returns true for AV2 streams (read by av2_stream.h and decoded by splot).
bool is_av2(const VideoInfo& info);

// Per-video worker cap accounting for decoder memory: VVdeC/splot use ~45 B/px + 40 MB
// per instance, capped to a 1.7 GB budget; AV2 splot is further capped at 2 workers
// since each instance already uses all CPU threads.
unsigned keyframe_preview_jobs(const VideoInfo& info);

// Prefetches software-decoded keyframe previews in parallel for sequential
// consumption via take(). Timed-out previews are retried synchronously on the
// caller's thread when contention has subsided. Also decodes queued exact-time
// ("own-frame") previews for timestamps whose keyframe duplicated an earlier one.
class KeyframePrefetch {
public:
    KeyframePrefetch(const std::string& ffmpeg, const VideoInfo& info, const std::vector<double>& times,
                     const CancelToken& cancel, const BeforeSampling& before);
    ~KeyframePrefetch();
    KeyframePrefetch(const KeyframePrefetch&) = delete;
    KeyframePrefetch& operator=(const KeyframePrefetch&) = delete;

    // Request for exact-time ("own-frame") decoding when a keyframe is duplicated.
    struct Wanted {
        double time;
        std::vector<std::string> software;
    };

    // Queues a group of timestamps sharing one keyframe for exact-frame decoding
    // after pending keyframe previews. Results are retrieved via own_frames(index).
    void queue_own_frames(std::vector<Wanted> group);

    // Waits for queued own-frame preview `number` and returns its pictures (or
    // nullopt if no software command was supplied). Retries on timeout.
    std::optional<Pictures> own_frames(std::size_t number);

    // Waits for keyframe preview `at` and returns its pictures; retries on timeout.
    Pictures take(std::size_t at);

    // Cancels and prevents starting any keyframe preview after `last` (or all if nullopt).
    void stop_after(std::optional<std::size_t> last);

private:
    struct Slot {
        std::vector<std::string> command;
        std::string start;   // -ss's time in the command
        CancelToken cancel;  // child token for cancelling this preview alone
        bool done = false;
        Pictures pictures;
        std::exception_ptr failure;
    };

    // A preview's own frames (queue_own_frames)
    struct OwnFrames {
        std::string start;                  // -ss's time
        std::vector<std::string> software;  // ffmpeg.exe's command, in software; empty: none
        CancelToken cancel;                 // a part of the run's: ends this preview alone
        bool done = false;
        std::optional<Pictures> pictures;   // none: not decoded
        std::exception_ptr failure;
    };

    // Per-preview timeouts excluding paused time (10s for keyframes, 60s for exact-time frames).
    static constexpr std::chrono::seconds limit{10};
    static constexpr std::chrono::seconds own_frames_limit{60};

    static int own_frames_threads(std::size_t decoding);
    static std::function<bool()> stopper(const CancelToken& cancel, std::chrono::seconds seconds);
    std::optional<Pictures> decode(const OwnFrames& own, int threads);
    void decode_group(std::vector<OwnFrames*> group, int threads);
    std::vector<Pictures> own_frames_here(const std::vector<const OwnFrames*>& group, int threads);
    Pictures decode(const Slot& slot);
    std::optional<Pictures> decode_here(const Slot& slot);
    void work();

    // Runs `decode_it`, stores result or exception under mutex_, and wakes waiters.
    template <typename Result, typename Decode>
    void finish(Result& pictures, std::exception_ptr& failure, bool& done, const Decode& decode_it);

    std::string path_;
    std::filesystem::path file_;
    std::optional<VideoInfo> av2_;  // an AV2 video's: its keyframes by av2_keyframe_luma
    std::atomic<bool> here_;        // previews still decoded in this process (decode_here)
    std::atomic<bool> own_here_;    // own frames still decoded in this process (own_frames_here)
    bool ffmpeg_decodes_;           // whether ffmpeg.exe may decode them where this process does not
    CancelToken run_cancel_;        // the run's: the own frames' tokens are parts of it
    std::mutex mutex_;
    std::condition_variable wanted_;  // a preview queued, or the prefetch ending
    std::deque<OwnFrames> own_;
    std::deque<std::vector<OwnFrames*>> own_wanted_;  // those not started, a keyframe's together
    std::size_t decoding_ = 0;  // the decodes the workers are running
    bool closing_ = false;      // no more work: the workers end
    std::condition_variable decoded_;
    std::vector<Slot> slots_;
    std::size_t next_ = 0;  // the next preview a worker takes
    std::size_t end_ = 0;   // the previews from here are not wanted
    std::vector<JoiningThread> workers_;
};

}  // namespace vml::crop_parts
