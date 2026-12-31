// Shared comparison runner for both GUI and CLI: resets GPU decoder trust,
// re-plans cached entries with updated black bars, prefetches black bars and
// reference fingerprints for queued videos, executes jobs (job_runner.h) with
// per-video cancel tokens for --video-timeout, verifies frame counts on short
// runs, and persists results via Session's write queue.
// CLI runs synchronously via run_comparisons; GUI runs asynchronously via ComparisonRun.
#pragma once

#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <variant>
#include <vector>

#include "vml/analysis_request.h"
#include "vml/cancel.h"
#include "vml/ffmpeg_run.h"
#include "vml/ffmpeg_tools.h"
#include "vml/run_events.h"
#include "vml/run_record.h"
#include "vml/settings.h"
#include "vml/task_plan.h"
#include "vml/video.h"
#include "vml/vmaf_job.h"

namespace vml {

class Session;

// Cache destination and identity metadata for store_result (metric_cache.h).
struct SaveTarget {
    std::filesystem::path folder;  // Root saved-results cache folder.
    // Media file whose size and mtime detect file replacement (e.g., remux path).
    std::filesystem::path test;
    ComparisonRecipe recipe;
    std::string label;
    std::vector<MetricRequestSpec> metrics;
};

// Planned job paired with its optional cache target (std::nullopt with
// --no-save, raw references, or raw YUV inputs).
struct RunJob {
    VmafJob job;
    std::optional<SaveTarget> save;
};

// Cached result that still needs frame-count verification (frames_short set) or
// partial-range bitrate measurement, plus its optional re-save target.
struct SavedRun {
    std::shared_ptr<const ComparisonResult> result;
    std::optional<SaveTarget> save;
};

// Developer-tool fake run mode (dev_tools.h) for exercising UI states without
// reading media, invoking FFmpeg, or writing cache files.
enum class FakeRun : int { none, endless, failing };

struct RunRequest {
    std::vector<RunJob> jobs;
    RunEnvironment environment;
    // Combine Vship metrics into a single pass per video (CLI `--vship-pass one`).
    bool gpu_metrics_together = false;
    // Double GPU concurrency budget (Settings > GPU metrics). Ignored on small
    // integrated GPUs (known_small_integrated_gpu), which always serialize.
    bool more_gpu_metrics_at_once = false;
    // When fewer frames are scored than duration implies, scan files lacking
    // container frame counts from start to finish (frame_pairing.h).
    bool read_whole_files = false;
    // Cache folder for looking up saved packet bitrates (bitrate_store.h) when
    // computing partial-range bitrates (KI-31). Falls back to reading the
    // scored range's packets directly if absent. Empty disables lookup.
    std::filesystem::path saved_bitrate_folder;
    bool read_saved_bitrate = true;
    // Per-video active time limit in seconds (--video-timeout; pauses excluded).
    std::optional<double> video_timeout;
    FakeRun fake = FakeRun::none;
    // Cached runs to verify/backfill after active jobs complete.
    std::vector<SavedRun> saved;
};

// Events emitted during run_comparisons, tagged with the job's index in `request`.
namespace run_events {

struct JobStarted {
    std::size_t job = 0;
};
// Snapshot of a video's full progress state after each update.
struct VideoChanged {
    std::size_t job = 0;
    VideoState state;
};
struct JobScores {
    enum class Kind {
        so_far,        // Partial result from a completed task while other tasks continue.
        finished,      // Final result (including completed metrics from a cancelled run).
        partly_failed  // Some tasks failed; `result` holds the metrics that succeeded.
    };
    std::size_t job = 0;
    Kind kind = Kind::finished;
    std::shared_ptr<const ComparisonResult> result;
    // Populated for partly_failed: summary message, stderr tail, and per-metric failures.
    std::string message;
    std::string stderr_tail;
    MetricFailures failures;
    bool timed_out = false;  // Stopped by --video-timeout (JobTimedOut).
};
// Invalidates previously emitted JobScores(so_far) metrics when a task restarts
// (RunEvents::scores_withdrawn); corresponding cache files are deleted.
struct ScoresWithdrawn {
    std::size_t job = 0;
    std::vector<std::string> metrics;
};
struct JobFailed {
    std::size_t job = 0;
    std::string message;
    std::string stderr_tail;
    bool timed_out = false;
    FailureCause cause = FailureCause::other;
};
// Execution provenance (run_record.h), emitted right before the final
// JobScores/JobFailed (or as the only terminal event if cancelled before scoring).
struct JobFacts {
    std::size_t job = 0;
    std::shared_ptr<const RunFacts> facts;
};
// Emitted when --video-timeout expires; subsequent events for this job set `timed_out`.
struct JobTimedOut {
    std::size_t job = 0;
};
// Emitted when a JobScores result is persisted to `folder`.
struct ScoresSaved {
    std::size_t job = 0;
    std::filesystem::path folder;
};
struct SaveFailed {
    std::size_t job = 0;
    std::string error;
    // True when deleting invalidated scores (ScoresWithdrawn) failed after all
    // pending saves flushed; `error` lists the affected metric names.
    bool deleting = false;
};
// Emitted once when the run is cancelled.
struct RunCancelled {};
// Emitted once after active jobs finish, before verifying `count` cached runs.
struct CountingSaved {
    std::size_t count = 0;
};
// Updated frame-sync counts and/or partial-range bitrate (KI-31) for `saved`.
struct SavedCounted {
    std::size_t saved = 0;
    std::optional<FramesShort> counts;
    std::optional<long long> scored_bit_rate;
};

}  // namespace run_events

using RunEvent =
    std::variant<run_events::JobStarted, run_events::VideoChanged, run_events::JobScores, run_events::ScoresWithdrawn,
                 run_events::JobFailed, run_events::JobFacts, run_events::JobTimedOut, run_events::ScoresSaved,
                 run_events::SaveFailed, run_events::RunCancelled, run_events::CountingSaved, run_events::SavedCounted>;

// Thread-safe event callback invoked from CPU/GPU worker lanes, the timeout
// watcher (JobTimedOut), the write queue (ScoresSaved/SaveFailed), and the
// calling thread (fatal run failures and deferred delete failures).
using RunEventSink = std::function<void(RunEvent)>;

// Executes all jobs in `request`, flushes cache writes, and returns when done
// or cancelled.
//
// Per-job event sequence:
//   JobStarted -> VideoChanged / JobScores(so_far) / ScoresWithdrawn -> JobFacts
//   followed by either:
//   - JobScores(finished | partly_failed) + ScoresSaved / SaveFailed (if saved);
//   - JobFailed (error or --video-timeout before any scores; JobTimedOut precedes it);
//   - nothing further if cancelled before producing scores (RunCancelled follows).
//
// Unstarted jobs emit JobFacts alone on cancellation, or JobFailed on fatal
// scheduler errors. Afterward, if not cancelled or failed, `request.saved` runs
// are verified on the calling thread (CountingSaved -> SavedCounted).
void run_comparisons(Session& session, RunRequest request, const RunEventSink& on_event, const CancelToken& cancel);

// Builds the RunEnvironment for `jobs` using `tools`. Probes hardware decoders
// only if at least one job may use GPU decoding (results are cached).
RunEnvironment run_environment(const ToolsStatus& tools, const std::vector<RunJob>& jobs);

// Thread-safe store of bitrates sampled asynchronously while a run is active;
// applied to newly produced results via VideoInfo::take_bit_rate.
class SampledRates {
public:
    void add(const VideoInfo& estimate);
    void apply(ComparisonResult& result) const;

private:
    mutable std::mutex mutex_;
    std::vector<VideoInfo> estimates_;
};

// Runs run_comparisons on a dedicated background thread for non-blocking
// callers (GUI). Validates FFmpeg from `settings` first (skipped for FakeRun)
// and fails all jobs cleanly if FFmpeg is unusable.
class ComparisonRun {
public:
    // Starts the run immediately. `on_event` fires from worker threads; `on_end`
    // fires once from the run thread after all cache writes complete.
    ComparisonRun(Session& session, const Settings& settings, RunRequest request, RunEventSink on_event,
                  std::function<void()> on_end);
    ComparisonRun(const ComparisonRun&) = delete;
    ComparisonRun& operator=(const ComparisonRun&) = delete;
    // Joins the run thread (call cancel() first to avoid waiting for active jobs).
    ~ComparisonRun();

    // Safe to call from any thread; each transition is logged.
    void cancel();
    void pause();
    void resume();
    void rate_sampled(const VideoInfo& estimate);
    // Blocks until the run thread finishes (after `on_end` returns).
    void wait();

    // Valid after `on_end`; empty if FFmpeg check failed or FakeRun was used.
    const RunEnvironment& environment() const { return environment_; }

private:
    void run(Session& session, const Settings& settings, RunRequest request);

    const RunEventSink on_event_;
    const std::function<void()> on_end_;
    CancelToken cancel_;
    SampledRates rates_;
    RunEnvironment environment_;  // Written on the run thread before any job starts.
    std::thread thread_;          // Declared last so all members initialize first.
};

// Dry-run / plan preview helpers backed by job_runner.h.
namespace comparison_preview {

std::vector<PassPlacement> passes(const VmafJob& job, bool together, int capacity);
void replan_saved_crops(std::vector<VmafJob>& jobs, const std::string& ffmpeg, const CancelToken& cancel);
CropPair crops(const VmafJob& job, const std::string& ffmpeg, const CancelToken& cancel);

}  // namespace comparison_preview

}  // namespace vml
