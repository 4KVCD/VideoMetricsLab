// Run lifecycle callbacks (RunEvents) and injectable task runner signatures
// for job_runner.h.
#pragma once

#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "vml/cancel.h"
#include "vml/ffmpeg_run.h"
#include "vml/frame_pairing.h"
#include "vml/options.h"
#include "vml/perceptual.h"
#include "vml/results.h"
#include "vml/run_errors.h"
#include "vml/run_record.h"
#include "vml/video_state.h"
#include "vml/video.h"
#include "vml/vmaf_job.h"
#include "vml/vship_run.h"

namespace vml {

// Per-metric failure list ({metric_key, reason}) for partially failed jobs.
using MetricFailures = std::vector<std::pair<std::string, std::string>>;

// Lifecycle callbacks and helper queries invoked by job_runner.h on worker
// threads (indexed by job position). All callbacks except `cancelled`,
// `count_frames`, and `part_bit_rate` fire while holding the job's mutex to
// preserve event ordering (e.g., result_updated before job_finished); handlers
// must be fast and must not re-enter the scheduler.
struct RunEvents {
    std::function<void(std::size_t index)> job_started;
    // Full VideoState snapshot after each state transition.
    std::function<void(std::size_t index, const VideoState& state)> video_state;
    // Final result (also emitted with completed metrics if cancelled mid-job).
    std::function<void(std::size_t index, const ComparisonResult& result)> job_finished;
    // Whole-job failure with message, stderr tail, and typed FailureCause.
    std::function<void(std::size_t index, const std::string& message, const std::string& stderr_tail,
                       FailureCause cause)>
        job_failed;
    // Partial completion where some tasks succeeded and others failed.
    std::function<void(std::size_t index, const ComparisonResult& result, const std::string& message,
                       const std::string& stderr_tail, const MetricFailures& failures)>
        job_partially_failed;
    // Intermediate result emitted as each task finishes so partial progress can be saved.
    std::function<void(std::size_t index, const ComparisonResult& result)> result_updated;
    // Invalidates previously emitted partial scores when a task retries on CPU after GPU distrust.
    std::function<void(std::size_t index, const MetricResultSet& scores)> scores_withdrawn;
    // Emitted once when the run is cancelled.
    std::function<void()> cancelled;
    // Per-video RunFacts emitted once right before completion/failure (or on early cancel).
    std::function<void(std::size_t index, const RunFacts& facts)> job_facts;
    // Query (called under lock; must not block): historical seconds/frame for ETA estimates.
    std::function<std::optional<double>(const PassState& pass, long long pixels)> recorded_speed;
    // Query (unlocked): counts video frames when a full-length run scores fewer pairs than expected.
    FrameCounter count_frames;
    // Query (unlocked): computes partial-range test bitrate (bps) for ranged/lead BD-rates.
    std::function<std::optional<long long>(const VideoInfo& test, long long first, long long end,
                                           const CancelToken& cancel)>
        part_bit_rate;
};

// Executes one FFmpeg/VMAF/CPU task (production: run_job_task; tests: mock).
using TaskRunner = std::function<ComparisonResult(const VmafJob& job, const VmafOptions& options,
                                                  const ProgressCallback& on_progress,
                                                  const StatusCallback& on_status, const CancelToken& cancel)>;

// Executes one perceptual task (production: run_perceptual_task; tests: mock).
using PerceptualRunner = std::function<PerceptualTaskOutput(const VmafJob& job, const std::vector<std::string>& keys,
                                                            bool together, const PerceptualHooks& hooks,
                                                            const CancelToken& cancel)>;

// Callbacks for a unified scoring task (FFmpeg, GPU VMAF, HDR VMAF, Vship, CPU perceptual, Structural).
struct TaskHooks {
    ProgressCallback on_progress;
    StatusCallback on_status;
    // Partial pass result emitted mid-task by multi-pass scorers (e.g. Vship).
    std::function<void(const ComparisonResult&)> on_pass_done;
    std::function<void()> on_scores_dropped;
    std::function<void(int number, int count, const std::vector<std::string>& keys)> on_pass;
    std::function<void(const std::vector<std::string>& keys)> on_cpu;
};

// Unified task executor for any MetricTask (FFmpeg, GPU VMAF, Vship, CPU perceptual, Structural).
using ScoringRunner = std::function<ComparisonResult(const VmafJob& job, const MetricTask& task,
                                                     const VmafOptions& options, bool together, const TaskHooks& hooks,
                                                     const CancelToken& cancel)>;

}  // namespace vml
