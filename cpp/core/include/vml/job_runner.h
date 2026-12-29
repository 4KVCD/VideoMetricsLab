// Multi-video metric scheduler. Terminology:
// - job: one video comparison against its source (VmafJob).
// - task: one cohesive metric pass (CPU libvmaf/FFmpeg, GPU VMAF, Vship GPU
//   pass, or CPU SSIMULACRA2/Butteraugli).
// - lane: worker thread draining either the CPU queue (1 task at a time) or
//   the GPU queue (concurrent tasks within GPU capacity).
//
// run_jobs() and JobScheduler execute jobs in list order, reporting lifecycle
// events through RunEvents and honoring cancel/pause via CancelToken.
#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "vml/cancel.h"
#include "vml/ffmpeg_run.h"
#include "vml/options.h"
#include "vml/direct_metrics.h"
#include "vml/planned_gpu_checks.h"
#include "vml/results.h"
#include "vml/run_events.h"
#include "vml/task_plan.h"
#include "vml/vmaf_job.h"

namespace vml {

// Maximum number of videos allowed in flight concurrently across the CPU and
// GPU queues so progress stays ordered and bounded.
inline constexpr std::size_t max_videos_in_flight = 3;

// Initial pass placement before runtime memory or decoder fallbacks.
using PassPlacement = std::vector<std::pair<std::string, Device>>;
std::vector<PassPlacement> preview_passes(const VmafJob& job, bool together, int capacity);

// Pre-run pass: resolves black-bar crops for jobs carrying cached metrics and
// re-plans any cached metrics whose saved crops no longer match the current
// crops so they are recalculated instead of dropped. Stops on cancel.
void calculate_saved_scores_of_other_bars(std::vector<VmafJob>& jobs, const std::string& ffmpeg,
                                          const CancelToken& cancel);

// Resolves and caches the black-bar crops for `job` (resolve_crops or
// source_own_crop for resolution tests) so subsequent tasks reuse them.
CropPair job_crops(const VmafJob& job, const std::string& ffmpeg, const CancelToken& cancel);

// Dispatches a single non-perceptual task (run_resample_test or run_vmaf).
ComparisonResult run_job_task(const RunEnvironment& environment, const VmafJob& job, const VmafOptions& options,
                              const ProgressCallback& on_progress, const StatusCallback& on_status,
                              const CancelToken& cancel);

// Dispatches any MetricTask (FFmpeg, GPU VMAF, Vship, CPU perceptual, Structural) through one interface.
ComparisonResult run_scoring_task(const RunEnvironment& environment, const VmafJob& job, const MetricTask& task,
                                  const VmafOptions& options, bool together, const TaskHooks& hooks,
                                  const CancelToken& cancel);

// Executes all jobs across CPU and GPU queues using a unified ScoringRunner.
void run_jobs(const std::vector<VmafJob>& jobs, const RunEvents& events, const ScoringRunner& runner,
              bool gpu_metrics_together, int gpu_capacity, const CancelToken& cancel);

// Executes all jobs across CPU and GPU queues (up to max_videos_in_flight
// videos concurrently), isolating task failures per metric. `gpu_metrics_together`
// merges Vship GPU metrics into one pass (`--vship-pass one`); `gpu_capacity`
// caps concurrent GPU pass weight.
void run_jobs(const std::vector<VmafJob>& jobs, const RunEvents& events, const TaskRunner& runner,
              const DirectTaskRunner& perceptual, bool gpu_metrics_together, int gpu_capacity,
              const CancelToken& cancel);

// Convenience overload for non-perceptual jobs at default gpu_pass_capacity.
void run_jobs(const std::vector<VmafJob>& jobs, const RunEvents& events, const TaskRunner& runner,
              const CancelToken& cancel);

// Stateful wrapper around run_jobs() owning the job list so pre-run crop
// checks and per-job timeout cancellation can be applied.
class JobScheduler {
public:
    JobScheduler(std::vector<VmafJob> jobs, RunEvents events, ScoringRunner runner, bool gpu_metrics_together,
                 int gpu_capacity, CancelToken cancel);
    JobScheduler(std::vector<VmafJob> jobs, RunEvents events, TaskRunner runner, DirectTaskRunner perceptual,
                 bool gpu_metrics_together, int gpu_capacity, CancelToken cancel);
    ~JobScheduler();
    JobScheduler(const JobScheduler&) = delete;
    JobScheduler& operator=(const JobScheduler&) = delete;

    // Runs all jobs once (blocking until complete or cancelled).
    void run();

    // Cancels only job `index` (e.g., on per-job timeout) from any thread while
    // keeping other jobs running; preserves any already-finished metrics.
    void cancel_job(std::size_t index);

    // Runs calculate_saved_scores_of_other_bars() on the owned jobs before run().
    void calculate_saved_scores_of_other_bars(const std::string& ffmpeg);

    // Owned job list (immutable once run() begins).
    const std::vector<VmafJob>& jobs() const;

private:
    struct Parts;
    std::unique_ptr<Parts> parts_;
};

}  // namespace vml
