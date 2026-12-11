// Runs the metrics of a list of videos, as the Python app's job queue runs
// them (vmaf_app/core/job_runner.py). Terms used here, as there:
// - a job is one video to compare with its source (VmafJob);
// - a task is the part of a video's metrics that one program calculates in
//   one place: FFmpeg's metrics on the CPU (PSNR, SSIM and XPSNR in the app
//   among them), VMAF on the GPU, Vship's metrics (SSIMULACRA2,
//   Butteraugli, CVVDP) on the GPU in one or more passes, or SSIMULACRA2
//   and Butteraugli set to the CPU, by the app's own engines;
// - a lane is a thread that runs one task at a time. The CPU's queue has one
//   lane (a task there already uses every core), and so has the GPU's.
//
// run_jobs takes the list of videos and runs each video's tasks in the CPU's
// and the GPU's queues, in list order, and reports what happens through
// RunEvents. A JobScheduler does the same. A run is cancelled, paused and
// resumed through its CancelToken.
#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "vml/cancel.h"
#include "vml/ffmpeg_run.h"
#include "vml/options.h"
#include "vml/perceptual.h"
#include "vml/planned_gpu_checks.h"
#include "vml/results.h"
#include "vml/run_events.h"
#include "vml/task_plan.h"
#include "vml/task_snapshot.h"
#include "vml/vmaf_job.h"

namespace vml {

// Videos in progress at once. A video's CPU and GPU tasks run in separate
// queues (the CPU's one task at a time, the GPU's side by side while they fit
// one GPU pass), so one queue can run ahead of the
// other, but not without limit: each video in progress has a line of its
// own (the window's progress rows), and the list is still worked through
// in order.
inline constexpr std::size_t max_videos_in_flight = 3;

// Before a run: each job that keeps saved scores beside those it calculates
// (cached_metrics) but whose saved crops are not those its run cuts (a
// black-bar rule changed since they were saved, say) is planned anew to
// calculate them too, in this run, rather than leave them out of its result
// (JobRun::saved_scores_fit). The crops are found as the run's tasks find
// them, with `ffmpeg` (resolve_crops, source_own_crop), which keeps the bars
// found for the tasks. A job whose crops cannot be found is left as planned:
// its run says why. Stops at a cancel.
void calculate_saved_scores_of_other_bars(std::vector<VmafJob>& jobs, const std::string& ffmpeg,
                                          const CancelToken& cancel);

// The crops `job`'s run cuts, found as its tasks find them, with `ffmpeg`
// (resolve_crops; source_own_crop for a resolution test), which keeps the
// bars detected for its tasks: they then take that answer, or wait for it
// while it is being found, rather than detect the bars again. Throws what
// those throw.
CropPair job_crops(const VmafJob& job, const std::string& ffmpeg, const CancelToken& cancel);

// A task's FFmpeg run as the window and the command line make it (their
// TaskRunner): a resolution test's (run_resample_test), whose test video is
// made from the source during the run, else run_vmaf with the job's videos.
ComparisonResult run_job_task(const RunEnvironment& environment, const VmafJob& job, const VmafOptions& options,
                              const ProgressCallback& on_progress, const StatusCallback& on_status,
                              const CancelToken& cancel);

// Runs every job's tasks and returns once all are done or the run is
// cancelled: the CPU's tasks on one lane, one at a time (each already uses
// every core), the GPU's on a lane of its own, a video's side by side while
// they fit one GPU pass (gpu_share.h), each queue in list order, with at
// most max_videos_in_flight videos in progress at once. A failed task leaves
// the video's other tasks to finish. Each video's tasks run on a child of
// `cancel` (CancelToken::child), given to `runner` and `perceptual`. `runner`
// calculates FFmpeg's and VMAF's tasks, `perceptual` the perceptual ones,
// Vship's GPU metrics in one task and pass when `gpu_metrics_together`
// (the command line's --vship-pass one), and otherwise one task each
// (arrange_gpu_tasks). A GPU pass holds tasks within `gpu_capacity`
// (gpu_run_capacity).
void run_jobs(const std::vector<VmafJob>& jobs, const RunEvents& events, const TaskRunner& runner,
              const PerceptualRunner& perceptual, bool gpu_metrics_together, int gpu_capacity,
              const CancelToken& cancel);

// run_jobs for jobs without perceptual tasks, at gpu_pass_capacity.
void run_jobs(const std::vector<VmafJob>& jobs, const RunEvents& events, const TaskRunner& runner,
              const CancelToken& cancel);

// A run of run_jobs (the Python app's JobScheduler) that owns its jobs, so
// that their saved scores can be checked against the run's black bars
// before it starts.
class JobScheduler {
public:
    JobScheduler(std::vector<VmafJob> jobs, RunEvents events, TaskRunner runner, PerceptualRunner perceptual,
                 bool gpu_metrics_together, int gpu_capacity, CancelToken cancel);
    ~JobScheduler();
    JobScheduler(const JobScheduler&) = delete;
    JobScheduler& operator=(const JobScheduler&) = delete;

    // Runs every job's tasks, as run_jobs does, once.
    void run();

    // Stops job `index` alone, as it takes longer than it may, its tasks
    // ended at once, from any thread at any time: the run goes on. Without a
    // result it fails ("Stopped at the time limit"); with one, its finished
    // metrics are kept, those stopped failed.
    void cancel_job(std::size_t index);

    // calculate_saved_scores_of_other_bars for its jobs, under its cancel: before run.
    void calculate_saved_scores_of_other_bars(const std::string& ffmpeg);

    // Its jobs, as planned anew: they change no more once run has begun.
    const std::vector<VmafJob>& jobs() const;

private:
    struct Parts;
    std::unique_ptr<Parts> parts_;
};

}  // namespace vml
