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

#include <array>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "vml/cancel.h"
#include "vml/device.h"
#include "vml/ffmpeg_run.h"
#include "vml/frame_pairing.h"
#include "vml/gpu_share.h"
#include "vml/gpu_vmaf.h"
#include "vml/isolated.h"
#include "vml/options.h"
#include "vml/results.h"
#include "vml/run_errors.h"
#include "vml/run_record.h"
#include "vml/task_kinds.h"
#include "vml/video.h"
#include "vml/vship_run.h"

namespace vml {

// Videos in progress at once. A video's CPU and GPU tasks run in separate
// queues (the CPU's one task at a time, the GPU's side by side while they fit
// one GPU pass), so one queue can run ahead of the
// other, but not without limit: each video in progress has a line of its
// own (the window's progress rows), and the list is still worked through
// in order.
inline constexpr std::size_t max_videos_in_flight = 3;

// The part of a video's metrics that one program calculates in one place.
struct MetricTask {
    TaskKind kind = TaskKind::ffmpeg;
    std::vector<std::string> metric_keys;  // in the registry's order
    // Why metrics of the GPU's are here, on the CPU: a check of the GPU
    // failed (scores_on_gpu). Said as the task starts, as a GPU failure is.
    std::vector<std::string> fallbacks{};
    // Of the GPU's task's metric_keys: PSNR, SSIM, XPSNR and HDR VMAF, scored
    // in the app beside the GPU's metrics from the same decode of each video
    // (plan_tasks's share_decode), and shown as the CPU's metrics; HDR VMAF,
    // whose features the GPU calculates there, as the GPU's.
    std::vector<std::string> cpu_beside{};
    // Of a CPU task: its VMAF, NEG or v1 runs on the CPU, so the metrics that follow VMAF's place (CAMBI,
    // CIEDE2000, VMAF YUV's U and V, HDR VMAF's features) do too, also in the tasks split from it (plan_tasks).
    bool vmaf_on_cpu = false;
    // Whether it calculates a metric that has a GPU route on the CPU (heavy_cpu_unit in job_runner.cpp): a
    // video runs one such task at a time, in either queue (Scheduler::take_next).
    bool heavy_cpu = false;
    // Of an "ffmpeg" task: it holds only the Vulkan engine's CPU-route metrics (CIEDE2000, CAMBI, MS-SSIM, MS-SSIM
    // YUV: engine_takes_cpu_metric), a GPU task of their own (plan_tasks). It waits in the GPU's queue, and runs
    // beside the video's other GPU tasks where they fit one pass (gpu_cost).
    bool engine_lane = false;
    // Of a task in the GPU's queue: what it takes of a GPU pass (gpu_share.h), from its metrics and the size
    // compared at. The GPU's queue starts a video's tasks side by side while they fit (Scheduler::take_next).
    GpuCost gpu_cost{};
    // Of its CPU-route metrics (metric_keys and cpu_beside), those the plan sends to the GPU: the engine lane's,
    // and VMAF YUV's U and V where VMAF's place is the Vulkan engine. The run line counts them as GPU metrics until
    // the task's scorer says where they run (TaskSnapshot::gpu_keys).
    std::vector<std::string> gpu_planned{};

    // Whether it waits in the GPU's queue rather than the CPU's (engine_lane's too).
    bool on_gpu() const { return kind == TaskKind::gpu_vmaf || kind == TaskKind::perceptual; }

    // Whether it calculates SSIMULACRA2, Butteraugli or CVVDP.
    bool perceptual() const { return kind == TaskKind::perceptual || kind == TaskKind::perceptual_cpu; }
};

// What this PC's GPU checks answered, for the plan of a video's tasks and for its runs, which score where the plan
// counted: where the metrics that follow VMAF's place run when VMAF is set to the GPU (engine_place, ffmpeg_run.h),
// and whether the video's Vship build has a GPU (detect_vship_device), without which SSIMULACRA2 and Butteraugli set
// to the GPU run on the CPU. An answer not asked for (plan_gpu_answers) is planned as the GPU taking them: `engine`
// unset (each run then asks the check itself), `vship` true. `vmaf`: what scores VMAF here (gpu_vmaf_backend), where
// already asked; unset, plan_tasks asks the check itself (plan_gpu_answers leaves it so: a failed check the window
// asks again, forget_failed_gpu_vmaf_probe, then reaches the plan).
struct GpuAnswers {
    std::optional<EnginePlace> engine;
    bool vship = true;
    std::optional<GpuVmafBackend> vmaf;
};

// Whether a plan of `metric_keys` asks gpu_vmaf_backend: VMAF set to the GPU, with a metric that follows its
// engine (follows_vulkan_engine; the window checks the GPU first, so that planning never waits for a probe).
bool plan_asks_vulkan_engine(const VmafOptions& options, const std::vector<std::string>& metric_keys);

// The GPU answers a plan of `metric_keys` needs, asked under gpu_probes_token() (kept answers: probing only the
// first time), the others left true.
GpuAnswers plan_gpu_answers(const VmafOptions& options, const std::vector<std::string>& metric_keys,
                            const PerceptualBackends& perceptual_backends);

// The GPU checks a run's plans read, so that both programs ask them before planning, all at once (each starts a
// process of its own, of up to seconds: VMAF v1's takes 4.5 s on an RTX 5090 with no answer kept), and planning
// never waits for a probe: the Vship builds whose GPU SSIMULACRA2 and Butteraugli set to the GPU, or CVVDP (Vship
// only), ask for; VMAF's check for VMAF or VMAF NEG on the GPU, or a metric that follows its engine
// (plan_asks_vulkan_engine); VMAF v1's for VMAF v1 on the GPU. Which decoders FFmpeg and the GPUs have is not one:
// callers ask it themselves (DecodingCapabilities::remembered keeps no failed answer, so a "ready" test of it could
// wait forever).
struct GpuChecks {
    std::set<VshipBuild> vship;
    bool vmaf = false;
    bool v1 = false;
    bool gpu_kind = false;  // whether the GPU is a small integrated one (small_integrated_gpu): any GPU metric
};
GpuChecks gpu_checks_for(const VmafOptions& options, const std::vector<std::string>& metric_keys,
                         const PerceptualBackends& perceptual_backends);
// `more`'s checks added to `into`'s: a run of several videos.
void add(GpuChecks& into, const GpuChecks& more);
// What a run's children started ahead warm up (ChildrenAhead, isolated.h) for a video: the GPU's Vulkan driver for a
// metric on the GPU (checks.gpu_kind). `into` gets a video's more: a run of several.
void add_child_warm_up(ChildWarmUp& into, const GpuChecks& checks);
// Whether every check `checks` has is answered and kept: a failure of VMAF's a minute old is not (stale_failure,
// gpu_vmaf.h), as it may pass now.
bool gpu_checks_ready(const GpuChecks& checks);
// Runs `checks` together under gpu_probes_token() and returns when every one has answered (a kept answer at once).
// A stale failure of VMAF's check is checked again.
void run_gpu_checks(const GpuChecks& checks);

// What plan_tasks plans a video's tasks from: its two videos, the options and metrics asked for, where SSIMULACRA2
// and Butteraugli are set to run (the CPU or the GPU), the saved scores the run keeps, whether the GPU's pass may score
// the CPU's metrics from its own decode, and the GPU checks' answers.
struct PlanInputs {
    const VideoInfo& source;
    const VideoInfo& test;
    const VmafOptions& options;
    const std::vector<std::string>& metric_keys;
    const PerceptualBackends& perceptual_backends;
    const MetricResultSet& saved;
    bool share_decode = false;
    GpuAnswers gpu;
};

// The tasks a video's metrics (`metric_keys`) are calculated in (the Python
// app's JobRun._by_place), each in one place: FFmpeg's metrics in one task
// on the CPU, less VMAF, NEG and VMAF v1 where the GPU scores them
// (scores_on_gpu), which make a task of their own on the GPU (in the same
// FFmpeg as PSNR, SSIM and XPSNR they would go at those metrics' pace); and
// SSIMULACRA2, Butteraugli and CVVDP in Vship's task on the GPU, less
// SSIMULACRA2 and Butteraugli set to the CPU (`perceptual_backends`), which
// make a task of their own on the CPU. `options.model` is the run's model=
// value; `options.model_v1` is empty while VMAF v1's Auto is not resolved.
//
// Each metric with a saved score the run keeps (`saved`) is left out, and
// the others are calculated where they would be with it: a missing VMAF, NEG
// or v1 goes where the whole family would (the CPU's task keeps that place
// as it runs: JobRun::execute_task), never calculating a saved one again.
//
// With `share_decode` (shares_decode, ffmpeg_run.h), PSNR, SSIM and XPSNR
// left to run on the CPU beside VMAF on the GPU join the GPU's task
// (MetricTask::cpu_beside), which scores both from one decode of each video
// rather than the CPU decoding a video once for each task.
//
// A metric that has a GPU route but runs on the CPU (heavy_cpu_unit in job_runner.cpp: set to the CPU, or
// `gpu` says the GPU cannot take it) is heavy in CPU time and memory there: no task calculates two of them. The
// CPU's task keeps the first with the CPU-only metrics (PSNR, SSIM, ...), and each other one gets a task of its
// own; the GPU's task keeps at most one beside VMAF. Such tasks are heavy_cpu, which a video runs one at a time.
std::vector<MetricTask> plan_tasks(const PlanInputs& inputs);

// A video's planned `tasks` as a run takes them: unless `together` (Settings > GPU metrics: one pass), each Vship
// metric that fits a pass beside another of the video's GPU tasks in a task of its own, the rest of Vship's in one;
// each task of the GPU's queue with its gpu_cost at `width` x `height` (the size compared at); and those that run
// alone (over the run's pass `capacity`, gpu_run_capacity) after the others, which can then share a pass. At
// gpu_pass_alone (an integrated GPU) nothing shares a pass: Vship's metrics stay one task, all in their order.
std::vector<MetricTask> arrange_gpu_tasks(std::vector<MetricTask> tasks, bool together, int capacity, int width,
                                          int height);

// The Y plane, with its scores as calculated, of each PSNR YUV, PSNR YUV
// (MSE) and SSIM YUV in `asked` that `saved` has (its plane's or its plain
// metric's: saved_as), added to `kept` under the plane's key: what a run
// keeps (plan_tasks's `saved`) so that it calculates their U and V alone,
// PSNR or SSIM asked for or not.
void keep_exact_lumas(MetricResultSet& kept, const MetricResultSet& saved, const std::vector<std::string>& asked);

// What the CPU's task says of the metrics a failed check of the GPU sent it
// (`failures`, each metric's key and why): a note for each reason, with its
// metrics, of those calculated (`calculated`) only: a saved score moved
// nowhere.
std::vector<std::string> fallback_notes(const std::vector<std::pair<std::string, std::string>>& failures,
                                        const std::vector<std::string>& calculated);

// One video to compare with its source, with what to calculate.
struct VmafJob {
    VideoInfo source_info;
    VideoInfo distorted_info;
    VmafOptions options;
    // Replaces the result's `distorted` path; none keeps distorted_info's.
    std::optional<std::filesystem::path> result_distorted_path;
    std::vector<std::string> metric_keys;  // the metrics asked for
    std::vector<MetricTask> tasks;         // which calculate them (plan_tasks)
    PerceptualBackends perceptual_backends;
    CvvdpSettings cvvdp;  // the display CVVDP models
    // The saved result, where the run keeps some of its scores, and those
    // scores (the Python app's cached_result and cached_metrics): they fill
    // in what the run does not calculate, and a new score replaces a saved
    // one. With every metric FFmpeg or the GPU's VMAF would calculate saved,
    // the saved result is the base.
    std::optional<ComparisonResult> cached_result;
    MetricResultSet cached_metrics;
    // The video's name in the log: its file's name without the extension
    // (the Python app's VmafJob.label).
    std::string label;
    // Whether its tasks share one decode of each video (plan_tasks's
    // share_decode), for a plan made anew (calculate_saved_scores_of_other_bars).
    bool share_decode = false;
    // The GPU answers its tasks were planned with (plan_tasks's `gpu`), for a plan made anew.
    GpuAnswers gpu_answers;
};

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

// The state of one of a video's tasks, for its run line (run_line.h).
struct TaskSnapshot {
    TaskKind kind = TaskKind::ffmpeg;
    std::vector<std::string> metric_keys;
    // Where it is shown: the queue it waits in, but the CPU for MetricTask::engine_lane's, a CPU-route task in the
    // GPU's queue whose metrics are shown as the GPU's once its scorer says so (gpu_keys). gpu_queue is the queue.
    Device lane = Device::cpu;
    // The metrics the CPU is calculating since VMAF on the GPU failed; the
    // progress figures are then theirs.
    std::vector<std::string> cpu_keys;
    // Of the metrics it calculates on the CPU, those the GPU calculates in
    // the same pass (CIEDE2000, CAMBI and MS-SSIM, as its CPU scorers say:
    // StatusKind::metrics_on_gpu): shown as GPU metrics.
    std::vector<std::string> gpu_keys;
    std::vector<std::string> done_keys;  // the metrics it has scores for
    // The metrics of each of its passes, in order: Vship's as planned, then
    // as each starts, with any retry after the others; any other task's
    // metrics as one pass.
    std::vector<std::vector<std::string>> passes;
    // The pass under way: its number, how many there are, and the task's
    // progress count when it started, from which the pass's own is counted.
    std::optional<std::array<long long, 3>> phase;
    long long current = 0;
    long long total = 0;
    double fps = 0.0;
    TaskStatus state = TaskStatus::starting;  // any but queued
    std::optional<Device> waiting_for;        // what a waiting task waits for
    RunStatus step;                           // its latest status
    // The last decode plan its statuses named: where it decodes each video,
    // for the window's "Decoder: ...". A video vvdec-vulkan decodes has
    // vvdec_decoder here, which is not one of FFmpeg's decoders: this copy is
    // only for showing.
    std::optional<HardwareDecoding> decode;
    // The CPU metrics scored beside the next snapshot's pass (MetricTask::cpu_beside), from the same task: those
    // of them the GPU calculates (gpu_keys) are in that pass.
    bool beside = false;
    // It is in the GPU's queue: while it runs it holds the video's GPU turn, even with its metrics on the CPU (the
    // engine's task, lane "cpu", or one the CPU took over).
    bool gpu_queue = false;
};

// The metrics that failed in a video whose other metrics finished: each
// metric's key with why it failed.
using MetricFailures = std::vector<std::pair<std::string, std::string>>;

// The events a run reports, each on the thread of the lane it happens on.
// The index is the job's in the list. An event left empty is not reported.
//
// Every event is sent with the video's lock held (JobRun's mutex), but
// `cancelled` when the whole run ends (the two "Not an event" questions at
// the end are asked without it). So a receiver must be quick, the video's
// other tasks wait for it, and must not call back into the run. The lock
// also keeps a video's events in order across its tasks' threads: a
// result_updated (a result so far) comes before the job_finished of the
// whole video, so a receiver that saves each never saves a partial result
// over the full one. Sending the events after unlocking would need another
// guard of that order.
struct RunEvents {
    std::function<void(std::size_t index)> job_started;
    // The state of each of the video's tasks (TaskSnapshot), in its tasks'
    // order, whenever one changes.
    std::function<void(std::size_t index, const std::vector<TaskSnapshot>& tasks)> task_progress;
    // The video's result. Also sent, with the metrics that had finished, for
    // a video a cancel stopped after some of them finished.
    std::function<void(std::size_t index, const ComparisonResult& result)> job_finished;
    // Why the video failed, and the end of the tool's error output.
    // `cause`: what the error that failed it says by its type (run_errors.h).
    std::function<void(std::size_t index, const std::string& message, const std::string& stderr_tail,
                       FailureCause cause)>
        job_failed;
    // Some of the video's tasks failed and the others finished: the finished
    // metrics are the result.
    std::function<void(std::size_t index, const ComparisonResult& result, const std::string& message,
                       const std::string& stderr_tail, const MetricFailures& failures)>
        job_partially_failed;
    // The video's result so far, sent when one of its tasks finishes while
    // another still runs, so that it is kept if the rest is lost.
    std::function<void(std::size_t index, const ComparisonResult& result)> result_updated;
    // The run was cancelled. Sent once, however many videos it stopped.
    std::function<void()> cancelled;
    // How the video's run went (run_record.h): its settings, how each metric
    // came out, and each pass's decoders and times. Sent once for every
    // video, just before its result or failure, and for a video a cancel
    // stopped before it had any result, which gets no other event.
    std::function<void(std::size_t index, const RunFacts& facts)> job_facts;
    // Not an event: counts a video's frames (frame_pairing.h), asked as a
    // video ends only when its run of the whole videos scored fewer frame
    // pairs than their lengths hold, to tell whether their frames were paired
    // out of step. Left empty, the result says only that they may have been
    // (FramesShort, uncounted).
    FrameCounter count_frames;
    // Not an event: the bits per second of the test video's frames [first,
    // end) (its own numbers), from its packets (bd_rate_report.h's
    // part_bit_rate), asked as a video ends whose scores are of a part of it
    // (scored_test_frames), so that BD-rate can rate them (KI-31). Nothing
    // where they cannot be read; left empty, such scores have no rate.
    std::function<std::optional<long long>(const VideoInfo& test, long long first, long long end,
                                           const CancelToken& cancel)>
        part_bit_rate;
};

// Calculates one task: `options` are the job's, with only the task's
// metrics turned on. run_vmaf in the app; a stand-in in the tests.
using TaskRunner = std::function<ComparisonResult(const VmafJob& job, const VmafOptions& options,
                                                  const ProgressCallback& on_progress,
                                                  const StatusCallback& on_status, const CancelToken& cancel)>;

// A task's FFmpeg run as the window and the command line make it (their
// TaskRunner): a resolution test's (run_resample_test), whose test video is
// made from the source during the run, else run_vmaf with the job's videos.
ComparisonResult run_job_task(const RunEnvironment& environment, const VmafJob& job, const VmafOptions& options,
                              const ProgressCallback& on_progress, const StatusCallback& on_status,
                              const CancelToken& cancel);

// Calculates one perceptual task's metrics (`keys`) for a video, reporting
// through `hooks`, the GPU's metrics in one pass when `together`:
// run_perceptual_task in the app; a stand-in in the tests.
using PerceptualRunner = std::function<PerceptualTaskOutput(const VmafJob& job, const std::vector<std::string>& keys,
                                                            bool together, const PerceptualHooks& hooks,
                                                            const CancelToken& cancel)>;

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

    // Stops job `index` alone, its tasks ended at once, from any thread at
    // any time: the run goes on. Without a result it fails ("Stopped"); with
    // one, its finished metrics are kept, those stopped failed.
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
