// A video's metrics planned into tasks (job_runner.h's terms): which program
// calculates each, where, and what each takes of a GPU pass.
#pragma once

#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "vml/device.h"
#include "vml/ffmpeg_run.h"
#include "vml/gpu_share.h"
#include "vml/gpu_vmaf.h"
#include "vml/metrics.h"
#include "vml/options.h"
#include "vml/results.h"
#include "vml/run_status.h"
#include "vml/task_kinds.h"
#include "vml/video.h"

namespace vml {

// Whether Vship on the GPU calculates metric `key`, or the app's own engine on the CPU.
inline bool is_vship_or_cpu(const std::string& key) { return scorer_of(key) == MetricScorer::vship_or_cpu; }

// The part of a video's metrics that one program calculates in one place.
struct MetricTask {
    TaskKind kind = TaskKind::ffmpeg;
    std::vector<std::string> metric_keys;  // in the registry's order
    // Why metrics of the GPU's are here, on the CPU: a check of the GPU
    // failed (scores_on_gpu). Said as the task starts, as a GPU failure is.
    std::vector<FallbackNote> fallbacks{};
    // Of the GPU's task's metric_keys: PSNR, SSIM, XPSNR and HDR VMAF, scored
    // in the app beside the GPU's metrics from the same decode of each video
    // (plan_tasks's share_decode), and shown as the CPU's metrics; HDR VMAF,
    // whose features the GPU calculates there, as the GPU's.
    std::vector<std::string> cpu_beside{};
    // Of the GPU's task's metric_keys: Vship's, which share_vmafs_pass has VMAF's pass score from the pictures it
    // decodes (GpuPlan::vship). Where that pass cannot after all, the tasks that stand by score them.
    std::vector<std::string> vship_beside{};
    // Of a task of Vship's whose metrics VMAF's task has in its vship_beside: those metrics. It scores what VMAF's
    // leaves of them: without metrics until then, and not queued before VMAF's task has ended
    // (JobRun::leave_to_vships_passes, queue_vships_passes).
    std::vector<std::string> stands_by_for{};
    int memory_beside_mb = 0;  // the GPU memory they take in VMAF's task
    bool stands_by() const { return !stands_by_for.empty(); }
    // Of the GPU's task: its pass may score Vship's metrics so (plan_tasks's share_vship, GpuAnswers::vship_beside).
    bool feeds_vship = false;
    // Of a CPU task: its VMAF, NEG or v1 runs on the CPU, so the metrics that follow VMAF's place (CAMBI,
    // CIEDE2000, VMAF YUV's U and V, HDR VMAF's features) do too, also in the tasks split from it (plan_tasks).
    bool vmaf_on_cpu = false;
    // Whether it calculates a metric that has a GPU route on the CPU (heavy_cpu_unit in task_plan.cpp): a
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
    // and VMAF YUV's U and V where VMAF's place is the Vulkan engine. The video's state has them on the GPU until
    // the task's scorer says where they run (MetricState::place).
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
// asks again, forget_failed_gpu_vmaf_probe, then reaches the plan). `vship_beside`: whether VMAF's pass may score
// Vship's metrics beside VMAF (MetricTask::feeds_vship): the Vulkan engine scores VMAF here, and Vship-fast has a GPU of a
// maker whose GPUs take both libraries in one process (GpuDecoder::feeds_two_libraries: NVIDIA and Intel so far). Where
// not, they keep tasks of their own beside VMAF's.
struct GpuAnswers {
    std::optional<EnginePlace> engine;
    bool vship = true;
    std::optional<GpuVmafBackend> vmaf;
    bool vship_beside = false;
};

// Whether a plan of `metric_keys` asks gpu_vmaf_backend: VMAF set to the GPU, with a metric that follows its
// engine (follows_vulkan_engine; the window checks the GPU first, so that planning never waits for a probe).
bool plan_asks_vulkan_engine(const VmafOptions& options, const std::vector<std::string>& metric_keys);

// The GPU answers a plan of `metric_keys` needs, asked under gpu_probes_token() (kept answers: probing only the
// first time), the others left true.
GpuAnswers plan_gpu_answers(const VmafOptions& options, const std::vector<std::string>& metric_keys,
                            const PerceptualBackends& perceptual_backends);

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
    bool share_vship = false;  // feeds_vship (metric_places.h)
};

// The tasks a video's metrics (`metric_keys`) are calculated in, each in one place: FFmpeg's metrics in one task on the
// CPU, less VMAF, NEG and VMAF v1 where the GPU scores them (scores_on_gpu), which make a task of their own on the GPU
// (in the same FFmpeg as PSNR, SSIM and XPSNR they would go at those metrics' pace); and SSIMULACRA2, Butteraugli and
// CVVDP in Vship's task on the GPU, less SSIMULACRA2 and Butteraugli set to the CPU (`perceptual_backends`), which make
// a task of their own on the CPU. `options.model` is the run's model= value; `options.model_v1` is empty while VMAF
// v1's Auto is not resolved.
//
// Each metric with a saved score the run keeps (`saved`) is left out, and
// the others are calculated where they would be with it: a missing VMAF, NEG
// or v1 goes where the whole family would (the CPU's task keeps that place
// as it runs: JobRun::execute_task), never calculating a saved one again.
//
// With `share_decode` (shares_decode, ffmpeg_run.h), PSNR, SSIM and XPSNR
// left to run on the CPU beside VMAF on the GPU join the GPU's task
// (MetricTask::cpu_beside), which scores both from one decode of each video
// rather than the CPU decoding a video once for each task. A slow one (a
// metric with a GPU route that runs on the CPU) does not: it has a task of the
// CPU's, with its own decoders, so that the GPU's passes never go at its pace.
//
// A metric that has a GPU route but runs on the CPU (heavy_cpu_unit in task_plan.cpp: set to the CPU, or
// `gpu` says the GPU cannot take it) is heavy in CPU time and memory there: no task calculates two of them. The
// CPU's task keeps the first with the CPU-only metrics (PSNR, SSIM, ...), and each other one gets a task of its
// own. Such tasks are heavy_cpu, which a video runs one at a time.
std::vector<MetricTask> plan_tasks(const PlanInputs& inputs);

// A video's planned `tasks` as a run takes them, in their order: each Vship metric in a task of its own, unless they
// run in one pass (`together`), and each task of the GPU's queue with its gpu_cost at `width` x `height` (the size
// compared at), `fps` and `deep` (gpu_task_cost).
std::vector<MetricTask> arrange_gpu_tasks(std::vector<MetricTask> tasks, bool together, int width, int height,
                                          double fps = 0, bool deep = true);

// `tasks`, arranged so, with Vship's metrics in VMAF's task, whose pass then decodes the videos once for all: where
// that pass can score them (MetricTask::feeds_vship) and the GPU shares its passes (`capacity` is not
// gpu_pass_alone). CVVDP, which scores every frame and whole seconds, only where VMAF's pass decodes those too
// (`cvvdp_joins`: vmafs_pass_has_cvvdps_frames). Vship's own tasks then stand by; what the GPU's memory does not
// take leaves as the pass starts (JobRun::run_task). `width`, `height`, `deep`: as above.
std::vector<MetricTask> share_vmafs_pass(std::vector<MetricTask> tasks, int capacity, bool cvvdp_joins, int width,
                                         int height, bool deep = true);

// Whether a pass of VMAF's decodes and scores every frame that CVVDP scores: all of them (no subsampling), of the
// whole video or of a range in seconds. A range in frames or milliseconds, CVVDP widens to whole seconds.
bool vmafs_pass_has_cvvdps_frames(const VmafOptions& options);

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
std::vector<FallbackNote> fallback_notes(const std::vector<std::pair<std::string, std::string>>& failures,
                                         const std::vector<std::string>& calculated);

}  // namespace vml
