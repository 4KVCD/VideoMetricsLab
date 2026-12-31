// Plans a video's requested metrics into executable MetricTasks, assigning
// backends, decode sharing, and GPU pass costs for job_runner.h.
#pragma once

#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "vml/device.h"
#include "vml/ffmpeg_run.h"
#include "vml/gpu_share.h"
#include "vml/backend_facts.h"
#include "vml/metrics.h"
#include "vml/options.h"
#include "vml/results.h"
#include "vml/run_status.h"
#include "vml/task_kinds.h"
#include "vml/video.h"

namespace vml {

// Initial pass placement before runtime memory or decoder fallbacks.
using PassPlacement = std::vector<std::pair<std::string, Device>>;

// True if `key` is scored by Vship on GPU or built-in CPU engines (SSIMULACRA2/Butteraugli).
inline bool is_vship_or_cpu(const std::string& key) { return scorer_of(key) == MetricScorer::vship_or_cpu; }
inline bool is_structural(const std::string& key) { return scorer_of(key) == MetricScorer::structural; }

// A single execution unit computing a subset of a video's metrics on one backend.
struct MetricTask {
    TaskKind kind = TaskKind::ffmpeg;
    std::vector<std::string> metric_keys;  // in registry order
    // Fallback notes for GPU metrics routed to CPU after a failed GPU preflight check.
    std::vector<FallbackNote> fallbacks{};
    // Subset of GPU task's `metric_keys` (PSNR, SSIM, XPSNR, HDR VMAF, VMAF YUV
    // chroma) computed alongside GPU VMAF from the same decode (`share_decode`).
    std::vector<std::string> beside_vmaf{};
    // For a Vship task: the version that scores its metrics.
    VshipBuild vship_build = VshipBuild::fast;
    // Vship metrics piggybacking on a shared decode pass (merge_shared_passes()).
    std::vector<std::string> vship_beside{};
    // Structural metrics (3-SSIM, HDR PU21) piggybacking on a shared decode pass (merge_shared_passes()).
    std::vector<std::string> structural_beside{};
    // For standby Vship and Vulkan tasks: metrics delegated to VMAF's pass.
    // Remains unqueued until VMAF's task finishes, then runs only leftovers.
    std::vector<std::string> stands_by_for{};
    int memory_beside_mb = 0;  // GPU VRAM required for these metrics inside VMAF's pass
    bool stands_by() const { return !stands_by_for.empty(); }
    // True if this task's decode pass can host Vship and structural metrics, which read the pictures as decoded.
    bool hosts_side_scorers = false;
    // True if this GPU VMAF pass can score the Vulkan engine lane's metrics too. They read the pictures VMAF reads, so
    // any video both can score will do: 12-bit, scaled, or decoded by FFmpeg as well.
    bool hosts_engine_lane = false;
    bool hosts_others() const { return hosts_side_scorers || hosts_engine_lane; }
    // True if this CPU task computes a heavy metric with a GPU route; scheduled
    // at most one at a time per video (Scheduler::take_next()).
    bool heavy_cpu = false;
    // True for an FFmpeg task containing only Vulkan-engine-supported metrics
    // (vulkan_engine_supports()), scheduled in the GPU queue.
    bool engine_lane = false;
    // Estimated GPU pass cost (gpu_share.h) used by the GPU queue scheduler.
    GpuCost gpu_cost{};
    // CPU-route metrics planned to execute on GPU (engine lane or VMAF YUV U/V
    // on Vulkan) for initial UI placement until the scorer reports actual placement.
    std::vector<std::string> gpu_planned{};

    // For a CPU task: HDR VMAF's features are calculated on Vulkan, though prediction runs on the CPU.
    bool reserve_hdr = false;

    // Native GPU task kinds. Mixed FFmpeg tasks can also reserve GPU memory.
    bool on_gpu() const { return kind == TaskKind::gpu_vmaf || kind == TaskKind::vship_gpu; }

    // Even without a main VMAF pass, HDR and chroma scoring can use Vulkan.
    bool reserves_gpu() const { return on_gpu() || engine_lane || reserve_hdr || !gpu_planned.empty(); }

    // True for direct in-process metric tasks (Vship GPU, built-in CPU SSIMULACRA2/Butteraugli, or structural).
    bool is_direct() const { return kind == TaskKind::vship_gpu || kind == TaskKind::direct_builtin; }
};

// `chosen` as `task` calculates its metrics: on the CPU where the plan left there what was set to the GPU.
DeviceChoices devices_in(const MetricTask& task, DeviceChoices chosen);

// Cached GPU preflight results used by plan_tasks(). Unset fields assume GPU
// availability until probed; `vship_beside` is true when Vulkan VMAF and
// Vship-fast can share a process on this GPU vendor.
struct GpuAnswers {
    std::optional<EnginePlace> engine;
    std::set<VshipBuild> vship_missing{};  // the versions asked for that found no GPU
    std::optional<GpuVmafBackend> vmaf{};
    bool vship_beside = false;
    bool shares_when_serial = false;
};

// True if planning `metric_keys` needs gpu_vmaf_backend() (GPU VMAF enabled
// with at least one metric that follows its Vulkan engine).
bool plan_asks_vulkan_engine(const VmafOptions& options, const std::vector<std::string>& metric_keys);

// Queries the cached GPU probe answers needed to plan `metric_keys` under gpu_probes_token().
GpuAnswers plan_gpu_answers(const VmafOptions& options, const std::vector<std::string>& metric_keys,
                            const MetricBackends& metric_backends);

// Inputs to plan_tasks().
struct PlanInputs {
    const VideoInfo& source;
    const VideoInfo& test;
    const VmafOptions& options;
    const std::vector<std::string>& metric_keys;
    const MetricBackends& metric_backends;
    const MetricResultSet& saved;
    bool share_decode = false;
    GpuAnswers gpu;
    bool share_side_scorers = false;  // enables MetricTask::hosts_side_scorers (metric_places.h)
};

// Partitions `inputs.metric_keys` (excluding already-`saved` metrics) into
// MetricTasks: GPU VMAF family, FFmpeg/CPU metrics (splitting heavy CPU metrics
// into separate one-at-a-time tasks), a Vship GPU task for each version, and CPU perceptual tasks.
// When `share_decode` is true, lightweight CPU metrics (PSNR, SSIM, XPSNR) join
// GPU VMAF's `beside_vmaf` to reuse its decode pass.
std::vector<MetricTask> plan_tasks(const PlanInputs& inputs);

// Finalizes GPU tasks for execution: splits Vship metrics into individual tasks
// unless `together` is true, and computes `gpu_cost` at `width` x `height`, `fps`, `deep`.
std::vector<MetricTask> arrange_gpu_tasks(std::vector<MetricTask> tasks, bool together, int width, int height,
                                          double fps = 0, bool deep = true);

// Moves Vship, Vulkan engine, and structural metrics into a shared host pass
// (`gpu_vmaf` or `engine_lane`) as its `hosts_side_scorers` and `hosts_engine_lane` allow, leaving the original
// tasks on standby in case VRAM limits eject them or runtime fallback is needed.
std::vector<MetricTask> merge_shared_passes(std::vector<MetricTask> tasks, bool can_share, bool cvvdp_joins, int width,
                                         int height, bool deep = true, bool share_engine = false,
                                         int bit_depth = 8, bool share_structural = false);

// CVVDP rounds to the nearest second and needs temporal context.
bool vmafs_pass_has_cvvdps_frames(const VmafOptions& options, const VideoInfo& source, const VideoInfo& test);

// Copies saved Y-plane scores (from either the YUV plane or plain PSNR/SSIM)
// into `kept` for any requested PSNR YUV / PSNR YUV (MSE) / SSIM YUV metrics so
// only U and V need to be computed.
void keep_exact_lumas(MetricResultSet& kept, const MetricResultSet& saved, const std::vector<std::string>& asked);

// Groups GPU preflight `failures` (metric, reason) into FallbackNotes for the
// subset of metrics actually being `calculated` (excluding cached metrics).
std::vector<FallbackNote> fallback_notes(const std::vector<std::pair<std::string, std::string>>& failures,
                                         const std::vector<std::string>& calculated);

}  // namespace vml
