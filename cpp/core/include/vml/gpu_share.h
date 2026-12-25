// Concurrent GPU pass admission control and VRAM budgeting.
//
// Multiple GPU tasks for the same video can run concurrently as long as the
// combined weight of tasks beside the heaviest fits within `gpu_pass_capacity`
// and total estimated VRAM fits the pass's memory budget. Weights are calibrated
// to per-frame GPU time on an RTX 3070 (8 GB, 1 NVDEC) at 3840x1608 (100 = 12.4 ms).
// When VMAF and Vship can share one process (merge_shared_passes), they merge into
// a single task so each video is decoded once.
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <list>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "vml/cancel.h"

namespace vml {

// Estimated GPU time weight and VRAM footprint of a GPU task.
struct GpuCost {
    int weight = 0;     // total GPU time weight
    int memory_mb = 0;  // estimated VRAM usage in MB
    int beside = 0;     // portion of `weight` running beside the task's heaviest scorer

    int heaviest() const { return weight - beside; }
};

// Default weight budget for concurrent tasks beside the heaviest task.
inline constexpr int gpu_pass_capacity = 50;
// Doubled budget for "Calculate more GPU metrics at the same time".
inline constexpr int gpu_pass_capacity_doubled = 100;
// Serial execution (small integrated GPUs or non-reentrant in-process scorers).
inline constexpr int gpu_pass_alone = 0;
// Sentinel weight forcing a task to run exclusively at any capacity.
inline constexpr int gpu_runs_alone_weight = 1000;
// VRAM headroom reserved for other apps and untracked GPU work.
inline constexpr int gpu_memory_reserve_mb = 512;
// Conservative VRAM cap when system-wide free VRAM is unavailable.
inline constexpr int gpu_pass_memory_cap_mb = 6144;

// Estimates the GpuCost for scoring `keys` at `width` x `height` (deduplicating
// shared passes like VMAF+NEG VIF and MS-SSIM inside MS-SSIM YUV; tasks with
// `heavy_cpu` run alone). `fps` sizes CVVDP's 0.25 s buffer (0 -> 60 fps);
// `deep` accounts for >8-bit decoder buffers.
GpuCost gpu_task_cost(bool vship, const std::vector<std::string>& keys, int width, int height, bool heavy_cpu,
                      double fps = 0, bool deep = true);

// Extra decoder VRAM (MB) required for 4:2:2 or 4:4:4 `pix_fmt` beyond 4:2:0 (0 otherwise).
int other_chroma_memory_mb(const std::string& pix_fmt, int width, int height);

// Free GPU memory reading in bytes.
struct GpuFreeMemory {
    std::uint64_t bytes = 0;
    bool of_all_programs = false;    // system-wide free VRAM (else only minus this process)
    bool share_of_the_macs = false;  // macOS unified memory share
};

// Computes usable VRAM budget (MB): free minus reserve, capped at
// gpu_pass_memory_cap_mb unless `of_all_programs` is true.
int gpu_memory_budget_mb(const std::optional<GpuFreeMemory>& free);

// Aggregate state of GPU tasks currently running for one video (`owner`).
struct GpuLoad {
    int tasks = 0;
    int weight = 0;
    int memory_mb = 0;
    const void* owner = nullptr;
    int heaviest = 0;  // maximum GpuCost::heaviest among active tasks
};

// Returns true if `next` (for `owner`) can start alongside `running` within
// `capacity` and `memory_budget_mb` (always true when idle; never mixes videos
// or shares with gpu_pass_alone / gpu_runs_alone_weight).
bool gpu_admits(const GpuLoad& running, const GpuCost& next, const void* owner, int memory_budget_mb, int capacity);

struct VulkanDevice;  // vmaf_vulkan.h

// Returns true for integrated GPUs too small to run concurrent GPU tasks
// (excludes AMD Radeon 8060S/8065S and Apple Silicon unified GPUs).
bool gpu_is_small_integrated(const VulkanDevice& device);

// Returns the pass capacity for the current GPU and user setting.
int gpu_run_capacity(bool more_at_once, bool small_integrated);

// Cached isolated check ("gpu-kind") for whether the chosen Vulkan GPU is a
// small integrated GPU (avoids loading Vulkan drivers in-process).
bool small_integrated_gpu(const CancelToken& cancel);
// In-process Vulkan query behind the "gpu-kind" check; std::nullopt if Vulkan unavailable.
std::optional<bool> chosen_gpu_small_integrated();
// Returns cached result (waiting if in-flight), or false if never queried (unit tests).
bool known_small_integrated_gpu();
// Returns true if small_integrated_gpu() already has a cached answer.
bool small_integrated_gpu_ready();

class GpuLedger;

// RAII reservation for a running GPU task. Use Bound on the worker thread so
// failure handlers can request a solo retry via gpu_retry_alone().
class GpuShare {
public:
    GpuShare(GpuShare&& other) noexcept;
    GpuShare& operator=(GpuShare&&) = delete;
    GpuShare(const GpuShare&) = delete;
    ~GpuShare();

    // Scoped thread-local binding associating the current thread with `share`.
    class Bound {
    public:
        explicit Bound(GpuShare& share);
        Bound(const Bound&) = delete;
        ~Bound();
    };

    // Remaining VRAM budget (MB) at task start (may be below cost for solo tasks).
    int room_mb() const { return held_->room_mb; }

    // Releases the reservation immediately (idempotent).
    void reset();

private:
    friend class GpuLedger;
    struct Held {
        GpuCost cost;
        bool shared = false;   // true if another GPU task overlapped with this one
        bool retried = false;  // true after one solo retry via gpu_retry_alone()
        int room_mb = 0;
    };
    GpuShare(GpuLedger* ledger, std::list<Held>::iterator held) : ledger_(ledger), held_(held) {}

    GpuLedger* ledger_;
    std::list<Held>::iterator held_;
};

// Process-wide tracker of active GPU passes and solo-retry arbitration.
class GpuLedger {
public:
    using FreeReader = std::optional<GpuFreeMemory> (*)();
    explicit GpuLedger(FreeReader free_memory) : free_memory_(free_memory) {}

    // Attempts to reserve a GpuShare for `owner`/`cost` under `capacity`,
    // refreshing the VRAM budget once when transitioning from idle. Returns
    // std::nullopt if capacity/VRAM is full or a solo retry is pending.
    std::optional<GpuShare> try_take(const GpuCost& cost, const void* owner, int capacity);

    // See gpu_retry_alone().
    bool retry_alone(const CancelToken& cancel, const std::function<void(bool waits)>& on_retry);
    // See gpu_note_beside_ended_work().
    void note_beside();

private:
    friend class GpuShare;
    void give_back(std::list<GpuShare::Held>::iterator held);

    FreeReader free_memory_;
    std::mutex mutex_;
    std::condition_variable alone_;
    std::list<GpuShare::Held> held_;
    GpuLoad load_;
    int memory_budget_mb_ = gpu_pass_memory_cap_mb;
    // FIFO queue of tasks waiting for (or running) a solo retry; blocks new admits.
    std::deque<const GpuShare::Held*> alone_queue_;
    const GpuShare::Held* closed_for_ = nullptr;
};

// Returns the singleton GpuLedger backed by OS / VK_EXT_memory_budget queries.
GpuLedger& gpu_ledger();

// Warms up the Vulkan memory-budget reader (~0.3 s) ahead of the first GPU task
// when Vulkan is proven and the GPU supports concurrent passes.
void prepare_gpu_memory_reads();

// Called on a failed GPU task's thread (under GpuShare::Bound): if the task
// overlapped with another GPU task, blocks new tasks, waits until it is alone
// (and ended GPU processes exit), and returns true once so it can retry solo
// before falling back to CPU/stock Vship. Calls `on_retry(waits)` outside the
// lock before waiting. Throws Cancelled if cancelled while waiting.
bool gpu_retry_alone(const CancelToken& cancel, const std::function<void(bool waits)>& on_retry = {});

// Reference counter for GPU child processes that finished or were cancelled
// but are still tearing down GPU memory/decoders in the background.
void gpu_work_ending_began();
void gpu_work_ending_done();
// Current count of background GPU processes still exiting.
int gpu_work_ending();

// Maximum time a new GPU pass waits for exiting GPU children before proceeding.
inline constexpr std::chrono::seconds ended_gpu_work_wait{5};

// Waits up to `bound` for exiting GPU children to finish so a new pass does
// not contend for VRAM/decoders. Returns true if clear, false on timeout. Throws Cancelled.
bool wait_for_ended_gpu_work(const CancelToken& cancel, std::chrono::milliseconds bound);

// Marks the current thread's GpuShare as having overlapped with exiting GPU
// work, enabling gpu_retry_alone() if it fails. No-op outside a pass.
void gpu_note_beside_ended_work();

}  // namespace vml
