// GPU passes of mixed metrics. A video's GPU tasks (VMAF's family, each Vship metric, the Vulkan engine's metrics)
// run at the same time while the weights (each metric's GPU time per frame) beside the heaviest fit gpu_pass_capacity,
// and their memory the pass's budget. Each task keeps its own process, decoders and fallbacks, so its scores are those
// it has alone; only the waits between them go. Where VMAF's pass can score Vship's metrics, all are one task instead
// (share_vmafs_pass), as far as the memory goes: each video is then decoded once. RTX 5090, 1822 pairs, 8 threads,
// VMAF, NEG, v1, PSNR, SSIM, XPSNR, SSIMULACRA2, Butteraugli and CVVDP: 10.63 -> 9.41 s at 1080p, 26.71 -> 23.79 at 4K.
//
// The weights are each metric's GPU time per frame on an RTX 3070 (a typical GPU: 8 GB, one NVDEC) at 3840x1608, 100
// being 12.4 ms, rounded to 5. They scale about alike at every size. A light task spends much of its time waiting for
// the decoder, which the heaviest one fills, however heavy that is: measured there, against one after the other, VMAF
// (20) beside SSIMULACRA2, CVVDP or Butteraugli took 2 to 17 % less time, VMAF and MS-SSIM YUV (50) beside SSIMULACRA2
// up to 2 % less, and the Vulkan engine's four metrics (60) beside SSIMULACRA2 or CVVDP 3 to 4 % more at 4K.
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

// What a GPU task takes of a pass.
struct GpuCost {
    int weight = 0;     // its metrics' GPU time, on the weights' scale
    int memory_mb = 0;  // the GPU memory it is estimated to hold
    int beside = 0;     // of `weight`, what runs beside its heaviest scorer (VMAF beside Butteraugli, in one pass)

    int heaviest() const { return weight - beside; }
};

// The GPU time that may run beside a pass's heaviest task.
inline constexpr int gpu_pass_capacity = 50;
// With Settings > GPU metrics' "Calculate more GPU metrics at the same time", for very powerful GPUs: twice as much.
// VMAF and SSIMULACRA2 (90) then run beside Butteraugli or CVVDP, though not those two (CVVDP: 105) beside each other.
inline constexpr int gpu_pass_capacity_doubled = 100;
// A pass of one task at a time: an integrated GPU (gpu_is_small_integrated), or scorers in this process, whose
// libraries are not reentrant.
inline constexpr int gpu_pass_alone = 0;
// The weight of a task that runs alone at any capacity.
inline constexpr int gpu_runs_alone_weight = 1000;
// What a pass leaves free of the GPU's memory, for other programs and for what it does not count (HDR VMAF, or VMAF
// YUV's U and V, calculated from the CPU's queue without VMAF beside them).
inline constexpr int gpu_memory_reserve_mb = 512;
// The most a pass may hold where what other programs hold is not known.
inline constexpr int gpu_pass_memory_cap_mb = 6144;

// The cost of a GPU task scoring `keys` (PSNR and others without a GPU route weigh nothing; one that has a route but
// runs on the CPU is in no GPU task: plan_tasks) at `width` x `height`, in a Vship process (`vship`) or libvmaf's
// (VMAF's task, the engine's pass). Within a task, metrics that share work are counted once: VMAF and NEG compute VIF
// in one shader pass, and MS-SSIM is MS-SSIM YUV's Y. A task that runs metrics with a GPU route on the CPU
// (`heavy_cpu`) runs alone. CVVDP holds a quarter of a second of frames at `fps`, the reference's (0: not known,
// counted as 60), and the decoders more where the videos are compared at more than 8 bits (`deep`).
GpuCost gpu_task_cost(bool vship, const std::vector<std::string>& keys, int width, int height, bool heavy_cpu,
                      double fps = 0, bool deep = true);

// What a GPU's decoder holds more, in each task that decodes it, of a 4:2:2 or 4:4:4 video (`pix_fmt`) than of the
// 4:2:0 one gpu_task_cost counts; 0 for any other.
int other_chroma_memory_mb(const std::string& pix_fmt, int width, int height);

// The GPU's free memory, in bytes.
struct GpuFreeMemory {
    std::uint64_t bytes = 0;
    bool of_all_programs = false;  // what no program holds; else only this process's use is taken off
    bool share_of_the_macs = false;  // a share of the memory a Mac has available, its GPU's and its programs'
};

// The memory a pass's tasks may hold together: what is free less gpu_memory_reserve_mb, and at most
// gpu_pass_memory_cap_mb unless it is free of all programs.
int gpu_memory_budget_mb(const std::optional<GpuFreeMemory>& free);

// The tasks a pass runs, all of one video (`owner`).
struct GpuLoad {
    int tasks = 0;
    int weight = 0;
    int memory_mb = 0;
    const void* owner = nullptr;
    int heaviest = 0;  // its tasks' greatest GpuCost::heaviest
};

// Whether a task of `owner` costing `next` may start beside `running`: always when nothing runs; else only for the
// same video, with the weights beside the heaviest within `capacity` and all within `memory_budget_mb`, and never at
// gpu_pass_alone nor beside a task that runs alone (gpu_runs_alone_weight).
bool gpu_admits(const GpuLoad& running, const GpuCost& next, const void* owner, int memory_budget_mb, int capacity);

struct VulkanDevice;  // vmaf_vulkan.h

// Whether `device` is an integrated GPU too small to share: Vulkan's kind integrated, except AMD's Radeon 8060S and
// 8065S (Ryzen AI Max) and Apple's M chips, which share as discrete GPUs do. Such a GPU runs one metric at a time.
bool gpu_is_small_integrated(const VulkanDevice& device);

// The capacity of a run's passes: gpu_pass_alone on a small integrated GPU, else gpu_pass_capacity, or
// gpu_pass_capacity_doubled with "Calculate more GPU metrics at the same time" (`more_at_once`).
int gpu_run_capacity(bool more_at_once, bool small_integrated);

// Whether the GPU the run's metrics run on (chosen_vulkan_device) is a small integrated one, asked once per chosen
// GPU under `cancel` and kept. A GPU check (GpuChecks::gpu_kind): false where Vulkan lists no GPU or cannot be loaded.
// Where a process of its own can be started (isolation_program), the GPUs are listed there, as by every GPU check:
// Vulkan's drivers neither load into this process nor can end it, and the answer is kept across starts on this GPU
// and driver (run_gpu_check).
bool small_integrated_gpu(const CancelToken& cancel);
// The listing itself, in this process: whether the chosen GPU is a small integrated one; none where Vulkan cannot be
// loaded or lists no GPU. The "gpu-kind" check's (isolated_tasks.cpp).
std::optional<bool> chosen_gpu_small_integrated();
// Its kept answer for the chosen GPU, waiting for a check under way; false when it was never asked, so that a run
// that asks no GPU check (unit tests) never lists the GPUs.
bool known_small_integrated_gpu();
// Whether small_integrated_gpu would answer now without listing the GPUs.
bool small_integrated_gpu_ready();

class GpuLedger;

// A task's place in a pass, given back when it goes. bind() marks the calling thread as the task's, so that its
// failure path can ask to run again alone (gpu_retry_alone).
class GpuShare {
public:
    GpuShare(GpuShare&& other) noexcept;
    GpuShare& operator=(GpuShare&&) = delete;
    GpuShare(const GpuShare&) = delete;
    ~GpuShare();

    // Marks this thread as the task's until the returned guard goes.
    class Bound {
    public:
        explicit Bound(GpuShare& share);
        Bound(const Bound&) = delete;
        ~Bound();
    };

    // The GPU memory that was left for the task as it started. One alone starts with less than it costs, too.
    int room_mb() const { return held_->room_mb; }

    // Gives the share back now (once).
    void reset();

private:
    friend class GpuLedger;
    struct Held {
        GpuCost cost;
        bool shared = false;   // another task ran beside it at some point
        bool retried = false;  // it has run again alone once (gpu_retry_alone)
        int room_mb = 0;
    };
    GpuShare(GpuLedger* ledger, std::list<Held>::iterator held) : ledger_(ledger), held_(held) {}

    GpuLedger* ledger_;
    std::list<Held>::iterator held_;
};

// The process's GPU passes: what runs on the GPU now, for every run.
class GpuLedger {
public:
    using FreeReader = std::optional<GpuFreeMemory> (*)();
    explicit GpuLedger(FreeReader free_memory) : free_memory_(free_memory) {}

    // A share for a task of `owner` costing `cost`, when gpu_admits lets it start now; nothing otherwise, or while a
    // task waits to run alone. The memory budget is read as a pass begins (nothing runs), once, as the tasks' memory
    // ramps up over their first second and a later reading would count it twice.
    std::optional<GpuShare> try_take(const GpuCost& cost, const void* owner, int capacity);

    // See gpu_retry_alone.
    bool retry_alone(const CancelToken& cancel, const std::function<void(bool waits)>& on_retry);
    // See gpu_note_beside_ended_work.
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
    // The tasks waiting to run again alone, in turn, and the one doing so: no task starts meanwhile.
    std::deque<const GpuShare::Held*> alone_queue_;
    const GpuShare::Held* closed_for_ = nullptr;
};

// The process's ledger. What is free is read of the GPU that Vulkan scores on: of all programs where its memory is its
// own and the system tells (platform::gpu_free_memory); on a Mac a share of what it has available; else as
// Vulkan's driver reports it (VK_EXT_memory_budget).
GpuLedger& gpu_ledger();

// Loads what the ledger's first free-memory read loads (the Vulkan engine and its driver, ~0.3 s), on the caller's
// thread, ahead of a run's first GPU task, which would wait for it there: once the GPU checks are done, and only
// where the read will be made (Vulkan proven here or in a check's process; the GPU not a small integrated one,
// whose passes run alone and read nothing). Each pass still reads the memory free as it begins.
void prepare_gpu_memory_reads();

// For a GPU task's failure path, on the task's own thread (GpuShare::Bound): when other tasks ran beside it, stops
// new tasks starting, waits until it is the only one, and returns true, once, so that it runs again on the GPU before
// any fallback (the CPU, stock Vship), whose scores differ: running side by side never changes a score. False when it
// ran alone (the failure is its own), outside a pass, or after its retry. A Cancel ends the wait (Cancelled).
// `on_retry`, when given, is called once the retry is decided, before any wait, outside the ledger's lock: with
// whether it waits for the other tasks to finish, so that the task can say so (gpu_retry_alone_status). The retry
// also waits for ended GPU work to be gone (wait_for_ended_gpu_work).
bool gpu_retry_alone(const CancelToken& cancel, const std::function<void(bool waits)>& on_retry = {});

// GPU work whose pass has ended while its process has not: a GPU pass's child (isolated.h) that answered or was ended
// by a Cancel, or any child holding a GPU's decoder that a Cancel asked to stop, which the run stopped waiting for
// while it closes its GPU work or the system takes it down, still holding its GPU memory and decoders (on an RTX
// 5090: 2-30 s for one ended mid-pass, 1-3 s for some that had answered). Counted from the run's giving up on its end
// until it is gone.
void gpu_work_ending_began();
void gpu_work_ending_done();
// How many there are now (for the command line's last log line).
int gpu_work_ending();

// How long a GPU pass waits for ended GPU work to be gone before it starts beside it all the same.
inline constexpr std::chrono::seconds ended_gpu_work_wait{5};

// Waits until no ended GPU work is being taken down, at most `bound`, so that a GPU pass does not start beside it
// (on a GPU of 8 GB with one decoder, its memory and decoder could send the pass to another route, whose scores
// differ): true when none is left, false when the bound ran out. A Cancel ends the wait (Cancelled).
bool wait_for_ended_gpu_work(const CancelToken& cancel, std::chrono::milliseconds bound);

// Marks the calling thread's GPU task (GpuShare::Bound) as having run beside other GPU work, as one beside it in its
// pass does, so that a failure runs again alone (gpu_retry_alone) before any fallback. Nothing outside a pass.
void gpu_note_beside_ended_work();

}  // namespace vml
