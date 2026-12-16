#include "vml/gpu_share.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <set>

#include <nlohmann/json.hpp>

#include "vml/app_log.h"
#include "vml/chroma_vmaf.h"
#include "vml/gpu_checks.h"
#include "vml/gpu_choice.h"
#include "vml/gpu_cpu_metrics.h"
#include "vml/hardware_decoding.h"
#include "vml/isolated.h"
#include "vml/memory_fit.h"
#include "vml/metrics.h"
#include "vml/platform/gpus.h"
#include "vml/platform/machine.h"
#include "vml/platform/system.h"
#include "vml/vmaf_vulkan.h"

namespace vml {

namespace {

const app_log::Logger logger("vml.gpu_share");

// A metric's weight and its GPU memory at 4K, beyond its process's own (decoders, frame rings, the device). Measured
// on an RTX 3070 (2026-12-10): GPU time from timestamps, Vship's from its passes at a full GPU; the process's peak
// dedicated memory at 1920x1080, 3840x1608 and 3840x2160.
struct MetricCost {
    std::string_view key;
    int weight;
    int memory_mb;
};
constexpr MetricCost metric_costs[] = {
    {"vmaf", 20, 380},  // with NEG: VIF's two gain limits come from one shader pass
    {"vmaf_v1", 10, 660},
    {"vmaf_hdr", 40, 1200},
    {"vmaf_yuv_uv", 5, 265},  // VMAF YUV's U and V beside VMAF
    {"ms_ssim", 20, 0},
    {"ms_ssim_yuv", 30, 70},  // MS-SSIM is its Y
    {"cambi", 25, 50},  // its time is 15: with MS-SSIM YUV beside SSIMULACRA2 it took longer than in turn at 4K
    {"ciede2000", 5, 40},
    {"ssimulacra2", 70, 1400},
    {"cvvdp", 105, 1050},  // 100 at 24 fps, more at higher rates; its frames: cvvdp_frames_mb
    {"butteraugli", 150, 2250},
};
// The one context of the Vulkan engine that MS-SSIM, CAMBI and CIEDE2000 share, at 4K: held once, whichever run.
constexpr int shared_context_mb = 430;
// A scorer process's own memory at 4K, where the videos are compared at 8 bits and at more: libvmaf's (VMAF's task, the
// engine's pass) and Vship's.
constexpr int libvmaf_process_mb[] = {520, 1180};
constexpr int vship_process_mb[] = {370, 1000};
// GPU memory against picture size: about a fifth stays at any size (the measured 1080p figures are 34-50 % of 4K's, for
// a quarter of the pixels).
constexpr double fixed_memory_share = 0.2;
constexpr double pixels_4k = 3840.0 * 2160.0;

// The memory of the frames CVVDP holds: of each video, a quarter of a second and one more, three planes of floats, at
// the size compared at even where CVVDP fills the display (a 1080p pair on a 4K display then takes 600 MB more, not
// counted).
double cvvdp_frames_mb(double pixels, double fps) {
    const double held = 2 * std::ceil((std::isfinite(fps) && fps > 0 ? fps : 60.0) / 8) + 1;
    return 2 * held * 3 * sizeof(float) * pixels / (1 << 20);
}

// The entry of metric_costs a key is counted under: planes as their metric, VMAF YUV's U and V as one, NEG as VMAF.
std::string_view costed_as(const std::string& key) {
    if (is_chroma_vmaf(key)) {
        return "vmaf_yuv_uv";
    }
    if (key == "vmaf_neg") {
        return "vmaf";
    }
    const MetricDefinition* metric = find_metric(key);
    return metric != nullptr ? scored_by(key) : std::string_view(key);
}

// The thread a bound share's task runs on (GpuShare::Bound), for gpu_retry_alone.
struct BoundShare {
    GpuLedger* ledger = nullptr;
    void* held = nullptr;
};
thread_local BoundShare bound_share;

// What no program holds of `device`'s memory (platform::gpu_free_memory), found among the system's GPUs by its name:
// the least of those of one name. Nothing for an integrated GPU, whose memory is the PC's.
std::optional<std::uint64_t> free_of_all_programs(const VulkanDevice& device) {
    constexpr std::uint32_t discrete = 2;
    std::optional<std::uint64_t> least;
    if (device.kind == discrete) {
        for (const platform::GpuAdapter& adapter : platform::gpu_adapters()) {
            const std::optional<std::uint64_t> free =
                adapter.name == device.name ? platform::gpu_free_memory(adapter.luid) : std::nullopt;
            if (free && (!least || *free < *least)) {
                least = free;
            }
        }
    }
    return least;
}

bool is_apples(const VulkanDevice& device) {
    constexpr std::uint32_t apple = 0x106B;
    return device.vendor == apple || device.name.starts_with("Apple M");
}

// Of the memory a Mac has available, what a pass may hold: its GPU shares it with the app's own processes and with
// other programs.
constexpr double macs_memory_share = 0.75;

std::optional<GpuFreeMemory> free_gpu_memory() {
    // Read here (Vulkan's driver loading into this process) only once a GPU check, in a process of its own, has found
    // Vulkan working on this GPU, as the scorers' processes use it: a driver unproven, unable, or crashing on its
    // check is never loaded into the window. Unread (CUDA's VMAF beside no Vulkan Vship), the pass's fixed memory cap
    // holds (gpu_memory_budget_mb).
    if (isolation_program() && !vulkan_proven()) {
        return std::nullopt;
    }
    // One read at a time: prepare_gpu_memory_reads' may still be loading the engine as a task reads.
    static std::mutex reading;
    const std::lock_guard lock(reading);
    try {
        const std::optional<VulkanDevice> device = chosen_vulkan_device(vulkan_devices());
        if (!device) {
            return std::nullopt;
        }
        // An ended pass's process still going would count, though the pass waits for it to be gone
        // (wait_for_ended_gpu_work): the driver then says what is free, but not what other programs hold, which the
        // last reading of all programs on this GPU still does.
        static std::optional<std::pair<int, std::uint64_t>> last_free;  // the GPU's number, and that reading
        if (gpu_work_ending() == 0) {
            if (const std::optional<std::uint64_t> free = free_of_all_programs(*device)) {
                last_free = {device->index, *free};
                return GpuFreeMemory{*free, true};
            }
            last_free.reset();
        }
        std::optional<std::uint64_t> free;  // as the driver reports it
        if (const std::optional<GpuMemory> memory = vulkan_memory(device->index); memory && memory->budget != 0) {
            free = memory->budget > memory->used ? memory->budget - memory->used : 0;
        }
        // All of a Mac's memory is its GPU's too, and the system knows what all programs hold of it; the driver may
        // allow less. Not so AMD's Ryzen AI Max, whose GPU has a part of its own that the system does not count.
        if (const auto of_the_mac = platform::available_memory(); is_apples(*device) && of_the_mac) {
            const auto shared = static_cast<std::uint64_t>(static_cast<double>(*of_the_mac) * macs_memory_share);
            return GpuFreeMemory{std::min(shared, free.value_or(shared)), true, true};
        }
        if (!free) {
            return std::nullopt;
        }
        const bool read_before = last_free && last_free->first == device->index;
        return GpuFreeMemory{read_before ? std::min(*free, last_free->second) : *free, false};
    } catch (const std::exception&) {
        return std::nullopt;  // Vulkan cannot be loaded, or fails to list
    }
}

// Which of gpu_memory_budget_mb's rules gave a pass its budget, for the log.
std::string budget_rule(const std::optional<GpuFreeMemory>& free) {
    if (!free) {
        return "a fixed limit: what is free is not known";
    }
    if (free->share_of_the_macs) {
        return "a share of the Mac's available memory, less a reserve";
    }
    return free->of_all_programs ? "what no program holds, less a reserve"
                                 : "what the driver reports free, less a reserve and up to a limit";
}

// free_gpu_memory, or what a test says is free where that is less.
std::optional<GpuFreeMemory> free_for_a_pass() {
    const std::optional<GpuFreeMemory> free = free_gpu_memory();
    const std::optional<std::uint64_t> cap = memory_test_cap("VML_GPU_MEMORY_BUDGET_MB");
    return cap && (!free || *cap < free->bytes) ? GpuFreeMemory{*cap, true} : free;
}

}  // namespace

GpuCost gpu_task_cost(bool vship, const std::vector<std::string>& keys, int width, int height, bool heavy_cpu,
                      double fps, bool deep) {
    std::set<std::string_view> counted;
    for (const std::string& key : keys) {
        counted.insert(costed_as(key));
    }
    if (counted.contains("ms_ssim_yuv")) {
        counted.erase("ms_ssim");
    }
    GpuCost cost;
    int memory_4k = (vship ? vship_process_mb : libvmaf_process_mb)[deep ? 1 : 0];
    if (std::any_of(counted.begin(), counted.end(), engine_takes_cpu_metric)) {
        memory_4k += shared_context_mb;
    }
    for (const MetricCost& metric : metric_costs) {
        if (counted.contains(metric.key)) {
            cost.weight += metric.weight;
            memory_4k += metric.memory_mb;
        }
    }
    if (heavy_cpu) {
        cost.weight = gpu_runs_alone_weight;
    }
    const double pixels = width > 0 && height > 0 ? static_cast<double>(width) * height : pixels_4k;
    const double scale = fixed_memory_share + (1.0 - fixed_memory_share) * pixels / pixels_4k;
    cost.memory_mb =
        static_cast<int>(memory_4k * scale + (counted.contains("cvvdp") ? cvvdp_frames_mb(pixels, fps) : 0.0) + 0.5);
    return cost;
}

int other_chroma_memory_mb(const std::string& pix_fmt, int width, int height) {
    // Measured on an RTX 5090 (2026-12-16) with 4K 10-bit H.265: VMAF's task 120 MB more for 4:2:2 and 393 for 4:4:4,
    // SSIMULACRA2's 152 and 463
    const int at_4k = pix_fmt.find("444p") != std::string::npos   ? 460
                      : pix_fmt.find("422p") != std::string::npos ? 150
                                                                  : 0;
    const int sample_bytes = bit_depth(pix_fmt) > 8 ? 2 : 1;
    return static_cast<int>(at_4k * (static_cast<double>(width) * height / pixels_4k) * sample_bytes / 2);
}

int gpu_memory_budget_mb(const std::optional<GpuFreeMemory>& free) {
    if (!free) {
        return gpu_pass_memory_cap_mb;
    }
    const int usable_mb = std::max(static_cast<int>(free->bytes >> 20) - gpu_memory_reserve_mb, 0);
    return free->of_all_programs ? usable_mb : std::min(usable_mb, gpu_pass_memory_cap_mb);
}

bool gpu_admits(const GpuLoad& running, const GpuCost& next, const void* owner, int memory_budget_mb, int capacity) {
    if (running.tasks == 0) {
        return true;  // a task alone always starts, whatever it costs
    }
    const int heaviest = std::max(running.heaviest, next.heaviest());
    // At gpu_pass_alone nothing joins, not even a task weighing nothing (its metrics all on the CPU).
    return capacity != gpu_pass_alone && owner == running.owner && heaviest < gpu_runs_alone_weight &&
           running.weight + next.weight - heaviest <= capacity &&
           running.memory_mb + next.memory_mb <= memory_budget_mb;
}

bool gpu_is_small_integrated(const VulkanDevice& device) {
    constexpr std::uint32_t integrated = 1;
    constexpr std::uint32_t amd = 0x1002;
    if (device.kind != integrated) {
        return false;
    }
    // Windows names them "AMD Radeon(TM) 8060S Graphics", Linux's RADV "AMD Radeon 8060S Graphics (RADV GFX1151)".
    const bool ryzen_ai_max = device.vendor == amd && (device.name.find("8060S") != std::string::npos ||
                                                       device.name.find("8065S") != std::string::npos);
    return !ryzen_ai_max && !is_apples(device);
}

int gpu_run_capacity(bool more_at_once, bool small_integrated) {
    if (small_integrated) {
        return gpu_pass_alone;
    }
    return more_at_once ? gpu_pass_capacity_doubled : gpu_pass_capacity;
}

// ----------------------------------------------------------------- GpuShare

GpuShare::GpuShare(GpuShare&& other) noexcept : ledger_(other.ledger_), held_(other.held_) {
    other.ledger_ = nullptr;
}

GpuShare::~GpuShare() {
    reset();
}

void GpuShare::reset() {
    if (ledger_ != nullptr) {
        ledger_->give_back(held_);
        ledger_ = nullptr;
    }
}

GpuShare::Bound::Bound(GpuShare& share) {
    bound_share = {share.ledger_, share.ledger_ != nullptr ? &*share.held_ : nullptr};
}

GpuShare::Bound::~Bound() {
    bound_share = {};
}

// ---------------------------------------------------------------- GpuLedger

std::optional<GpuShare> GpuLedger::try_take(const GpuCost& cost, const void* owner, int capacity) {
    const std::lock_guard lock(mutex_);
    if (closed_for_ != nullptr || !alone_queue_.empty()) {
        return std::nullopt;
    }
    if (load_.tasks == 0 && capacity != gpu_pass_alone) {
        const std::optional<GpuFreeMemory> free = free_memory_ != nullptr ? free_memory_() : std::nullopt;
        memory_budget_mb_ = gpu_memory_budget_mb(free);
        logger.info("GPU metrics side by side may hold " + std::to_string(memory_budget_mb_) +
                    " MB of the GPU's memory (" + budget_rule(free) + ")");
    }
    if (!gpu_admits(load_, cost, owner, memory_budget_mb_, capacity)) {
        return std::nullopt;
    }
    const bool beside_others = load_.tasks > 0;
    for (GpuShare::Held& held : held_) {
        held.shared = held.shared || beside_others;
    }
    const int room_mb = memory_budget_mb_ - load_.memory_mb;
    const auto held = held_.insert(held_.end(), GpuShare::Held{cost, beside_others, false, room_mb});
    ++load_.tasks;
    load_.weight += cost.weight;
    load_.memory_mb += cost.memory_mb;
    load_.heaviest = std::max(load_.heaviest, cost.heaviest());
    load_.owner = owner;
    return GpuShare(this, held);
}

void GpuLedger::give_back(std::list<GpuShare::Held>::iterator held) {
    const std::lock_guard lock(mutex_);
    --load_.tasks;
    load_.weight -= held->cost.weight;
    load_.memory_mb -= held->cost.memory_mb;
    if (load_.tasks == 0) {
        load_.owner = nullptr;
    }
    if (closed_for_ == &*held) {
        closed_for_ = nullptr;
    }
    std::erase(alone_queue_, &*held);
    held_.erase(held);
    load_.heaviest = 0;
    for (const GpuShare::Held& left : held_) {
        load_.heaviest = std::max(load_.heaviest, left.cost.heaviest());
    }
    alone_.notify_all();
}

bool GpuLedger::retry_alone(const CancelToken& cancel, const std::function<void(bool waits)>& on_retry) {
    auto* held = static_cast<GpuShare::Held*>(bound_share.held);
    std::unique_lock lock(mutex_);
    if (held == nullptr || !held->shared || held->retried) {
        return false;
    }
    held->retried = true;
    alone_queue_.push_back(held);
    alone_.notify_all();  // a task waiting in line may now have its turn
    // Its turn: first in line, no retry under way, and every other task of the pass in line too (a failed task's
    // GPU work has ended), so that two tasks failing together each retry alone rather than wait for each other.
    const auto its_turn = [&] {
        return alone_queue_.front() == held && closed_for_ == nullptr &&
               static_cast<std::size_t>(load_.tasks) == alone_queue_.size();
    };
    if (on_retry) {
        const bool waits = !its_turn();
        lock.unlock();  // it reports a status, which takes the run's locks
        on_retry(waits);
        lock.lock();
    }
    while (!its_turn()) {
        if (cancel.cancelled()) {
            std::erase(alone_queue_, held);
            alone_.notify_all();
            throw Cancelled();
        }
        alone_.wait_for(lock, std::chrono::milliseconds(100));
    }
    alone_queue_.pop_front();
    closed_for_ = held;  // until its share is given back: the retry runs alone
    return true;
}

void GpuLedger::note_beside() {
    auto* held = static_cast<GpuShare::Held*>(bound_share.held);
    const std::lock_guard lock(mutex_);
    if (held != nullptr) {
        held->shared = true;
    }
}

GpuLedger& gpu_ledger() {
    static GpuLedger ledger(&free_for_a_pass);
    return ledger;
}

void prepare_gpu_memory_reads() {
    if (!known_small_integrated_gpu()) {
        (void)free_gpu_memory();  // gated as the ledger's reads are
    }
}

bool gpu_retry_alone(const CancelToken& cancel, const std::function<void(bool waits)>& on_retry) {
    if (bound_share.ledger == nullptr || !bound_share.ledger->retry_alone(cancel, on_retry)) {
        return false;
    }
    // Alone in its pass now; nor beside a process of an ended pass still going (the failed one's own, often).
    wait_for_ended_gpu_work(cancel, ended_gpu_work_wait);
    return true;
}

namespace {

// The ended GPU work being taken down (gpu_work_ending_began). Never destroyed: the thread that waits for such a
// process (isolated.cpp) may still count it off while this process exits.
struct EndingGpuWork {
    std::mutex mutex;
    std::condition_variable gone;
    int count = 0;
};
EndingGpuWork& ending_gpu_work() {
    static EndingGpuWork* const work = new EndingGpuWork;
    return *work;
}

}  // namespace

void gpu_work_ending_began() {
    EndingGpuWork& work = ending_gpu_work();
    const std::lock_guard lock(work.mutex);
    ++work.count;
}

void gpu_work_ending_done() {
    EndingGpuWork& work = ending_gpu_work();
    const std::lock_guard lock(work.mutex);
    --work.count;
    work.gone.notify_all();
}

int gpu_work_ending() {
    EndingGpuWork& work = ending_gpu_work();
    const std::lock_guard lock(work.mutex);
    return work.count;
}

bool wait_for_ended_gpu_work(const CancelToken& cancel, std::chrono::milliseconds bound) {
    EndingGpuWork& work = ending_gpu_work();
    const auto deadline = std::chrono::steady_clock::now() + bound;
    std::unique_lock lock(work.mutex);
    while (work.count > 0) {
        cancel.throw_if_cancelled();
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            return false;
        }
        // Cancel is looked at between waits short enough to answer it at once.
        work.gone.wait_until(lock, std::min(deadline, now + std::chrono::milliseconds(100)));
    }
    return true;
}

void gpu_note_beside_ended_work() {
    if (bound_share.ledger != nullptr) {
        bound_share.ledger->note_beside();
    }
}

// ------------------------------------------------------------ GPU kind check

namespace {

// The kept answers of small_integrated_gpu, per chosen GPU. The mutex is held while the GPUs are listed, so that
// known_small_integrated_gpu waits for a check under way.
struct GpuKindAnswers {
    std::mutex mutex;
    std::map<std::string, bool> small_integrated;
};
GpuKindAnswers& gpu_kind_answers() {
    static GpuKindAnswers answers;
    return answers;
}

// What decides the GPU the metrics run on: the chosen GPU, and Vulkan's GPU number for testing.
std::string gpu_kind_key() {
    return chosen_gpu().value_or("") + "|" + platform::environment_variable("VML_VMAF_VULKAN_DEVICE").value_or("");
}

}  // namespace

bool small_integrated_gpu(const CancelToken& cancel) {
    GpuKindAnswers& answers = gpu_kind_answers();
    const std::lock_guard lock(answers.mutex);
    const std::string key = gpu_kind_key();
    if (const auto kept = answers.small_integrated.find(key); kept != answers.small_integrated.end()) {
        return kept->second;
    }
    if (cancel.cancelled()) {
        throw Cancelled();
    }
    // Vulkan cannot be loaded, lists nothing, or its check failed: the GPU's metrics share as on any GPU.
    bool small = false;
    if (isolation_program()) {
        try {
            const nlohmann::json answer =
                run_gpu_check("gpu-kind", "the GPU kind check", nlohmann::json::object(), cancel);
            small = answer.value("small_integrated", false);
        } catch (const Cancelled&) {
            throw;  // no answer kept
        } catch (const std::exception&) {
            small = false;  // a check that crashed or could not start (IsolatedCrashError, IsolatedError)
        }
    } else {
        small = chosen_gpu_small_integrated().value_or(false);
    }
    answers.small_integrated[key] = small;
    return small;
}

std::optional<bool> chosen_gpu_small_integrated() {
    try {
        const std::optional<VulkanDevice> chosen = chosen_vulkan_device(vulkan_devices());
        return chosen ? std::optional(gpu_is_small_integrated(*chosen)) : std::nullopt;
    } catch (...) {
        return std::nullopt;  // Vulkan cannot be loaded (VmafVulkanError) or fails to list
    }
}

bool known_small_integrated_gpu() {
    GpuKindAnswers& answers = gpu_kind_answers();
    const std::lock_guard lock(answers.mutex);
    const auto kept = answers.small_integrated.find(gpu_kind_key());
    return kept != answers.small_integrated.end() && kept->second;
}

bool small_integrated_gpu_ready() {
    GpuKindAnswers& answers = gpu_kind_answers();
    const std::unique_lock lock(answers.mutex, std::try_to_lock);
    return lock.owns_lock() && answers.small_integrated.contains(gpu_kind_key());
}

}  // namespace vml
