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

// Per-metric GPU scheduling weight and 4K VRAM overhead above base process memory.
// Measured on an RTX 3070 (2026-12-10) across 1080p, 3840x1608, and 4K.
struct MetricCost {
    std::string_view key;
    int weight;
    int memory_mb;
};
constexpr MetricCost metric_costs[] = {
    {"vmaf", 20, 380},  // Covers VMAF NEG too (shared VIF shader pass).
    {"vmaf_v1", 10, 660},
    {"vmaf_hdr", 40, 1200},
    {"vmaf_yuv_uv", 5, 265},  // VMAF YUV U/V planes alongside VMAF.
    {"psnr", 2, 0},
    {"psnr_yuv", 3, 20},
    {"psnr_yuv_mse", 3, 20},
    {"ssim", 3, 10},
    {"ssim_yuv", 5, 30},
    {"xpsnr", 5, 40},  // +2 device-local previous luma buffers (32 MB at 4K 10-bit).
    {"psnr_hvs", 20, 30},
    {"ms_ssim", 20, 0},
    {"ms_ssim_yuv", 30, 70},  // Includes MS-SSIM Y.
    {"cambi", 25, 50},  // Weighted at 25 (actual GPU time ~15) because running it with MS-SSIM YUV beside SSIMULACRA2 slowed 4K.
    {"ciede2000", 5, 40},
    {"3ssim", 10, 120},
    {"hdr_psnr", 5, 60},
    {"hdr_ssim", 10, 120},
    {"hdr_ms_ssim", 15, 140},
    {"ssimulacra2", 70, 1400},
    {"cvvdp", 105, 1050},  // Frame ring memory added separately by cvvdp_frames_mb().
    {"butteraugli", 150, 2250},
};
// Shared Vulkan context memory at 4K for MS-SSIM, CAMBI, and CIEDE2000 (allocated once).
constexpr int shared_context_mb = 430;
// Base scorer process VRAM at 4K for [8-bit, >8-bit].
constexpr int libvmaf_process_mb[] = {520, 1180};
constexpr int vship_process_mb[] = {370, 1000};
// Fraction of VRAM that stays constant regardless of resolution (~20%; 1080p uses 34-50% of 4K).
constexpr double fixed_memory_share = 0.2;
constexpr double pixels_4k = 3840.0 * 2160.0;

// Estimates VRAM for CVVDP's temporal frame ring (~0.25 s + 1 frame per stream, 3 float planes).
double cvvdp_frames_mb(double pixels, double fps) {
    const double held = 2 * std::ceil((std::isfinite(fps) && fps > 0 ? fps : 60.0) / 8) + 1;
    return 2 * held * 3 * sizeof(float) * pixels / (1 << 20);
}

// Maps a metric key to its metric_costs entry (grouping planes, chroma VMAF, and VMAF NEG).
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

// Thread-local active GPU share, used by gpu_retry_alone().
struct BoundShare {
    GpuLedger* ledger = nullptr;
    void* held = nullptr;
};
thread_local BoundShare bound_share;

// Prefer the exact Windows adapter. With an older engine or no LUID,
// use the lowest free-memory reading among namesakes as before.
std::optional<std::uint64_t> free_of_all_programs(const VulkanDevice& device) {
    constexpr std::uint32_t discrete = 2;
    std::optional<std::uint64_t> least;
    if (device.kind == discrete) {
        const auto query = vulkan_engine().device_luid;
        if (const auto luid = query ? query(device.index) : 0) {
            // A failed query must not substitute another card's memory.
            return platform::gpu_free_memory(luid);
        }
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

// Fraction of available unified memory on macOS that a GPU pass may use.
constexpr double macs_memory_share = 0.75;

std::optional<GpuFreeMemory> free_gpu_memory() {
    // Only load Vulkan in-process once an isolated GPU probe has proven it works; otherwise fall back to the fixed cap.
    if (isolation_program() && !vulkan_proven()) {
        return std::nullopt;
    }
    // Serialize reads so prepare_gpu_memory_reads() does not race with a task query.
    static std::mutex reading;
    const std::lock_guard lock(reading);
    try {
        const std::optional<VulkanDevice> device = chosen_vulkan_device(vulkan_devices());
        if (!device) {
            return std::nullopt;
        }
        // Skip system-wide free queries while an ended pass is still shutting down (its VRAM would skew the reading);
        // fall back to the driver budget capped by the last clean system-wide reading.
        static std::optional<std::pair<int, std::uint64_t>> last_free;  // {device_index, bytes}
        if (gpu_work_ending() == 0) {
            if (const std::optional<std::uint64_t> free = free_of_all_programs(*device)) {
                last_free = {device->index, *free};
                return GpuFreeMemory{*free, true};
            }
            last_free.reset();
        }
        std::optional<std::uint64_t> free;  // Driver-reported free budget.
        if (const std::optional<GpuMemory> memory = vulkan_memory(device->index); memory && memory->budget != 0) {
            free = memory->budget > memory->used ? memory->budget - memory->used : 0;
        }
        // On Apple Silicon, unified memory is shared with the OS; cap by available system RAM * macs_memory_share.
        // (Not applied to Ryzen AI Max, which has dedicated GPU memory outside OS available RAM.)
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
        return std::nullopt;  // Vulkan unavailable or device enumeration failed.
    }
}

// Human-readable description of which budget rule applied, for logging.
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

// Returns free_gpu_memory(), optionally capped by VML_GPU_MEMORY_BUDGET_MB for testing.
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
    if (counted.contains("psnr_yuv")) {
        counted.erase("psnr");
        counted.erase("psnr_yuv_mse");
    } else if (counted.contains("psnr_yuv_mse")) {
        counted.erase("psnr");
    }
    if (counted.contains("ssim_yuv")) {
        counted.erase("ssim");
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
    // Measured on an RTX 5090 (2026-12-16) with 4K 10-bit H.265: +120-152 MB for 4:2:2, +393-463 MB for 4:4:4.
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
        return true;  // An idle GPU always admits the first task regardless of cost.
    }
    const int heaviest = std::max(running.heaviest, next.heaviest());
    // When capacity is gpu_pass_alone, no second task may join (even zero-weight ones).
    return capacity != gpu_pass_alone && owner == running.owner && heaviest < gpu_runs_alone_weight &&
           running.weight + next.weight - heaviest <= capacity &&
           running.memory_mb + next.memory_mb <= memory_budget_mb;
}

bool gpu_is_small_integrated(const VulkanDevice& device) {
    constexpr std::uint32_t integrated = 1;
    if (device.kind != integrated) {
        return false;
    }
    // Match both Windows ("AMD Radeon(TM) 8060S Graphics") and Linux RADV names.
    const bool ryzen_ai_max = device.is_radeon() && (device.name.find("8060S") != std::string::npos ||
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
    if (load_.tasks == 0 && (capacity != gpu_pass_alone || cost.beside > 0)) {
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
    alone_.notify_all();  // Wake any queued task that may now be ready to retry.
    // Ready when first in queue, no other retry is active, and all active tasks have entered the queue
    // (preventing deadlock when two co-scheduled tasks fail simultaneously).
    const auto its_turn = [&] {
        return alone_queue_.front() == held && closed_for_ == nullptr &&
               static_cast<std::size_t>(load_.tasks) == alone_queue_.size();
    };
    if (on_retry) {
        const bool waits = !its_turn();
        lock.unlock();  // Callback may acquire run locks.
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
    closed_for_ = held;  // Block new admissions until this retry releases its share.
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
        (void)free_gpu_memory();  // Respects the same Vulkan-proven gate as the ledger.
    }
}

bool gpu_retry_alone(const CancelToken& cancel, const std::function<void(bool waits)>& on_retry) {
    if (bound_share.ledger == nullptr || !bound_share.ledger->retry_alone(cancel, on_retry)) {
        return false;
    }
    // Also wait for any recently ended GPU child processes to finish releasing VRAM.
    wait_for_ended_gpu_work(cancel, ended_gpu_work_wait);
    return true;
}

namespace {

// Tracks GPU child processes currently shutting down. Intentionally leaked so detached
// cleanup threads (isolated.cpp) can safely decrement it during process exit.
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
        // Poll cancellation every 100 ms while waiting.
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

// Cached small_integrated_gpu() results keyed by chosen GPU. The mutex is held during the probe
// so known_small_integrated_gpu() waits for an in-flight check.
struct GpuKindAnswers {
    std::mutex mutex;
    std::map<std::string, bool> small_integrated;
};
GpuKindAnswers& gpu_kind_answers() {
    static GpuKindAnswers answers;
    return answers;
}

// Cache key combining the user's chosen GPU and any VML_VMAF_VULKAN_DEVICE override.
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
    // Default to false (allow GPU sharing) if Vulkan is unavailable or the probe fails.
    bool small = false;
    if (isolation_program()) {
        try {
            const nlohmann::json answer =
                run_gpu_check("gpu-kind", "the GPU kind check", nlohmann::json::object(), cancel);
            small = answer.value("small_integrated", false);
        } catch (const Cancelled&) {
            throw;  // Do not cache a cancelled probe.
        } catch (const std::exception&) {
            small = false;  // Probe crashed or failed to start.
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
        return std::nullopt;  // Vulkan unavailable or enumeration failed.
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
