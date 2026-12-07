#include "vml/gpu_share.h"

#include <algorithm>
#include <chrono>
#include <set>

#include "vml/chroma_vmaf.h"
#include "vml/metrics.h"
#include "vml/vmaf_vulkan.h"

namespace vml {

namespace {

// A metric's weight and its GPU memory at 4K, beyond its process's own (decoders, frame rings, the device). Measured
// on an RTX 3070 at 3840x1608 and 1920x1080 (memory above idle, nvidia-smi; the gpu_pass_mixing notes).
struct MetricCost {
    std::string_view key;
    int weight;
    int memory_mb;
};
constexpr MetricCost metric_costs[] = {
    {"vmaf", 20, 100},  // with NEG: VIF's two gain limits come from one shader pass
    {"vmaf_v1", 15, 380},
    {"vmaf_hdr", 50, 630},
    {"vmaf_yuv_uv", 10, 150},  // VMAF YUV's U and V beside VMAF
    {"ms_ssim", 20, 150},
    {"ms_ssim_yuv", 25, 230},  // MS-SSIM is its Y
    {"cambi", 35, 190},
    {"ciede2000", 10, 140},
    {"ssimulacra2", 65, 840},
    {"cvvdp", 130, 1560},
    {"butteraugli", 145, 1490},
};
// A scorer process's own memory at 4K: libvmaf's (VMAF's task, the engine's pass) and Vship's.
constexpr int libvmaf_process_mb = 1000;
constexpr int vship_process_mb = 1020;
// GPU memory against picture size: about a quarter stays at any size (the measured 1080p figures are 41-50 % of
// 4K's, for a quarter of the pixels).
constexpr double fixed_memory_share = 0.25;
constexpr double pixels_4k = 3840.0 * 2160.0;

// The entry of metric_costs a key is counted under: planes as their metric, VMAF YUV's U and V as one, NEG as VMAF.
std::string_view costed_as(const std::string& key) {
    if (key == vmaf_u_key || key == vmaf_v_key) {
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

std::optional<std::uint64_t> vulkan_free_memory() {
    const std::optional<GpuMemory> memory = vulkan_memory(-1);
    if (!memory || memory->budget == 0) {
        return std::nullopt;
    }
    return memory->budget > memory->used ? memory->budget - memory->used : 0;
}

}  // namespace

GpuCost gpu_task_cost(bool vship, const std::vector<std::string>& keys, int width, int height, bool heavy_cpu) {
    std::set<std::string_view> counted;
    for (const std::string& key : keys) {
        counted.insert(costed_as(key));
    }
    if (counted.contains("ms_ssim_yuv")) {
        counted.erase("ms_ssim");
    }
    GpuCost cost;
    int memory_4k = vship ? vship_process_mb : libvmaf_process_mb;
    for (const MetricCost& metric : metric_costs) {
        if (counted.contains(metric.key)) {
            cost.weight += metric.weight;
            memory_4k += metric.memory_mb;
        }
    }
    if (heavy_cpu) {
        cost.weight = std::max(cost.weight, gpu_pass_capacity + 1);
    }
    const double pixels = width > 0 && height > 0 ? static_cast<double>(width) * height : pixels_4k;
    const double scale = fixed_memory_share + (1.0 - fixed_memory_share) * pixels / pixels_4k;
    cost.memory_mb = static_cast<int>(memory_4k * scale + 0.5);
    return cost;
}

int gpu_memory_budget_mb(std::optional<std::uint64_t> free_bytes) {
    if (!free_bytes) {
        return gpu_pass_memory_cap_mb;
    }
    const long long free_mb = static_cast<long long>(*free_bytes >> 20);
    return static_cast<int>(std::clamp<long long>(free_mb - gpu_memory_reserve_mb, 0, gpu_pass_memory_cap_mb));
}

bool gpu_admits(const GpuLoad& running, const GpuCost& next, const void* owner, int memory_budget_mb, bool serial) {
    if (running.tasks == 0) {
        return true;  // a task alone always starts, whatever it costs
    }
    return !serial && owner == running.owner && running.weight + next.weight <= gpu_pass_capacity &&
           running.memory_mb + next.memory_mb <= memory_budget_mb;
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

std::optional<GpuShare> GpuLedger::try_take(const GpuCost& cost, const void* owner, bool serial) {
    const std::lock_guard lock(mutex_);
    if (closed_for_ != nullptr || !alone_queue_.empty()) {
        return std::nullopt;
    }
    if (load_.tasks == 0 && !serial) {
        memory_budget_mb_ = gpu_memory_budget_mb(free_memory_ != nullptr ? free_memory_() : std::nullopt);
    }
    if (!gpu_admits(load_, cost, owner, memory_budget_mb_, serial)) {
        return std::nullopt;
    }
    const bool beside_others = load_.tasks > 0;
    for (GpuShare::Held& held : held_) {
        held.shared = held.shared || beside_others;
    }
    const auto held = held_.insert(held_.end(), GpuShare::Held{cost, beside_others, false});
    ++load_.tasks;
    load_.weight += cost.weight;
    load_.memory_mb += cost.memory_mb;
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
    alone_.notify_all();
}

bool GpuLedger::retry_alone(const CancelToken& cancel) {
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

GpuLedger& gpu_ledger() {
    static GpuLedger ledger(&vulkan_free_memory);
    return ledger;
}

bool gpu_retry_alone(const CancelToken& cancel) {
    return bound_share.ledger != nullptr && bound_share.ledger->retry_alone(cancel);
}

}  // namespace vml
