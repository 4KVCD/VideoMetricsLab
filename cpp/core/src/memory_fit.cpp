#include "vml/memory_fit.h"

#include <algorithm>
#include <new>
#include <string_view>
#include <utility>

#include "vml/app_log.h"
#include "vml/gpu_share.h"
#include "vml/metric_places.h"
#include "vml/metrics.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"
#include "vml/vship_run.h"

namespace vml {

namespace {

// Maps a metric key to its indivisible memory-splitting group (planes share their parent metric;
// vmaf_yuv groups with vmaf; psnr_yuv_mse groups with psnr_yuv).
std::string group_name(const std::string& key) {
    const std::string_view name = scored_by(key);
    return name == "vmaf_yuv" ? "vmaf" : name == "psnr_yuv_mse" ? "psnr_yuv" : std::string(name);
}

const app_log::Logger logger("vml.memory_fit");

constexpr std::uint64_t megabyte = 1ull << 20;

// What a split has to free (MB) to be worth another decode of both videos.
constexpr int split_worth_mb = 512;

std::string megabytes(std::uint64_t bytes) { return std::to_string(bytes / megabyte) + " MB"; }

}  // namespace

std::vector<std::vector<std::string>> memory_groups(const std::vector<std::string>& keys) {
    std::vector<std::string> names;
    std::vector<std::vector<std::string>> groups;
    for (const std::string& key : keys) {
        const std::string name = group_name(key);
        const auto found = std::find(names.begin(), names.end(), name);
        if (found == names.end()) {
            names.push_back(name);
            groups.push_back({key});
        } else {
            groups[static_cast<std::size_t>(found - names.begin())].push_back(key);
        }
    }
    return groups;
}

bool group_uses_gpu_memory(const std::vector<std::string>& group) {
    if (group.empty()) {
        return false;
    }
    const std::string name = group_name(group.front());
    return is_vmaf_model_key(name) || follows_vulkan_engine(name) ||
           (is_perceptual_metric(name) && scorer_of(name) != MetricScorer::structural_cpu);
}

std::size_t memory_split_groups(const std::vector<std::string>& keys, bool gpu) {
    const std::vector<std::vector<std::string>> groups = memory_groups(keys);
    return gpu ? static_cast<std::size_t>(std::count_if(groups.begin(), groups.end(), group_uses_gpu_memory))
               : groups.size();
}

std::optional<std::pair<std::vector<std::string>, std::vector<std::string>>> halve_metrics(
    const std::vector<std::string>& keys, bool gpu) {
    const std::size_t splittable = memory_split_groups(keys, gpu);
    if (splittable < 2) {
        return std::nullopt;
    }
    const std::size_t first_count = (splittable + 1) / 2;
    std::pair<std::vector<std::string>, std::vector<std::string>> halves;
    std::size_t placed = 0;  // Number of splittable groups placed into the first half.
    for (const std::vector<std::string>& group : memory_groups(keys)) {
        const bool splits = !gpu || group_uses_gpu_memory(group);
        std::vector<std::string>& half = !splits || placed < first_count ? halves.first : halves.second;
        half.insert(half.end(), group.begin(), group.end());
        placed += splits ? 1 : 0;
    }
    return halves;
}

bool split_frees_memory(const std::vector<std::string>& keys, int width, int height, double fps, bool deep) {
    const auto halves = halve_metrics(keys, false);
    if (!halves) {
        return false;
    }
    const auto held = [&](const std::vector<std::string>& metrics) {
        return gpu_task_cost(false, metrics, width, height, false, fps, deep).memory_mb;
    };
    return held(keys) - std::max(held(halves->first), held(halves->second)) >= split_worth_mb;
}

MemoryWatch::MemoryWatch(const std::vector<std::string>& keys, GpuReader gpu_memory, HeadroomReader headroom,
                         bool split_frees_ram)
    : watch_gpu_(gpu_memory && memory_split_groups(keys, true) >= 2),
      watch_ram_(memory_split_groups(keys, false) >= 2),
      gpu_memory_(std::move(gpu_memory)),
      headroom_(std::move(headroom)),
      split_frees_ram_(split_frees_ram) {}

bool MemoryWatch::check(long long done) {
    const std::lock_guard lock(mutex_);
    if (!active() || shortage_ || checked_ >= checks) {
        return false;
    }
    if (!first_done_) {
        first_done_ = done;  // Skip the first progress tick (first frame pair may not be allocated/scored yet).
        return false;
    }
    if (done <= *first_done_) {
        return false;
    }
    ++checked_;
    shortage_ = look();
    return shortage_.has_value();
}

std::optional<MemoryShortage> MemoryWatch::shortage() const {
    const std::lock_guard lock(mutex_);
    return shortage_;
}

std::optional<MemoryShortage> MemoryWatch::look() {
    if (watch_gpu_) {
        if (std::optional<GpuMemory> memory = gpu_memory_()) {
            if (const std::optional<std::uint64_t> cap = memory_test_cap("VML_GPU_MEMORY_BUDGET_MB")) {
                memory->budget = std::min(memory->budget, *cap);
            }
            if (checked_ == 1) {
                logger.info("The pass's GPU memory: " + megabytes(memory->used) + " used of " +
                            megabytes(memory->budget) + ", " + megabytes(memory->spilled) + " in the PC's memory");
            }
            if (memory->spilled > 0 || memory->used > memory->budget) {
                return MemoryShortage{true, "the GPU's memory is full (" + megabytes(memory->used) + " used of " +
                                                megabytes(memory->budget) +
                                                (memory->spilled > 0 ? ", " + megabytes(memory->spilled) +
                                                                           " in the PC's memory instead"
                                                                     : std::string()) +
                                                ")"};
            }
        }
    }
    if (watch_ram_ && headroom_) {
        std::optional<unsigned long long> left = headroom_();
        if (const std::optional<std::uint64_t> cap = memory_test_cap("VML_MEMORY_HEADROOM_MB"); left && cap) {
            left = std::min<unsigned long long>(*left, *cap);
        }
        if (left && *left < headroom_floor && !split_frees_ram_) {
            if (!std::exchange(told_, true)) {
                logger.info("The PC's memory is nearly full (" + megabytes(*left) +
                            " left); the pass goes on, as its metrics apart would take almost as much");
            }
        } else if (left && *left < headroom_floor) {
            return MemoryShortage{false, "the PC's memory is nearly full (" + megabytes(*left) + " left)"};
        }
    }
    return std::nullopt;
}

std::optional<bool> memory_refused(const std::exception& error) {
    const std::string_view text = error.what();
    if (text.find("out of GPU memory") != std::string_view::npos) {
        return true;
    }
    if (dynamic_cast<const std::bad_alloc*>(&error) != nullptr ||
        text.find("(libvmaf error -12)") != std::string_view::npos ||
        text.find("bad allocation") != std::string_view::npos ||
        text.find("std::bad_alloc") != std::string_view::npos) {
        return false;
    }
    return std::nullopt;
}

std::optional<std::uint64_t> memory_test_cap(const char* variable) {
    const std::string text(python_strip(platform::environment_variable(variable).value_or("")));
    if (text.empty()) {
        return std::nullopt;
    }
    try {
        return static_cast<std::uint64_t>(std::stoull(text)) * megabyte;
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

}  // namespace vml
