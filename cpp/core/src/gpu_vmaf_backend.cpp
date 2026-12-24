#include "vml/gpu_vmaf_backend.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <exception>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "vml/app_log.h"
#include "vml/cancel.h"
#include "vml/geometry.h"
#include "vml/gpu_checks.h"
#include "vml/gpu_choice.h"
#include "vml/gpu_plan.h"
#include "vml/isolated.h"
#include "vml/platform/gpus.h"
#include "vml/vmaf_cuda.h"
#include "vml/vmaf_v1_gpu.h"
#include "vml/vmaf_vulkan.h"

namespace vml {

namespace {

const app_log::Logger logger("vml.vmaf_gpu");

// Built-in VMAF models supported on GPU; custom model files run on CPU.
const std::map<std::string, std::string, std::less<>> built_in_gpu_models{
    {"version=vmaf_v0.6.1", "vmaf_v0.6.1"},
    {"version=vmaf_4k_v0.6.1", "vmaf_4k_v0.6.1"},
};
constexpr const char* neg_model = "vmaf_v0.6.1neg";

struct Probe {
    std::timed_mutex mutex;  // Held for the duration of a probe.
    std::optional<GpuVmafBackend> found;
    std::chrono::steady_clock::time_point found_at;
    std::chrono::steady_clock::time_point retry_12_bit{};
};

// Retry interval after a failed GPU probe (stale_failure()).
constexpr std::chrono::seconds failed_probe_retry{60};

Probe& probe_state() {
    static Probe probe;
    return probe;
}

// Backend probe order: prefer Vulkan (faster), fall back to CUDA on NVIDIA if Vulkan fails.
constexpr GpuApi backend_order[] = {GpuApi::vulkan, GpuApi::cuda};

// Runs the Vulkan VMAF probe in an isolated child when configured; sets `crashed` on child crash.
VulkanProbe probe_vulkan_apart(bool& crashed, const CancelToken& cancel) {
    if (!isolation_program()) {
        return probe_vulkan();
    }
    try {
        const nlohmann::json result =
            run_gpu_check("vulkan-probe", "the Vulkan VMAF probe", nlohmann::json::object(), cancel);
        VulkanProbe probe;
        result.at("available").get_to(probe.available);
        if (!result.at("device").is_null()) {
            probe.device = result.at("device").get<int>();
        }
        result.at("text").get_to(probe.text);
        probe.failed = result.value("failed", false);
        return probe;
    } catch (const IsolatedCrashError& error) {
        crashed = true;
        return {false, std::nullopt, error.what()};
    }
}

// Runs the CUDA VMAF probe in an isolated child when configured; sets `crashed` on child crash.
CudaProbe probe_cuda_apart(bool& crashed, const CancelToken& cancel) {
    if (!isolation_program()) {
        return probe_cuda();
    }
    try {
        const nlohmann::json result =
            run_gpu_check("cuda-probe", "libvmaf's GPU probe", nlohmann::json::object(), cancel);
        return {result.at("available").get<bool>(), result.at("text").get<std::string>()};
    } catch (const IsolatedCrashError& error) {
        crashed = true;
        return {false, error.what()};
    }
}

// Returns the user's chosen GPU name if it is not an NVIDIA adapter; nullopt if NVIDIA or unknown.
std::optional<std::string> chosen_gpu_not_nvidia() {
    const std::optional<std::string> chosen = chosen_gpu();
    if (!chosen) {
        return std::nullopt;
    }
    const std::vector<platform::GpuAdapter> adapters = platform::gpu_adapters();
    std::vector<std::string> names;
    for (const platform::GpuAdapter& adapter : adapters) {
        names.push_back(adapter.name);
    }
    if (adapters.empty()) {
        return std::nullopt;
    }
    const std::optional<std::size_t> index = chosen_among(names, *chosen);
    return index && adapters[*index].vendor_id == platform::nvidia_pci_vendor ? std::nullopt : chosen;
}

GpuVmafBackend probe_backends(const CancelToken& cancel) {
    std::string reasons;
    bool failed = false;  // True if a probe crashed, threw, or produced wrong scores.
    const auto add_reason = [&reasons](const std::string& reason) {
        reasons += (reasons.empty() ? "" : "; ") + reason;
    };
    for (const GpuApi backend : backend_order) {
        // Catch all probe errors so GPU VMAF degrades cleanly to CPU instead of aborting the run.
        try {
            if (backend == GpuApi::cuda) {
                const std::vector<unsigned> vendors = platform::gpu_vendor_ids();
                if (std::find(vendors.begin(), vendors.end(), platform::nvidia_pci_vendor) == vendors.end()) {
                    add_reason("no NVIDIA GPU");
                    continue;
                }
                if (const std::optional<std::string> other = chosen_gpu_not_nvidia()) {
                    add_reason("CUDA: the GPU chosen, " + *other + ", is not an NVIDIA GPU here");
                    continue;
                }
                const CudaProbe probe = probe_cuda_apart(failed, cancel);
                if (probe.available) {
                    return {GpuApi::cuda, std::nullopt, probe.text + " with CUDA"};
                }
                add_reason("CUDA: " + probe.text);
                continue;
            }
            const VulkanProbe probe = probe_vulkan_apart(failed, cancel);
            if (probe.available) {
                return {GpuApi::vulkan, probe.device, probe.text};
            }
            add_reason("Vulkan: " + probe.text);
            failed = failed || probe.failed;
        } catch (const Cancelled&) {
            throw;  // Propagate cancellation without caching a result.
        } catch (const std::exception& error) {
            const std::string api(gpu_api_text(backend));
            logger.warning("The " + api + " VMAF probe failed: " + error.what());
            add_reason(api + ": the GPU probe failed: " + error.what());
            failed = true;
        }
    }
    return {GpuApi::none, std::nullopt, reasons, failed};
}

// Test 12-bit arithmetic only when requested. A failure here must not
// disable the device for ordinary 8- and 10-bit comparisons.
bool verified_12_bit(int device, const CancelToken& cancel) {
    try {
        if (!isolation_program()) {
            return vulkan_12_bit_matches(device);
        }
        return run_gpu_check("vulkan-probe", "the 12-bit Vulkan VMAF probe", {{"device12", device}}, cancel)
            .value("available", false);
    } catch (const Cancelled&) {
        throw;
    } catch (const std::exception& error) {
        logger.warning("The 12-bit Vulkan probe failed: " + std::string(error.what()));
        return false;
    }
}

}  // namespace

GpuModels gpu_models(bool compute_vmaf, bool compute_vmaf_neg, const std::string& model, bool compute_vmaf_v1,
                     const std::string& model_v1) {
    GpuModels models;
    if (compute_vmaf || compute_vmaf_neg) {
        std::optional<std::string> version("");
        if (compute_vmaf) {
            const auto built_in = built_in_gpu_models.find(model);
            version = built_in != built_in_gpu_models.end() ? std::optional(built_in->second) : std::nullopt;
        }
        if (version) {
            if (compute_vmaf) {
                models.emplace_back("vmaf", *version);
            }
            if (compute_vmaf_neg) {
                models.emplace_back("vmaf_neg", neg_model);
            }
        }
    }
    if (compute_vmaf_v1) {
        models.emplace_back("vmaf_v1", model_v1);
    }
    return models;
}

GpuVmafBackend gpu_vmaf_backend(const CancelToken& cancel, bool check_12_bit) {
    Probe& probe = probe_state();
    const std::unique_lock lock = lock_unless_cancelled(probe.mutex, cancel);
    if (!probe.found) {
        probe.found = probe_backends(cancel);
        probe.found_at = std::chrono::steady_clock::now();
        logger.info((probe.found->backend == GpuApi::none ? "VMAF on the GPU unavailable: " : "VMAF on the GPU: ") +
                    probe.found->text);
        if (probe.found->backend == GpuApi::vulkan) {
            note_vulkan_proven();
        }
    }
    GpuVmafBackend& found = *probe.found;
    if (check_12_bit && !found.verified_12_bit && found.backend == GpuApi::vulkan && found.device &&
        std::chrono::steady_clock::now() >= probe.retry_12_bit) {
        found.verified_12_bit = verified_12_bit(*found.device, cancel);
        if (!found.verified_12_bit) {
            probe.retry_12_bit = std::chrono::steady_clock::now() + failed_probe_retry;
            logger.warning("12-bit Vulkan verification failed. Using CPU VMAF for 12-bit video.");
        }
    }
    return found;
}

bool stale_failure(bool on_cpu, std::chrono::steady_clock::duration age) {
    return on_cpu && age >= failed_probe_retry;
}

bool gpu_vmaf_probe_ready() {
    Probe& probe = probe_state();
    const std::unique_lock lock(probe.mutex, std::try_to_lock);
    return lock.owns_lock() && probe.found.has_value() &&
           !stale_failure(probe.found->backend == GpuApi::none, std::chrono::steady_clock::now() - probe.found_at);
}

void forget_failed_gpu_vmaf_probe() {
    Probe& probe = probe_state();
    const std::lock_guard lock(probe.mutex);
    if (probe.found &&
        stale_failure(probe.found->backend == GpuApi::none, std::chrono::steady_clock::now() - probe.found_at)) {
        probe.found.reset();
    }
}

GpuModels scores_on_gpu(bool compute_vmaf, bool compute_vmaf_neg, const std::string& model, bool enabled,
                        int bit_depth, std::optional<std::pair<int, int>> size, const CancelToken& cancel,
                        bool compute_vmaf_v1, const std::string& model_v1,
                        std::vector<std::pair<std::string, std::string>>* check_failures,
                        const GpuVmafBackend* backend) {
    if (!enabled || (bit_depth > 10 && bit_depth != 12)) {
        return {};
    }
    GpuModels models = gpu_models(compute_vmaf, compute_vmaf_neg, model, compute_vmaf_v1 && bit_depth <= 10, model_v1);
    const auto is_v1 = [](const auto& entry) { return entry.first == "vmaf_v1"; };
    const auto left_out = [check_failures](const std::string& key, const std::string& why) {
        if (check_failures != nullptr) {
            check_failures->emplace_back(key, why);
        }
    };
    std::string v1_failure;
    if (std::any_of(models.begin(), models.end(), is_v1) && !v1_on_gpu(model_v1, size, cancel, &v1_failure)) {
        std::erase_if(models, is_v1);
        if (!v1_failure.empty()) {
            left_out("vmaf_v1", v1_failure);
        }
    }
    // VMAF v1 always uses Vulkan regardless of which backend handles v0.6.1/NEG.
    if (!std::all_of(models.begin(), models.end(), is_v1)) {
        const GpuVmafBackend found = backend != nullptr ? *backend : gpu_vmaf_backend(cancel, bit_depth == 12);
        if (bit_depth == 12) {
            if (found.backend != GpuApi::vulkan || !found.device || !found.verified_12_bit) {
                if (!backend && found.backend == GpuApi::vulkan && found.device) {
                    for (const auto& entry : models) {
                        left_out(entry.first, "12-bit Vulkan verification failed");
                    }
                }
                return {};
            }
        } else if (found.backend == GpuApi::none ||
                   (found.backend == GpuApi::cuda && size && is_odd_size(size->first, size->second))) {
            for (const auto& entry : models) {
                if (found.check_failed && !is_v1(entry)) {
                    left_out(entry.first, found.text);
                }
            }
            std::erase_if(models, [&](const auto& entry) { return !is_v1(entry); });
        }
    }
    return models;
}

}  // namespace vml
