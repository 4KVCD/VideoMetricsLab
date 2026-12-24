// GPU VMAF backend probing (Vulkan preferred, CUDA fallback), caching, and
// GPU-eligible VMAF model selection.
#pragma once

#include <chrono>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "vml/cancel.h"
#include "vml/gpu_plan.h"

namespace vml {

// Returns GPU-eligible VMAF/NEG/v1 models for a run. Custom model files
// (and NEG alongside them) stay on the CPU.
GpuModels gpu_models(bool compute_vmaf, bool compute_vmaf_neg, const std::string& model,
                     bool compute_vmaf_v1 = false, const std::string& model_v1 = "");

// Available GPU VMAF execution backend.
enum class GpuApi { none, vulkan, cuda };

// Lowercase log name for a GpuApi ("vulkan", "cuda", or "none").
constexpr std::string_view gpu_api_text(GpuApi api) {
    switch (api) {
    case GpuApi::vulkan:
        return "vulkan";
    case GpuApi::cuda:
        return "cuda";
    case GpuApi::none:
        break;
    }
    return "none";
}

// Result of probing Vulkan and CUDA VMAF backends on this machine.
struct GpuVmafBackend {
    GpuApi backend = GpuApi::none;
    std::optional<int> device;  // Vulkan device index
    std::string text;           // human-readable description or refusal reason
    // True when `none` was caused by a probe crash/error/bad score rather than no GPU.
    bool check_failed = false;
    bool verified_12_bit = false;  // independent of the ordinary 8/10-bit checks
};

// Probes and caches the GPU VMAF backend (isolated child process when configured).
// Cancelled probes throw Cancelled without caching.
GpuVmafBackend gpu_vmaf_backend(const CancelToken& cancel, bool check_12_bit = false);
// Returns true if a non-stale cached backend result is already available.
bool gpu_vmaf_probe_ready();

// Returns true if a cached CPU fallback is old enough (>= 1 minute) to retry
// probing before the next GUI run (e.g., after a driver restart).
bool stale_failure(bool on_cpu, std::chrono::steady_clock::duration age);

// Clears a stale CPU-fallback probe cache so gpu_vmaf_backend() re-probes.
void forget_failed_gpu_vmaf_probe();

// Determines which VMAF/NEG/v1 models can run on the GPU given `enabled`,
// `bit_depth` (12-bit requires verified Vulkan v0/NEG), `size` (CUDA's v0/NEG was never checked at an odd one),
// and GPU probes (appending any probe errors to `check_failures`). Reuses `backend` if already probed.
// Models omitted here fall back to FFmpeg libvmaf on the CPU.
GpuModels scores_on_gpu(bool compute_vmaf, bool compute_vmaf_neg, const std::string& model, bool enabled,
                        int bit_depth, std::optional<std::pair<int, int>> size, const CancelToken& cancel,
                        bool compute_vmaf_v1 = false, const std::string& model_v1 = "",
                        std::vector<std::pair<std::string, std::string>>* check_failures = nullptr,
                        const GpuVmafBackend* backend = nullptr);

}  // namespace vml
