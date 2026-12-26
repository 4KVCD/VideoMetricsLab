// Probe results are values. Using them in task plans and CLI reports does not require a scorer ABI.
#pragma once

#include <optional>
#include <string>
#include <string_view>

namespace vml {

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

// Cached result of probing GPU VMAF v1 support.
struct V1Probe {
    bool available = false;
    std::string text;
    // True if the probe crashed, errored, or produced wrong values (vs no eligible GPU).
    bool failed = false;
    // True for permanent failures (missing models or wrong shader results) that should not be retried.
    bool lasting = false;
    // True if SpEED passed on GPU (when speed_checked_apart is true, false keeps other features on GPU).
    bool speed = true;
};

}  // namespace vml
