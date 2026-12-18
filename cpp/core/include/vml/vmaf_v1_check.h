// GPU VMAF v1 capability probing, caching, and model/size eligibility checks.
#pragma once

#include <optional>
#include <string>
#include <utility>

#include "vml/cancel.h"
#include "vml/vmaf_vulkan.h"

namespace vml {

// Generates deterministic 960x720 integer-arithmetic probe frame pairs
// (textured motion with blurred/noisy distorted frames) identical on every PC.
VulkanProbeFrames v1_probe_frames(int bits, int count = 4);
inline constexpr int v1_probe_width = 960, v1_probe_height = 720;

// On arm64 (Apple Silicon), SpEED is validated independently so a Metal rounding
// mismatch falls back SpEED alone to CPU while keeping the other features on GPU.
#ifdef __aarch64__
inline constexpr bool speed_checked_apart = true;
#else
inline constexpr bool speed_checked_apart = false;
#endif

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

// Runs the in-process VMAF v1 GPU self-test: verifies shared Vulkan shaders,
// then compares all four VMAF v1 features at 8-bit and 10-bit (5-frame motion
// window) bit-for-bit against libvmaf CPU (plus 16-bit odd-sized noisy chroma
// for SpEED when `speed_checked_apart` is true).
V1Probe probe_v1();

// Cached probe_v1() result, executed in an isolated child process when configured.
V1Probe v1_available(const CancelToken& cancel);
// True if v1_available() can return immediately from cache without blocking.
bool v1_probe_ready();
// Clears a transient failed V1Probe so the next call re-probes.
void forget_failed_v1_probe();

// True if SpEED should run on GPU for VMAF v1 / HDR VMAF (checks v1_available()
// when `speed_checked_apart` is true, else always true).
bool speed_on_gpu(const CancelToken& cancel);

// True if VMAF v1 with `model` ("path=<file>" or empty for Auto) and optional
// `size` can run on GPU. Writes probe failure details to `check_failure` if failed.
bool v1_on_gpu(const std::string& model, std::optional<std::pair<int, int>> size, const CancelToken& cancel,
               std::string* check_failure = nullptr);

}  // namespace vml
