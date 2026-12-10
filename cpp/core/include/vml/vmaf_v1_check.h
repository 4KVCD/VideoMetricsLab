// Whether VMAF v1 is calculated with the GPU on this PC: its check, asked once and
// kept, and whether a run's model and size go there.
#pragma once

#include <optional>
#include <string>
#include <utility>

#include "vml/cancel.h"
#include "vml/vmaf_vulkan.h"

namespace vml {

// The probe's frame pairs (reference frames, distorted frames), at 960x720:
// textured and moving, the test frames blurred and noisy, made with integer
// arithmetic only, so they are the same bytes on every PC, and the Python
// app's own.
VulkanProbeFrames v1_probe_frames(int bits, int count = 4);
inline constexpr int v1_probe_width = 960, v1_probe_height = 720;

// Whether SpEED has an answer of its own in the check of the GPU
// (V1Probe::speed): on arm64 (Apple silicon), where Metal's compiler, not
// the shader, could change how it is rounded, and libvmaf calculates it
// about as fast. Elsewhere a wrong SpEED fails the whole check.
#ifdef __aarch64__
inline constexpr bool speed_checked_apart = true;
#else
inline constexpr bool speed_checked_apart = false;
#endif

// Whether VMAF v1 is calculated with the GPU on this PC, and what the GPU
// is or why not.
struct V1Probe {
    bool available = false;
    std::string text;
    // The check crashed, failed with an error or gave wrong values, rather
    // than finding no GPU that calculates VMAF v1.
    bool failed = false;
    // No later check in this process would pass: the models are not there, or
    // the GPU gave wrong values (a check takes 1 to 5 s). Any other failure may
    // have passed a minute later (stale_failure, gpu_vmaf_backend.h).
    bool lasting = false;
    // Whether the GPU calculates SpEED too (speed_checked_apart): false, and
    // the other features still on the GPU, where only SpEED's values were
    // wrong.
    bool speed = true;
};

// The check of the GPU, in this process: the Vulkan check of the shaders
// VMAF v0.6.1 shares with it, then the four features of a few frames at 8
// and at 10 bits, with the five-frame motion window, held to libvmaf's CPU
// values to the last bit. A driver that compiles a shader wrongly gives
// wrong scores, not an error. Where SpEED has an answer of its own
// (speed_checked_apart), it is also held to libvmaf's on noisy chroma of an
// uneven size, made smaller first, at 16 bits (HDR VMAF's input).
V1Probe probe_v1();

// probe_v1's answer, found once, in a process of its own where a program to
// run it is set (isolated.h), under `cancel` (as gpu_vmaf_backend's).
V1Probe v1_available(const CancelToken& cancel);
// Whether v1_available would answer now, without probing or waiting for a
// probe in progress, with an answer a run keeps (as gpu_vmaf_probe_ready).
bool v1_probe_ready();
// The window's check before a run: forgets a failure that may have passed, so
// that v1_available asks again (as forget_failed_gpu_vmaf_probe).
void forget_failed_v1_probe();

// Whether SpEED goes on the GPU where VMAF v1's engine calculates the
// features, VMAF v1's or HDR VMAF's: v1_available's answer, asked under
// `cancel`, where SpEED has one of its own (speed_checked_apart); else yes.
bool speed_on_gpu(const CancelToken& cancel);

// Whether a run's VMAF v1 is calculated with the GPU: `model` (its
// "path=<file>", or empty while Auto is not yet resolved) is a VMAF v1 model,
// `size`, where known, leaves SpEED blocks to score, and the GPU passed its
// check. Where that check failed (V1Probe::failed), why goes to
// `check_failure`, where given. The check runs under `cancel`.
bool v1_on_gpu(const std::string& model, std::optional<std::pair<int, int>> size, const CancelToken& cancel,
               std::string* check_failure = nullptr);

}  // namespace vml
