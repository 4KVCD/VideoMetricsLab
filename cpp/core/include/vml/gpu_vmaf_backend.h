// Which code scores VMAF on this PC's GPU, the Vulkan engine (vmaf_vulkan.h) or
// libvmaf's CUDA code (vmaf_cuda.h): the check of the GPU, asked once and kept, and
// which of a run's VMAF models it scores.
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

// The models of VMAF, NEG and VMAF v1 a run scores on the GPU, or none.
// VMAF with a custom model file is calculated on the CPU, and so is NEG
// beside it. `model` is the run's model= value ("version=vmaf_v0.6.1");
// `model_v1`, VMAF v1's "path=<file>".
GpuModels gpu_models(bool compute_vmaf, bool compute_vmaf_neg, const std::string& model,
                     bool compute_vmaf_v1 = false, const std::string& model_v1 = "");

// What scores VMAF on this PC's GPU (GpuVmafBackend): the Vulkan engine,
// libvmaf's CUDA code (an NVIDIA GPU whose Vulkan cannot), or none (the CPU
// scores VMAF).
enum class GpuApi { none, vulkan, cuda };

// As the log writes it ("the vulkan VMAF probe failed").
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

// What scores VMAF on this PC's GPU: the Vulkan engine, or else libvmaf's
// CUDA code (an NVIDIA GPU whose Vulkan cannot), the first that scores VMAF
// here.
struct GpuVmafBackend {
    GpuApi backend = GpuApi::none;
    std::optional<int> device;  // Vulkan's number for the GPU
    std::string text;           // what scores it ("Vulkan on ..."), or why the GPU does not
    // With no backend: a check crashed, failed with an error or scored
    // wrongly, rather than finding no GPU that scores VMAF.
    bool check_failed = false;
};

// The GPU's answer, found once and kept. Each backend is checked in a
// process of its own where a program to run it is set (isolated.h), as the
// Python app checks it, under `cancel`: a run's own token inside a run,
// gpu_probes_token() elsewhere. A check cancelled throws Cancelled and keeps
// no answer.
GpuVmafBackend gpu_vmaf_backend(const CancelToken& cancel);
// Whether gpu_vmaf_backend would answer now, without probing or waiting for a
// probe in progress, with an answer a run keeps: not a failure the window
// asks about again (stale_failure).
bool gpu_vmaf_probe_ready();

// Whether an answer found `age` ago is one the window's next run asks about
// again: that the CPU scores VMAF (`on_cpu`), found a minute or more ago. The
// failure may have passed (a driver being updated or restarted); kept, VMAF
// would be calculated on the CPU until the app restarted.
bool stale_failure(bool on_cpu, std::chrono::steady_clock::duration age);

// The window's check before a run (off its thread): forgets such an answer,
// so that gpu_vmaf_backend asks again.
void forget_failed_gpu_vmaf_probe();

// The models a run scores on the GPU (gpu_models), or none when its VMAF is
// calculated on the CPU: VMAF set to the CPU (`enabled`), a custom model, a
// comparison deeper than 10 bits, an odd width or height (`size`, where
// known), or no GPU that scores VMAF here (gpu_vmaf_backend). VMAF v1 is
// included where the GPU calculates it (vmaf_v1_check.h's v1_on_gpu). What
// the GPU does not score is left out, and FFmpeg's libvmaf calculates it.
// Each metric left out because a check of the GPU failed (crashed, or gave
// an error or wrong scores) goes to `check_failures` with why, where given.
// The checks it asks for run under `cancel` (gpu_vmaf_backend); `backend`,
// where given, is gpu_vmaf_backend's answer, already asked (GpuAnswers).
GpuModels scores_on_gpu(bool compute_vmaf, bool compute_vmaf_neg, const std::string& model, bool enabled,
                        int bit_depth, std::optional<std::pair<int, int>> size, const CancelToken& cancel,
                        bool compute_vmaf_v1 = false, const std::string& model_v1 = "",
                        std::vector<std::pair<std::string, std::string>>* check_failures = nullptr,
                        const GpuVmafBackend* backend = nullptr);

}  // namespace vml
