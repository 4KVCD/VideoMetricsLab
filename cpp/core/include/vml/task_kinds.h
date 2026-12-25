// Task categories for MetricTask and PassTiming, serialized as the "task" field
// in run records.
#pragma once

#include <string_view>

namespace vml {

// Execution backend for a task: FFmpeg (including Vulkan engine CPU-route lane),
// GPU VMAF, GPU Vship, or built-in direct scorers (CPU SSIMULACRA2/Butteraugli
// and CPU/Vulkan 3-SSIM/HDR PU21).
enum class TaskKind { ffmpeg, gpu_vmaf, vship_gpu, direct_builtin };

// Serializes TaskKind for run records (PassTiming "task" field).
// Legacy "perceptual"/"perceptual_cpu" strings are kept for JSON compatibility
// with existing run records.
constexpr std::string_view task_kind_text(TaskKind kind) {
    switch (kind) {
    case TaskKind::gpu_vmaf:
        return "vmaf_gpu";
    case TaskKind::vship_gpu:
        return "perceptual";
    case TaskKind::direct_builtin:
        return "perceptual_cpu";
    case TaskKind::ffmpeg:
        break;
    }
    return "ffmpeg";
}

}  // namespace vml
