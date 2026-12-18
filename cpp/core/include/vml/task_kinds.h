// Task categories for MetricTask and PassTiming, serialized as the "task" field
// in run records.
#pragma once

#include <string_view>

namespace vml {

// Execution backend for a task: FFmpeg (including Vulkan engine CPU-route lane),
// GPU VMAF, GPU Vship perceptual metrics, or CPU SSIMULACRA2/Butteraugli.
enum class TaskKind { ffmpeg, gpu_vmaf, perceptual, perceptual_cpu };

// Serializes TaskKind for run records (PassTiming "task" field).
constexpr std::string_view task_kind_text(TaskKind kind) {
    switch (kind) {
    case TaskKind::gpu_vmaf:
        return "vmaf_gpu";
    case TaskKind::perceptual:
        return "perceptual";
    case TaskKind::perceptual_cpu:
        return "perceptual_cpu";
    case TaskKind::ffmpeg:
        break;
    }
    return "ffmpeg";
}

}  // namespace vml
