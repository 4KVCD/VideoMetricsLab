// What a video's task is (MetricTask, PassTiming). A kind is written as text only at its boundary, in the words it has
// always been written in: the run record's "task".
#pragma once

#include <string_view>

namespace vml {

// What calculates a task's metrics: FFmpeg (the Vulkan engine's CPU-route
// lane too, MetricTask::engine_lane), VMAF on the GPU, Vship's perceptual
// metrics on the GPU, or SSIMULACRA2 and Butteraugli on the CPU.
enum class TaskKind { ffmpeg, gpu_vmaf, perceptual, perceptual_cpu };

// As the run record writes it (PassTiming's "task").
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
