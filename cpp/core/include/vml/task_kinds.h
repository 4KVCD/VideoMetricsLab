// What a video's task is, where it waits and runs, and how far it is
// (MetricTask, TaskSnapshot, PassTiming). A kind and a state are written as
// text only at their boundary, in the words they have always been written
// in: the run record's "task", the command line's progress "state".
#pragma once

#include <string_view>

#include "vml/device.h"  // a task's queue, where its run line shows it, what it waits for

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

// How far a task is. `cancelled`: the run's cancel stopped it, or kept it
// from finishing. `queued` is a later pass of a task, on its run line only
// (run_line.cpp's MetricUnit); a task itself is never queued.
enum class TaskStatus { starting, waiting, running, done, failed, cancelled, queued };

// Whether a task in `status` has ended: done, failed or cancelled.
constexpr bool task_ended(TaskStatus status) {
    return status == TaskStatus::done || status == TaskStatus::failed || status == TaskStatus::cancelled;
}

// As the command line's progress events write it ("state").
constexpr std::string_view task_status_text(TaskStatus status) {
    switch (status) {
    case TaskStatus::waiting:
        return "waiting";
    case TaskStatus::running:
        return "running";
    case TaskStatus::done:
        return "done";
    case TaskStatus::failed:
        return "failed";
    case TaskStatus::cancelled:
        return "cancelled";
    case TaskStatus::queued:
        return "queued";
    case TaskStatus::starting:
        break;
    }
    return "starting";
}

}  // namespace vml
