// The state of a running video's task, as the programs show it (job_runner.h).
#pragma once

#include <array>
#include <optional>
#include <string>
#include <vector>

#include "vml/device.h"
#include "vml/ffmpeg_run.h"
#include "vml/hardware_decoding.h"
#include "vml/task_kinds.h"

namespace vml {

// The state of one of a video's tasks, for its run line (run_line.h).
struct TaskSnapshot {
    TaskKind kind = TaskKind::ffmpeg;
    std::vector<std::string> metric_keys;
    // Where it is shown: the queue it waits in, but the CPU for MetricTask::engine_lane's, a CPU-route task in the
    // GPU's queue whose metrics are shown as the GPU's once its scorer says so (gpu_keys). gpu_queue is the queue.
    Device lane = Device::cpu;
    // The metrics the CPU is calculating since VMAF on the GPU failed; the
    // progress figures are then theirs.
    std::vector<std::string> cpu_keys;
    // Of the metrics it calculates on the CPU, those the GPU calculates in
    // the same pass (CIEDE2000, CAMBI and MS-SSIM, as its CPU scorers say:
    // StatusKind::metrics_on_gpu): shown as GPU metrics.
    std::vector<std::string> gpu_keys;
    std::vector<std::string> done_keys;  // the metrics it has scores for
    // The metrics of each of its passes, in order: Vship's as planned, then
    // as each starts, with any retry after the others; any other task's
    // metrics as one pass.
    std::vector<std::vector<std::string>> passes;
    // The pass under way: its number, how many there are, and the task's
    // progress count when it started, from which the pass's own is counted.
    std::optional<std::array<long long, 3>> phase;
    long long current = 0;
    long long total = 0;
    double fps = 0.0;
    TaskStatus state = TaskStatus::starting;  // any but queued
    std::optional<Device> waiting_for;        // what a waiting task waits for
    RunStatus step;                           // its latest status
    // The last decode plan its statuses named: where it decodes each video,
    // for the window's "Decoder: ...". A video vvdec-vulkan decodes has
    // vvdec_decoder here, which is not one of FFmpeg's decoders: this copy is
    // only for showing.
    std::optional<HardwareDecoding> decode;
    // The CPU metrics scored beside the next snapshot's pass (MetricTask::cpu_beside), from the same task: those
    // of them the GPU calculates (gpu_keys) are in that pass.
    bool beside = false;
    // It is in the GPU's queue: while it runs it holds the video's GPU turn, even with its metrics on the CPU (the
    // engine's task, lane "cpu", or one the CPU took over).
    bool gpu_queue = false;
};

}  // namespace vml
