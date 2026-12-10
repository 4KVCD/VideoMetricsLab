// The state of a running video's task, as the programs show it (job_runner.h).
#pragma once

#include <array>
#include <optional>
#include <string>
#include <vector>

#include "vml/device.h"
#include "vml/ffmpeg_run.h"
#include "vml/hardware_decoding.h"
#include "vml/run_status.h"
#include "vml/task_kinds.h"

namespace vml {

// The state of one of a video's tasks, for its run line (run_line.h).
struct TaskSnapshot {
    TaskKind kind = TaskKind::ffmpeg;
    std::vector<std::string> metric_keys;
    // Where it is shown: the queue it waits in, but the CPU for MetricTask::engine_lane's, a CPU-route task in the
    // GPU's queue whose metrics are shown as the GPU's once its scorer says so (gpu_keys).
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
    long long total = 0;     // 0: not known; the frames done: the last is in (whole_so_far)
    long long expected = 0;  // the total last known: for a bar, and for programs, once its videos have gone on past it
    double fps = 0.0;
    TaskStatus state = TaskStatus::starting;  // any but queued
    // Whether the pass under way has counted a frame since it began, or began again: until then the figures are what
    // the task had reached before, and the pass starts.
    bool pass_counts = true;
    // What a waiting task waits for: the turn of its queue, which these of the video's metrics hold, or others': of
    // another video or run. Nobody holds it where neither does: it starts in a moment.
    std::optional<Device> waiting_for;
    std::vector<std::string> waiting_on;
    bool waiting_on_others = false;
    // What it does before its first frames, with how far that is.
    Activity activity = Activity::none;
    std::optional<StepProgress> activity_progress;
    // Why metrics of it start again, until the first frame is counted: `restarting` (none: all of them), of which
    // `to_cpu` go on on the CPU.
    Restart restart = Restart::none;
    std::vector<std::string> restarting;
    std::vector<std::string> to_cpu;
    // Of a task in the GPU's queue, until it counts frames: its metrics the CPU will calculate, as Vship found no GPU.
    std::vector<std::string> cpu_planned;
    std::optional<FallbackNote> note;  // its latest fallback's, for the video's results: not shown on the run line
    // The last decode plan its statuses named: where it decodes each video,
    // for the run line. A video vvdec-vulkan decodes has
    // vvdec_decoder here, which is not one of FFmpeg's decoders: this copy is
    // only for showing.
    std::optional<HardwareDecoding> decode;
    // The CPU metrics scored beside the next snapshot's pass (MetricTask::cpu_beside), from the same task: those
    // of them the GPU calculates (gpu_keys) are in that pass.
    bool beside = false;
};

}  // namespace vml
