// The line that says how far a video's metrics are (run_line.h), held to
// the Python app's own (run_line.json): from snapshots of the video's tasks,
// with its tooltip, its "Decoder: ..." text, and the steps and metric
// numbers it shows.
#include "vml/run_line.h"

#include <gtest/gtest.h>

#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "reference.h"
#include "vml/ffmpeg_run.h"

namespace vml {
namespace {

using Json = nlohmann::json;

RunStatus status_from(const Json& item) {
    const std::string kind = item["kind"].get<std::string>();
    return {item["text"].get<std::string>(),
            kind == "starting"          ? StatusKind::starting
            : kind == "gpu_pass"        ? StatusKind::gpu_pass
            : kind == "gpu_wait"        ? StatusKind::gpu_wait
            : kind == "gpu_vmaf_failed" ? StatusKind::gpu_vmaf_failed
                                        : StatusKind::step,
            item["brief"].get<std::string>()};
}

// A task's state as the fixture writes it (task_status_text's words).
TaskStatus status_named(const std::string& text) {
    for (const TaskStatus status : {TaskStatus::starting, TaskStatus::waiting, TaskStatus::running, TaskStatus::done,
                                    TaskStatus::failed, TaskStatus::cancelled, TaskStatus::queued}) {
        if (text == task_status_text(status)) {
            return status;
        }
    }
    throw std::invalid_argument("not a task state: " + text);
}

// The fixture's "GPU" or "CPU", or nothing ("").
std::optional<Device> place_named(const std::string& text) {
    return text.empty() ? std::nullopt : std::optional(text == "GPU" ? Device::gpu : Device::cpu);
}

// A task as the Python app's fixture gives it. Its "backend" is not read: the line does not show a task's kind.
TaskSnapshot snapshot_from(const Json& item) {
    TaskSnapshot snapshot;
    snapshot.metric_keys = item["metric_keys"].get<std::vector<std::string>>();
    snapshot.lane = item["lane"].get<std::string>() == "gpu" ? Device::gpu : Device::cpu;
    snapshot.gpu_queue = snapshot.lane == Device::gpu;  // the Python app's GPU queue held only these
    snapshot.cpu_keys = item["cpu_keys"].get<std::vector<std::string>>();
    snapshot.done_keys = item["done_keys"].get<std::vector<std::string>>();
    snapshot.passes = item["passes"].get<std::vector<std::vector<std::string>>>();
    if (!item["phase"].is_null()) {
        snapshot.phase = item["phase"].get<std::array<long long, 3>>();
    }
    snapshot.current = item["current"].get<long long>();
    snapshot.total = item["total"].get<long long>();
    snapshot.fps = test::reference_number(item["fps"]).value();
    snapshot.state = status_named(item["state"].get<std::string>());
    snapshot.waiting_for = place_named(item["waiting_for"].get<std::string>());
    snapshot.step = status_from(item["step"]);
    if (const Json& decode = item["decode"]; !decode.is_null()) {
        const auto hwaccel = [](const Json& value) {
            return value.is_null() ? std::nullopt : std::optional(value.get<std::string>());
        };
        snapshot.decode = HardwareDecoding{hwaccel(decode["source"]), hwaccel(decode["distorted"])};
    }
    return snapshot;
}

TEST(RunLine, IsThePythonAppsLine) {
    const Json reference = test::load_reference("run_line.json");
    ASSERT_FALSE(reference["lines"].empty());
    for (const Json& item : reference["lines"]) {
        std::vector<TaskSnapshot> tasks;
        for (const Json& task : item["tasks"]) {
            tasks.push_back(snapshot_from(task));
        }
        const std::string name = item["name"].get<std::string>();
        const MetricLine line = metric_line(tasks, item["paused"].get<bool>());
        EXPECT_EQ(line.parts, item["line"].get<std::vector<std::string>>()) << name;
        EXPECT_EQ(line.tooltip, item["tooltip"].get<std::string>()) << name;
        EXPECT_EQ(line.plans.empty() ? "" : decoder_text(line.plans, false), item["decoder"].get<std::string>())
            << name;
        EXPECT_EQ(line.plans.empty() ? "" : decoder_text(line.plans, true),
                  item["decoder_source_only"].get<std::string>())
            << name;
    }
    for (const Json& item : reference["steps"]) {
        EXPECT_EQ(step_text(status_from(item["status"])), item["text"].get<std::string>()) << item["status"].dump();
    }
    for (const Json& item : reference["numbers"]) {
        EXPECT_EQ(numbers_text(item["numbers"].get<std::vector<int>>()), item["text"].get<std::string>());
    }
}

// A task in the CPU's queue whose scorer gave CIEDE2000 and CAMBI to the GPU
// (gpu_keys, from a metrics_on_gpu status): the line names them GPU metrics,
// as the results do, with the pass's figures; the rest stay CPU metrics.
TEST(RunLine, MetricsTheGpuTakesFromTheCpusTaskAreGpuMetrics) {
    TaskSnapshot task;
    task.kind = TaskKind::ffmpeg;
    task.lane = Device::cpu;
    task.metric_keys = {"psnr", "cambi", "ciede2000"};
    task.passes = {task.metric_keys};
    task.state = TaskStatus::running;
    task.current = 300;
    task.total = 1000;
    task.fps = 30.0;
    EXPECT_EQ(metric_line({task}, false).parts,
              (std::vector<std::string>{"CPU metrics 1–3 of 3: PSNR, CAMBI, CIEDE2000 (ΔE) 30.0% (30.0 fps, "
                                        "0:00:23 remaining)"}));
    task.gpu_keys = {"ciede2000", "cambi"};
    EXPECT_EQ(metric_line({task}, false).parts,
              (std::vector<std::string>{
                  "CPU metrics 1 of 1: PSNR 30.0% (30.0 fps, 0:00:23 remaining)",
                  "GPU metrics 1–2 of 2: CAMBI, CIEDE2000 (ΔE) 30.0% (30.0 fps, 0:00:23 remaining)"}));
    // Done: each where it was calculated.
    task.state = TaskStatus::done;
    task.done_keys = task.metric_keys;
    const std::string tooltip = metric_line({task}, false).tooltip;
    EXPECT_NE(tooltip.find("GPU metrics"), std::string::npos) << tooltip;
    EXPECT_NE(tooltip.find("CPU metrics"), std::string::npos) << tooltip;
}

// The CPU metrics scored beside VMAF's GPU pass (a beside snapshot, then the
// pass's own, of one task): VMAF YUV's U and V, which the GPU calculates in
// that pass, are on the line in the same part as VMAF.
TEST(RunLine, MetricsTheGpuScoresBesideAPassAreInThatPassesPart) {
    TaskSnapshot beside;
    beside.kind = TaskKind::ffmpeg;
    beside.lane = Device::cpu;
    beside.beside = true;
    beside.metric_keys = {"psnr", "vmaf_yuv_u", "vmaf_yuv_v"};
    beside.gpu_keys = {"vmaf_yuv_u", "vmaf_yuv_v"};
    TaskSnapshot own;
    own.kind = TaskKind::gpu_vmaf;
    own.lane = Device::gpu;
    own.metric_keys = {"vmaf", "vmaf_neg"};
    for (TaskSnapshot* task : {&beside, &own}) {
        task->passes = {task->metric_keys};
        task->state = TaskStatus::running;
        task->current = 300;
        task->total = 1000;
        task->fps = 30.0;
    }
    // U and V, the metric they make with VMAF's Y, are named as VMAF YUV (fold_planes).
    EXPECT_EQ(metric_line({beside, own}, false).parts,
              (std::vector<std::string>{"CPU metrics 1 of 1: PSNR 30.0% (30.0 fps, 0:00:23 remaining)",
                                        "GPU metrics 1–3 of 3: VMAF v0.6.1, VMAF NEG, VMAF YUV (6:1:1) 30.0% (30.0 "
                                        "fps, 0:00:23 remaining)"}));
}

// A YUV metric counts as one: its planes are not named beside it, unless one
// failed while the rest were done.
TEST(RunLine, AYuvMetricsPlanesAreNotNamedBesideIt) {
    TaskSnapshot task;
    task.kind = TaskKind::ffmpeg;
    task.lane = Device::cpu;
    task.metric_keys = {"psnr_yuv", "psnr_yuv_y", "psnr_yuv_u", "psnr_yuv_v", "ssim"};
    task.passes = {task.metric_keys};
    task.state = TaskStatus::running;
    task.current = 300;
    task.total = 1000;
    task.fps = 30.0;
    EXPECT_EQ(metric_line({task}, false).parts,
              (std::vector<std::string>{"CPU metrics 1–2 of 2: PSNR YUV avg. dB (6:1:1), SSIM 30.0% (30.0 fps, "
                                        "0:00:23 remaining)"}));
    task.state = TaskStatus::done;
    task.done_keys = {"psnr_yuv", "psnr_yuv_y", "psnr_yuv_v", "ssim"};
    const MetricLine line = metric_line({task}, false);
    EXPECT_EQ(line.parts, (std::vector<std::string>{"CPU metrics 3 of 3: PSNR U failed"}));
}

// A GPU task waiting for the video's GPU turn names every task of the GPU's queue under way, as several share the
// GPU: the engine's task holds it with its metrics on the CPU (the engine refused), and so does a task the CPU took
// over. A task of the CPU's queue is not named.
TEST(RunLine, AWaitingGpuTaskNamesEveryTaskHoldingTheGpu) {
    TaskSnapshot cpu;
    cpu.kind = TaskKind::ffmpeg;
    cpu.lane = Device::cpu;
    cpu.metric_keys = {"psnr"};
    TaskSnapshot engine;
    engine.kind = TaskKind::ffmpeg;
    engine.lane = Device::cpu;
    engine.gpu_queue = true;
    engine.metric_keys = {"ms_ssim"};
    TaskSnapshot taken_over;
    taken_over.kind = TaskKind::gpu_vmaf;
    taken_over.lane = Device::gpu;
    taken_over.gpu_queue = true;
    taken_over.metric_keys = {"vmaf"};
    taken_over.cpu_keys = {"vmaf"};
    TaskSnapshot waiting;
    waiting.kind = TaskKind::perceptual;
    waiting.lane = Device::gpu;
    waiting.gpu_queue = true;
    waiting.metric_keys = {"butteraugli"};
    waiting.state = TaskStatus::waiting;
    waiting.waiting_for = Device::gpu;
    for (TaskSnapshot* task : {&cpu, &engine, &taken_over, &waiting}) {
        task->passes = {task->metric_keys};
    }
    for (TaskSnapshot* task : {&cpu, &engine, &taken_over}) {
        task->state = TaskStatus::running;
        task->current = 50;
        task->total = 100;
    }
    const auto gpu_part = [](const std::vector<TaskSnapshot>& tasks) {
        for (const std::string& part : metric_line(tasks, false).parts) {
            if (part.starts_with("GPU metrics")) {
                return part;
            }
        }
        return std::string();
    };
    EXPECT_EQ(gpu_part({cpu, engine, waiting}),
              "GPU metrics 1 of 1: Butteraugli queued (waiting for this video's MS-SSIM to finish)");
    EXPECT_EQ(gpu_part({cpu, engine, taken_over, waiting}),
              "GPU metrics 1 of 1: Butteraugli queued (waiting for this video's MS-SSIM, VMAF v0.6.1 to finish)");
}

// A video's GPU tasks run side by side: the line shows them as one part, as
// far as the least done (each task by its own count) and with the time the
// slowest has left, with its speed, once both have one.
TEST(RunLine, GpuTasksRunningSideBySideAreOnePart) {
    TaskSnapshot vmaf;
    vmaf.kind = TaskKind::gpu_vmaf;
    vmaf.metric_keys = {"vmaf", "vmaf_neg"};
    TaskSnapshot vship;
    vship.kind = TaskKind::perceptual;
    vship.metric_keys = {"ssimulacra2", "butteraugli"};
    for (TaskSnapshot* task : {&vmaf, &vship}) {
        task->lane = Device::gpu;
        task->gpu_queue = true;
        task->passes = {task->metric_keys};
        task->state = TaskStatus::running;
        task->total = 242;
    }
    vmaf.current = 158;
    vmaf.fps = 312.97;
    vship.current = 59;
    vship.fps = 118.95;
    EXPECT_EQ(metric_line({vmaf, vship}, false).parts,
              (std::vector<std::string>{"GPU metrics 1–4 of 4: VMAF v0.6.1, VMAF NEG, SSIMULACRA2, Butteraugli 24.3% "
                                        "(119.0 fps, 0:00:01 remaining)"}));
    // One still starting: none done, and no time left to tell yet.
    vship.state = TaskStatus::starting;
    EXPECT_EQ(metric_line({vmaf, vship}, false).parts,
              (std::vector<std::string>{"GPU metrics 1–4 of 4: VMAF v0.6.1, VMAF NEG, SSIMULACRA2, Butteraugli 0.0%"}));
}

// A step that says how far it is (the black bars' detection): its
// percentage and time left in the part, or once, first, where every part
// starts on it (the furthest of them).
TEST(RunLine, AStepsProgressIsShown) {
    TaskSnapshot cpu;
    cpu.kind = TaskKind::ffmpeg;
    cpu.lane = Device::cpu;
    cpu.metric_keys = {"psnr"};
    TaskSnapshot gpu;
    gpu.kind = TaskKind::gpu_vmaf;
    gpu.lane = Device::gpu;
    gpu.metric_keys = {"vmaf"};
    for (TaskSnapshot* task : {&cpu, &gpu}) {
        task->passes = {task->metric_keys};
        task->state = TaskStatus::starting;
        task->step = RunStatus{"Detecting black bars in source and distorted..."};
    }
    cpu.step.progress = StepProgress{4, 20, std::nullopt};
    gpu.step.progress = StepProgress{8, 20, 4.4};
    EXPECT_EQ(metric_line({cpu, gpu}, false).parts,
              (std::vector<std::string>{"Detecting black bars in source and test video 40.0% (0:00:04 remaining)",
                                        "CPU metrics 1 of 1: PSNR", "GPU metrics 1 of 1: VMAF v0.6.1"}));
    EXPECT_EQ(metric_line({gpu}, false).parts,
              (std::vector<std::string>{"GPU metrics 1 of 1: VMAF v0.6.1 (Detecting black bars in source and test "
                                        "video 40.0%, 0:00:04 remaining)"}));
    EXPECT_EQ(metric_line({gpu}, true).parts,
              (std::vector<std::string>{"GPU metrics 1 of 1: VMAF v0.6.1 (Detecting black bars in source and test "
                                        "video 40.0%, paused)"}));
}

// A step's time left goes on at the pace so far; none before the first is
// done.
TEST(RunLine, AStepsTimeLeftGoesOnAtItsPace) {
    EXPECT_FALSE(step_seconds_left(3.0, 0, 20).has_value());
    EXPECT_DOUBLE_EQ(step_seconds_left(3.0, 5, 20).value(), 9.0);
    EXPECT_DOUBLE_EQ(step_seconds_left(3.0, 20, 20).value(), 0.0);
}

// The status a CPU scorer sends as it starts, both ways.
TEST(RunLine, MetricsOnGpuStatusTextGoesBothWays) {
    const std::string text = metrics_on_gpu_text({"psnr", "cambi", "ciede2000"}, {"cambi", "ciede2000"});
    EXPECT_EQ(text, "psnr,cambi,ciede2000;cambi,ciede2000");
    const auto [metrics, on_gpu] = metrics_on_gpu_from(text);
    EXPECT_EQ(metrics, (std::vector<std::string>{"psnr", "cambi", "ciede2000"}));
    EXPECT_EQ(on_gpu, (std::vector<std::string>{"cambi", "ciede2000"}));
    const auto [none_metrics, none_on_gpu] = metrics_on_gpu_from(metrics_on_gpu_text({"cambi"}, {}));
    EXPECT_EQ(none_metrics, std::vector<std::string>{"cambi"});
    EXPECT_TRUE(none_on_gpu.empty());
}

}  // namespace
}  // namespace vml
