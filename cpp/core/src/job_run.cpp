#include "vml/pass_sampling.h"
#include "vml/decode_timing.h"
#include "job_run.h"
#include "vml/job_runner.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <exception>
#include <iterator>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "job_parts.h"
#include "job_result.h"
#include "job_standby.h"
#include "scheduler.h"
#include "task_plan_parts.h"
#include "vml/append.h"
#include "vml/cancel.h"
#include "vml/compared_range.h"
#include "vml/crop_detect.h"
#include "vml/decoding_trust.h"
#include "vml/device.h"
#include "vml/ffmpeg_run.h"
#include "vml/frame_pairing.h"
#include "vml/geometry.h"
#include "vml/gpu_cpu_metrics.h"
#include "vml/hardware_decoding.h"
#include "vml/metric_places.h"
#include "vml/metrics.h"
#include "vml/number_format.h"
#include "vml/options.h"
#include "vml/pass_clock.h"
#include "vml/direct_metrics.h"
#include "vml/platform/paths.h"
#include "vml/python_text.h"
#include "vml/result_json.h"
#include "vml/results.h"
#include "vml/run_checks.h"
#include "vml/run_errors.h"
#include "vml/run_events.h"
#include "vml/run_record.h"
#include "vml/scored_part.h"
#include "vml/task_kinds.h"
#include "vml/task_plan.h"
#include "vml/time_format.h"
#include "vml/video.h"
#include "vml/vmaf_job.h"
#include "vml/vship.h"
#include "vml/vship_run.h"
#include "yuv_scores.h"

namespace vml::job_parts {

namespace {

// Formats a concise video summary for log output (e.g. "3840x2160 23.976 fps vvc yuv420p10le HDR PQ, 1:45:36").
std::string media_text(const VideoInfo& info) {
    const std::string hdr = info.color_transfer == "smpte2084"      ? " HDR PQ"
                            : info.color_transfer == "arib-std-b67" ? " HDR HLG"
                                                                    : "";
    return std::to_string(info.width) + "x" + std::to_string(info.height) + " " + format_fixed(info.fps, 3) + " fps " +
           info.codec_name + " " + info.pix_fmt + hdr + ", " + format_hms(info.duration);
}

// Formats elapsed wall time since `started` as H:MM:SS.
std::string took_since(std::chrono::steady_clock::time_point started) {
    return format_hms(std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
}

// Arranges a job's tasks for scheduling and estimates their GPU memory cost at the planned resolution.
std::vector<MetricTask> arranged_tasks(const VmafJob& job, bool gpu_metrics_together, int gpu_capacity) {
    std::pair<int, int> size{job.source_info.width, job.source_info.height};
    bool share_structural = false;
    try {
        const auto planned = planned_size(job.source_info, job.distorted_info, job.options);
        size = planned ? *planned : analysis_dimensions(job.source_info, job.distorted_info, job.options);
        share_structural = job.share_decode && structural_can_share(job.metric_keys, job.source_info,
                                                                    job.distorted_info, job.options);
    } catch (const std::exception&) {
        // Resolution not yet known; fall back to source dimensions.
    }
    const auto [width, height] = size;
    const int depth = bit_depth(analysis_pix_fmt({job.source_info.pix_fmt, job.distorted_info.pix_fmt}));
    const bool deep = depth > 8;
    const bool cvvdp_joins = contains(job.metric_keys, "cvvdp") &&
                             vmafs_pass_has_cvvdps_frames(job.options, job.source_info, job.distorted_info);
    // One decoder feeding two libraries is still one task. The Vulkan engine lane and structural
    // metrics share decoded frames on integrated GPUs too.
    const bool parallel = gpu_capacity != gpu_pass_alone;
    const bool can_share_vship =
        job.gpu_answers.vship_beside && (parallel || job.gpu_answers.shares_when_serial);
    // With frames skipped, XPSNR and the lane's other metrics with it score more frames than VMAF's pass does.
    const bool share_engine =
        job.share_decode && !PassSampling(job.metric_keys, job.options.n_subsample).changes_lane_step();
    std::vector<MetricTask> tasks =
        merge_shared_passes(arrange_gpu_tasks(job.tasks, gpu_metrics_together, width, height, job.source_info.fps, deep),
                         can_share_vship, cvvdp_joins, width, height, deep, share_engine, depth, share_structural);
    if (job.options.gpu_decode) {  // Add extra VRAM for 4:2:2 / 4:4:4 GPU decode buffers on each GPU task.
        // Conservative estimate without probing whether this GPU supports the chroma format.
        int more = 0;
        for (const VideoInfo* video : {&job.source_info, &job.distorted_info}) {
            more += other_chroma_memory_mb(video->pix_fmt, video->width, video->height);
        }
        for (MetricTask& task : tasks) {
            task.gpu_cost.memory_mb += task.gpu_cost.memory_mb > 0 ? more : 0;
        }
    }
    return tasks;
}

long long pixels_of(const VideoInfo& video) { return static_cast<long long>(video.width) * video.height; }

// Planned execution device (CPU or GPU) for `key` within `task`.
Device planned_place(const MetricTask& task, const std::string& key, const DeviceChoices& devices) {
    // A pass takes Vship metrics along only to score them on the GPU, whatever else it scores.
    if (contains(task.gpu_planned, key) || contains(task.vship_beside, key) ||
        (key == "vmaf_hdr" && task.reserve_hdr)) {
        return Device::gpu;
    }
    if (!task.on_gpu() || (task.is_direct() && task.heavy_cpu && is_vship_or_cpu(key))) {
        return Device::cpu;  // Runs in GPU lane but executes on CPU (e.g. Vship found no GPU).
    }
    if (contains(task.structural_beside, key)) {
        return Device::cpu;  // GPU-planned structural keys returned Device::gpu above.
    }
    const bool beside = contains(task.beside_vmaf, key) && !(key == "vmaf_hdr" && devices.on_gpu(key));
    return beside ? Device::cpu : Device::gpu;
}

// Builds the initial PlannedPass list per task for video progress state tracking.
std::vector<std::vector<PlannedPass>> passes_of(const std::vector<MetricTask>& plan, const VmafJob& job,
                                                bool gpu_metrics_together) {
    std::vector<std::vector<PlannedPass>> tasks;
    for (const MetricTask& task : plan) {
        std::vector<std::vector<std::string>> passes{task.metric_keys};
        if (task.is_direct() && task.on_gpu()) {
            passes = vship_passes(task.metric_keys, job.options.n_subsample, gpu_metrics_together);
        }
        tasks.emplace_back();
        if (task.stands_by()) {
            continue;
        }
        for (const std::vector<std::string>& keys : passes) {
            PlannedPass pass{task.reserves_gpu() ? Device::gpu : Device::cpu, {}};
            for (const std::string& key : keys) {
                pass.metrics.emplace_back(key, planned_place(task, key, job.options.devices));
            }
            tasks.back().push_back(std::move(pass));
        }
    }
    return tasks;
}

}  // namespace

JobRun::JobRun(Scheduler& scheduler, std::size_t index, const VmafJob& job)
    : scheduler_(scheduler),
      index_(index),
      job_(job),
      plan_(arranged_tasks(job, scheduler.gpu_metrics_together, scheduler.gpu_capacity)),
      cancel_(scheduler.job_cancels.at(index)),
      tasks_(plan_.size()),
      video_(passes_of(plan_, job, scheduler.gpu_metrics_together)),
      progress_(scheduler.events.recorded_speed, pixels_of(job.source_info),
                estimate_total_frames(job.source_info, job.options,
                                      job.options.resample_test ? nullptr : &job.distorted_info)) {
    finished_tasks_ = static_cast<std::size_t>(std::ranges::count_if(
        plan_, [](const MetricTask& task) { return task.stands_by(); }));  // Count standby tasks as finished until queued.
}

std::pair<std::vector<std::string>, std::vector<std::string>> JobRun::shown_keys(std::size_t task) const {
    const MetricTask& planned = plan_[task];
    const std::vector<std::string> keys = as_asked(planned.metric_keys, job_.metric_keys);
    if (pool_of(task) == Device::cpu) {
        return {keys, {}};
    }
    std::vector<std::string> on_gpu;
    std::vector<std::string> on_cpu;
    for (const std::string& key : keys) {
        if (planned_place(planned, key, job_.options.devices) == Device::gpu) {
            on_gpu.push_back(key);
        } else {
            on_cpu.push_back(key);
        }
    }
    return {std::move(on_gpu), std::move(on_cpu)};
}

std::string JobRun::task_name(std::size_t task) const {
    const auto [own, beside] = shown_keys(task);
    const DeviceChoices devices = devices_in(plan_[task], job_.options.devices);
    if (pool_of(task) == Device::cpu) {
        return "CPU metrics (" + cpu_metrics_text(own, devices) + ")";
    }
    if (own.empty()) {
        return "CPU metrics (" + cpu_metrics_text(beside, devices) + ")";
    }
    std::string name = "GPU metrics (" + metric_labels(own) + ")";
    if (!beside.empty()) {
        name += " with CPU metrics (" + cpu_metrics_text(beside, devices) + ") beside them";
    }
    return name;
}

std::string JobRun::describe() const {
    std::string calculating;
    for (std::size_t task = 0; task < tasks_.size(); ++task) {
        if (!plan_[task].stands_by()) {
            calculating += (calculating.empty() ? "" : "; ") + task_name(task);
        }
    }
    if (calculating.empty()) {
        calculating = "nothing (all saved)";
    }
    std::string kept;
    if (job_.cached_result) {  // Only report cached metrics that will actually be kept by merged().
        // Exclude cached metrics that this run recalculates anyway.
        std::vector<std::string> keys = job_.cached_metrics.keys();
        std::erase_if(keys, [this](const std::string& key) { return task_calculates(key); });
        kept = metric_labels(keys);
    }
    const VmafOptions& options = job_.options;
    // Format frame range inclusively ("first-last"), matching the GUI.
    const std::string range =
        options.range_unit == RangeUnit::frames
            ? (options.range_end > 0
                   ? "frames " + std::to_string(options.range_start) + "-" + std::to_string(options.range_end - 1)
               : options.range_start > 0 ? "from frame " + std::to_string(options.range_start)
                                         : "whole videos")
        : options.range_unit == RangeUnit::milliseconds
            ? (options.range_end > 0 ? range_time_text(options.range_start) + "-" + range_time_text(options.range_end)
               : options.range_start > 0 ? "from " + range_time_text(options.range_start)
                                         : "whole videos")
        : options.range_end > 0   ? std::to_string(options.range_start) + "-" + std::to_string(options.range_end) + " s"
        : options.range_start > 0 ? "from " + std::to_string(options.range_start) + " s"
                                  : "whole videos";
    const std::string black_bars = options.crop_mode == CropMode::manual
                                       ? "manual (source " + crop_edges_text(options.manual_source_crop) + ", test " +
                                             crop_edges_text(options.manual_test_crop) + ")"
                                       : crop_mode_text(options.crop_mode);
    const std::string leads = options.pair_leads().any()
                                  ? ", lead reference " + std::to_string(options.leads.source) + " frames, test " +
                                        std::to_string(options.leads.test) + " frames"
                                  : std::string();
    std::string settings =
        "black bars " + black_bars + ", range " + range + leads + ", resolution mismatch " +
        scale_direction_value(options.scale_direction) + " (" + options.scale_algorithm + "), VMAF v0.6.1 model " +
        options.model_choice + ", VMAF v1 model " + options.model_choice_v1 +
        (options.switches.on("vmaf_hdr") ? ", HDR VMAF model " + options.model_choice_hdr : "") + ", frame subsample " +
        std::to_string(options.n_subsample) + ", GPU decode " + (options.gpu_decode ? "on" : "off");
#ifndef __APPLE__
    // macOS always uses Apple's VideoToolbox media engine regardless of vendor setting.
    if (options.gpu_decode && !vendor_label(options.gpu_vendor).empty()) {
        settings += " (" + std::string(vendor_label(options.gpu_vendor)) + ")";
    }
#endif
    for (const auto& [key, backend] : job_.metric_backends) {
        settings += ", " + std::string(metric_definition(key).label) + " on " + ascii_upper(device_text(backend));
    }
    for (const std::string& key : job_.metric_keys) {
        if (!is_vship_metric(key) || !options.devices.on_gpu(key)) {
            continue;
        }
        const VshipBuild build = options.devices.vship_build(key);
        settings += ", " + std::string(metric_definition(key).label) + " by " + std::string(vship_build_label(build));
        if (const VshipBuild in_use = vship_build_in_use(build); in_use != build) {
            settings += " (" + std::string(vship_build_label(in_use)) + " in use)";
        }
    }
    settings += ", CVVDP display " + job_.cvvdp.display.describe() +
                (job_.cvvdp.resize_to_display ? ", the frames filling it" : "");
    std::string text = name() + ":\n  test   " + platform::path_text(job_.distorted_info.path) + " (" +
                       media_text(job_.distorted_info) + ")\n  source " + platform::path_text(job_.source_info.path) +
                       " (" + media_text(job_.source_info) + ")\n  calculating " + calculating +
                       (kept.empty() ? "" : "; saved scores kept: " + kept) + "\n  " + settings;
    if (options.resample_test) {
        text += "\n  resolution test: " + options.resample_test->label + " (" + options.resample_test->scaler + ")";
    }
    return text;
}

bool JobRun::begin() {
    const std::lock_guard lock(mutex_);
    if (begun_) {
        return claimed_;
    }
    begun_ = true;
    claimed_ = !scheduler_.cancel.cancelled();
    if (!claimed_) {
        return false;
    }
    began_ = scheduler_.cancel.now();
    paused_before_ = scheduler_.cancel.paused_seconds();
    started_utc_ = utc_text(std::chrono::system_clock::now());
    logger.info(name() + ": started");
    if (scheduler_.events.job_started) {
        scheduler_.events.job_started(index_);
    }
    send_state();
    return true;
}

void JobRun::take_waits(const TaskWaits& waits) {
    const std::lock_guard lock(mutex_);
    if (waits.number <= waits_number_) {
        return;  // Drop stale wait snapshot overtaken by a newer one.
    }
    waits_number_ = waits.number;
    bool others = false;
    emit_state([&](StateWriter& video) { others = video.waits(waits.tasks); });
    if (others && claimed_ && !finalized_) {
        send_state();
    }
}

bool JobRun::finalized() const {
    const std::lock_guard lock(mutex_);
    return finalized_;
}

bool JobRun::has_results() const {
    const std::lock_guard lock(mutex_);
    return has_task_result();
}

bool JobRun::has_task_result() const {
    return std::any_of(tasks_.begin(), tasks_.end(), [](const TaskState& state) { return state.result.has_value(); });
}

ComparisonResult JobRun::execute_task(std::size_t task) {
    const MetricTask& planned = plan_[task];
    const bool is_direct = planned.is_direct();
    VmafOptions options = is_direct ? job_.options : job_.options.with_only([&planned](const std::string& key) {
        return contains(planned.metric_keys, key);
    });
    if (!is_direct) {
        for (const std::string& key : planned.metric_keys) {
            if (metric_definition(key).is_plane()) {
                options.set_metric_enabled(key, true);  // Enable implicitly planned plane metrics.
            }
        }
        const PassSampling sampling(planned.metric_keys, options.n_subsample);
        options.n_subsample = sampling.lane_step(planned.on_gpu());
        // Scorers sample relative to the first decoded pair. Rounding a lead up to the next
        // sample would discard motion history and the first XPSNR pairs. In this case feed
        // the pass at full rate and let conform() select the absolute reference indices.
        const auto lead = options.pair_leads().source;
        if (options.n_subsample > 1 && lead % options.n_subsample != 0 &&
            std::ranges::any_of(planned.metric_keys, [](const auto& key) { return metric_definition(key).looks_around; })) {
            const auto history = frame_range(options.compared_range(), job_.source_info.fps, 1, true);
            const auto aligned = with_leads(FrameRange{}, options.pair_leads(), options.n_subsample);
            if (history.decode_start < aligned.decode_start) options.n_subsample = 1;
        }
        if (sampling.xpsnr && sampling.requested > 1 &&
            run_range(options, job_.source_info).decode_start % sampling.requested == 0) {
            options.ssim_step = sampling.output_step("ssim");
        }
        options.vship_beside = planned.vship_beside;
        options.cvvdp_beside = job_.cvvdp;
        options.structural_beside = planned.structural_beside;
    }
    // The plan leaves metrics to the CPU where the GPU was chosen but found missing.
    options.devices = devices_in(planned, options.devices);
    TaskHooks hooks;
    hooks.on_progress = [this, task](long long current, long long total) { report_progress(task, current, total); };
    hooks.on_status = [this, task](const RunStatus& status) { report_status(task, status); };
    if (is_direct) {
        hooks.on_pass_done = [this, task](const ComparisonResult& output) { report_pass(task, output); };
        hooks.on_scores_dropped = [this, task] {
            const std::lock_guard lock(mutex_);
            reset_attempt(task, Restart::none);
        };
        hooks.on_pass = [this, task](int number, int count, const std::vector<std::string>& keys) {
            report_pass_start(task, number, count, keys);
        };
        hooks.on_cpu = [this, task](const std::vector<std::string>& keys) { report_cpu(task, keys); };
    }
    ComparisonResult result = scheduler_.scoring_runner(job_, planned, options, scheduler_.gpu_metrics_together,
                                                        hooks, cancel_);
    if (!is_direct) {
        conform(result, job_);
    }
    return result;
}

std::exception_ptr JobRun::cut_short_before(std::size_t task) const {
    if (plan_[task].kind != TaskKind::vship_gpu) {
        return nullptr;
    }
    const std::lock_guard lock(mutex_);
    for (const std::size_t other : failed_) {
        if (plan_[other].kind == TaskKind::vship_gpu &&
            failure_cause(tasks_[other].error) == FailureCause::cut_short) {
            return tasks_[other].error;
        }
    }
    return nullptr;
}

void JobRun::report_pass(std::size_t task, const ComparisonResult& output) {
    const std::lock_guard lock(mutex_);
    TaskState& state = tasks_[task];
    if (!state.result) {
        state.result = output;
    } else {
        state.result->metric_results.add_all(output.metric_results);
        for (const auto& [key, reason] : output.metric_failures) {
            state.result->metric_failures[key] = reason;
        }
        state.result->compared_frame_count =
            std::max(state.result->compared_frame_count, output.compared_frame_count);
    }
    state.pass_gave_scores = true;
    // The frames counted, not output.compared_frame_count, which leaves out those scored around a part of the video.
    const double fps =
        state.pass_clock.fps_so_far(scheduler_.cancel.now(), scheduler_.cancel.paused_seconds(), state.counted);
    emit_state([&](StateWriter& video) {
        video.timed(task, fps);  // First: a pass with all its scores ends in made(), before close_pass().
        video.made(task, output.metric_results.keys());
    });
    send_state();
    if (job_.metric_keys.size() > 1) {  // Single-metric jobs emit their final result immediately.
        send_result_so_far();
    }
}

void JobRun::leave_to_vships_passes(std::size_t task, ComparisonResult* output, const std::string& why,
                                    Restart restart) {
    for (std::size_t own = 0; own < plan_.size(); ++own) {
        if (plan_[own].engine_lane) {
            continue;  // The side scorer handles Vulkan failures and CPU retries itself.
        }
        std::vector<std::string> left;
        std::string reason = why;
        for (const std::string& key : plan_[own].stands_by_for) {
            if (output != nullptr && output->has_metric(key)) {
                continue;
            }
            if (output != nullptr) {
                if (auto failure = output->metric_failures.extract(key)) {
                    reason = std::move(failure.mapped());
                }
            }
            if (contains(plan_[task].vship_beside, key) || contains(plan_[task].structural_beside, key)) {
                left.push_back(key);
            }
        }
        if (!left.empty()) {
            leave_to(task, own, left, reason, restart);
        }
    }
}

void JobRun::leave_what_does_not_fit(std::size_t task, int room_mb) {
    while (const std::optional<std::size_t> drop = next_standby_to_drop(plan_, task, room_mb)) {
        leave_to(task, *drop, plan_[*drop].stands_by_for,
                 "the GPU has too little free memory for all in one", Restart::none);
    }
}

void JobRun::leave_to(std::size_t task, std::size_t own, const std::vector<std::string>& keys, const std::string& why,
                      Restart restart) {
    transfer_keys_to_standby(plan_, task, own, keys);
    tasks_[task].pass_clock.rename(plan_[task].metric_keys);
    emit_state([&](StateWriter& video) { video.leaves_to(task, own, keys, restart); });
    logger.info(name() + ": " + metric_labels(keys, " and ") + " gets a pass of its own, after VMAF's: " +
                std::string(without_full_stop(why)));
}

void JobRun::queue_again(std::size_t task) {
    again_.push_back(task);
    --finished_tasks_;
}

void JobRun::queue_vships_passes() {
    for (const std::size_t task : promote_ready_standby(plan_)) {
        queue_again(task);
    }
}

std::vector<std::size_t> JobRun::take_again() {
    const std::lock_guard lock(mutex_);
    return std::exchange(again_, {});
}

void JobRun::report_pass_start(std::size_t task, int number, int count, const std::vector<std::string>& keys) {
    const std::lock_guard lock(mutex_);
    name_pass(task, keys, number == 1);  // Reset count on pass 1 (e.g. stock Vship fallback after Vship-fast).
    emit_state([&](StateWriter& video) { video.begins_pass(task, keys, count - number + 1, number == 1); });
    tasks_[task].named = true;
    send_state();
}

void JobRun::report_cpu(std::size_t task, const std::vector<std::string>& keys) {
    const std::lock_guard lock(mutex_);
    name_pass(task, keys, true);  // Open CPU pass before marking task as on_cpu.
    tasks_[task].on_cpu = true;
    tasks_[task].named = false;
    emit_state([&](StateWriter& video) { video.goes_on_on_cpu(task, keys); });
    send_state();
}

// Scorers throttle progress updates to a few per second, so forward every report.
void JobRun::report_progress(std::size_t task, long long current, long long total) {
    const std::lock_guard lock(mutex_);
    TaskState& state = tasks_[task];
    if (!std::exchange(state.counts, true)) {
        // FFmpeg-filter routes never emit metrics_on_gpu; mark any unplaced GPU-planned metrics as CPU.
        std::vector<std::string> unplaced;
        std::copy_if(plan_[task].gpu_planned.begin(), plan_[task].gpu_planned.end(), std::back_inserter(unplaced),
                     [&state](const std::string& key) { return !state.placement.contains(key); });
        emit_state([&](StateWriter& video) { video.places(task, unplaced, {}); });
    }
    bool fell = false;
    emit_state([&](StateWriter& video) { fell = video.counts(task, {current, total}); });
    if (fell) {
        logger.warning(name() + ": " + task_name(task) + " count from " + std::to_string(current) + " again after " +
                       std::to_string(state.counted) + ", and no status said why");
    }
    state.counted = current;
    state.pass_clock.report(scheduler_.cancel.now(), scheduler_.cancel.paused_seconds(), current);
    send_state();
}

void JobRun::report_status(std::size_t task, const RunStatus& status) {
    if (status.kind == StatusKind::decoding_why) {
        const std::lock_guard lock(mutex_);
        tasks_[task].plan_why = status.decoding_why;  // Saved for results JSON; already logged by the run.
        return;
    }
    if (status.kind == StatusKind::ffmpeg_gpu_decoding) {
        if (status.decoding && status.decoding->uses_gpu()) {
            const std::lock_guard lock(mutex_);
            tasks_[task].ffmpeg_gpu_decoding = true;
        }
        return;
    }
    if (status.kind == StatusKind::metrics_on_gpu) {
        // Update which metrics of this task actually run on GPU (overwriting prior placement on CPU fallback).
        const auto [metrics, on_gpu] = metrics_on_gpu_from(status.text);
        const std::lock_guard lock(mutex_);
        for (const auto& key : metrics) {
            tasks_[task].placement[key] = contains(on_gpu, key) ? Device::gpu : Device::cpu;
        }
        emit_state([&](StateWriter& video) { video.places(task, metrics, on_gpu); });
        send_state();
        return;
    }
    if (status.kind == StatusKind::part_counts) {
        const std::lock_guard lock(mutex_);
        const TaskCount counted{status.progress->done, status.progress->total};
        bool of_a_pass = false;
        emit_state([&](StateWriter& video) { of_a_pass = video.counts_part(task, status.counting, counted); });
        if (of_a_pass) {
            send_state();
        }
        return;
    }
    if (status.kind == StatusKind::app_decoding_refused) {
        // Handled by take_child_status(); status.text carries internal paths rather than a user message.
        logger.info(name() + ": its packets repeat timestamps: its later passes are decoded through FFmpeg");
        return;
    }
    if (!status.progress) {
        logger.info(name() + ": " + status.text);  // Skip logging frequent per-tick progress updates.
    }
    if (status.kind == StatusKind::vvdec_used || status.kind == StatusKind::vvdec_off) {
        // A failed open can disable future attempts while the other input is already running on VVdeC Vulkan.
        return;
    }
    if (status.kind == StatusKind::gpu_decoder_failed || status.kind == StatusKind::vvdec_feed_opened ||
        status.kind == StatusKind::vulkan_prores_off) {
        const std::lock_guard lock(mutex_);
        TaskState& state = tasks_[task];
        if (status.kind == StatusKind::vvdec_feed_opened && status.decoding) {
            // Feed workers open independently. Preserve the other side, including a prior successful open.
            if (!state.decode) state.decode.emplace();
            if (status.decoding->source) state.decode->source = status.decoding->source;
            if (status.decoding->distorted) state.decode->distorted = status.decoding->distorted;
        }
        emit_state([&](StateWriter& video) { video.decodes(task, shown_decoding(state)); });
        send_state();
        return;
    }
    const std::lock_guard lock(mutex_);
    TaskState& state = tasks_[task];
    if (status.kind == StatusKind::gpu_vmaf_failed) {
        leave_to_vships_passes(task, nullptr, status.text, Restart::error);  // Keep Vship metrics on GPU in their own pass.
    }
    // Perceptual tasks report their CPU fallback through report_cpu().
    if (status.kind == StatusKind::gpu_retry_alone ||
        (!plan_[task].is_direct() && status.restart == Restart::gpu_error && !status.to_cpu.empty())) {
        begin_anew(task);
    }
    emit_state([&](StateWriter& video) { video.says(task, status); });
    for (const auto& key : status.to_cpu) {
        state.placement[key] = Device::cpu;
    }
    if (status.decoding) {
        state.decode = status.decoding;
        emit_state([&](StateWriter& video) { video.decodes(task, shown_decoding(state)); });
    }
    if (status.kind == StatusKind::gpu_decoding_off) {
        state.right_pictures = true;
    }
    // CPU libvmaf-fast or FFmpeg libvmaf now owns this task.
    state.on_cpu = state.on_cpu || status.kind == StatusKind::gpu_vmaf_failed;
    send_state();
}

void JobRun::name_pass(std::size_t task, const std::vector<std::string>& keys, bool counts_anew) {
    TaskState& state = tasks_[task];
    if (!state.named && state.pass_clock.awaits_first_report()) {
        state.pass_clock.rename(keys);  // Attribute startup time since task start to this first named pass.
        return;
    }
    close_pass(task, "failed");
    state.counted = counts_anew ? 0 : state.counted;
    open_pass(task, keys);
}

bool JobRun::run_task(std::size_t task, std::optional<int> gpu_room_mb) {
    {
        const std::lock_guard lock(mutex_);
        if (gpu_room_mb) {
            leave_what_does_not_fit(task, *gpu_room_mb);
        }
        open_pass(task, plan_[task].metric_keys);
        emit_state([&](StateWriter& video) { video.takes(task); });
        send_state();
    }
    const std::string half = task_name(task);
    logger.info(name() + ": " + half + " started");
    for (const FallbackNote& note : plan_[task].fallbacks) {
        report_status(task, {.text = note.text + "\xE2\x80\xA6",
                             .kind = StatusKind::gpu_vmaf_failed,
                             .restart = Restart::no_gpu,
                             .restarting = note.backup.metrics,
                             .to_cpu = note.backup.metrics,
                             .backup = note.backup});
    }
    const auto began = std::chrono::steady_clock::now();
    std::optional<ComparisonResult> output;
    std::exception_ptr error;
    const bool is_direct = plan_[task].is_direct();
    try {
        if (const std::exception_ptr cut_short = cut_short_before(task)) {
            std::rethrow_exception(cut_short);
        }
        if (decode_timing::enabled) decode_timing::task = {};
        output = execute_task(task);
    } catch (...) {
        // Let sibling tasks finish so one task's failure does not discard the video's other metrics.
        error = std::current_exception();
    }
    if (error && holds<Cancelled>(error)) {
        logger.info(name() + ": " + half + " canceled after " + took_since(began));
    } else if (error) {
        const auto [why, tail] = failure_of(error);
        logger.error(name() + ": " + half + " failed after " + took_since(began) + ": " + why + stderr_note(tail));
    } else {
        logger.info(name() + ": " + half + " done in " + took_since(began));
        if (is_direct && output) {
            for (const auto& [key, why] : output->metric_failures) {
                logger.error(name() + ": " + std::string(metric_definition(key).label) + " failed: " + why);
            }
        }
    }
    const std::lock_guard lock(mutex_);
    TaskState& state = tasks_[task];
    if (!is_direct && (!error || (!holds<Cancelled>(error) && failure_cause(error) == FailureCause::other))) {
        leave_to_vships_passes(task, output ? &*output : nullptr,
                               error ? "VMAF failed: " + failure_of(error).first : std::string(), Restart::error);
    }
    if (plan_[task].hosts_others()) {
        queue_vships_passes();
    }
    // Use exact compared_frame_count for non-direct results (last progress tick may lag final frame).
    const bool non_direct_ok = !is_direct && output.has_value();
    close_pass(task,
               non_direct_ok                  ? "done"
               : error && holds<Cancelled>(error) ? "cancelled"
                                                  : "failed",
               non_direct_ok ? std::optional(output->compared_frame_count) : std::nullopt,
               output ? &*output : nullptr);
    if (error) {
        state.error = error;
        failed_.push_back(task);
    } else {
        state.result = std::move(*output);
        state.complete = true;
    }
    emit_state([&](StateWriter& video) {
        video.ends(task, [this, task](const std::string& key) { return metric_end(task, key); });
    });
    send_state();
    ++finished_tasks_;
    const bool some_again = !cancel_.cancelled() && retire_suspect_results(task);
    const bool last = finished_tasks_ == tasks_.size();
    if ((state.complete || some_again) && !last) {
        // Emit partial results immediately while remaining tasks are still running.
        send_result_so_far();
    }
    return last;
}

std::pair<std::string, std::string> JobRun::why_failed(std::size_t task) const {
    const std::exception_ptr& error = tasks_[task].error;
    if (holds<Cancelled>(error) && cancel_.cancelled_itself()) {
        return {stopped_at_the_time_limit, ""};  // Single-job cancel; run-wide cancel is reported as Cancelled.
    }
    return failure_of(error);
}

bool JobRun::scored(std::size_t task, const std::string& key) const {
    const TaskState& state = tasks_[task];
    return state.result && state.result->has_metric(key);
}

MetricEnd JobRun::metric_end(std::size_t task, const std::string& key) const {
    const TaskState& state = tasks_[task];
    if (scored(task, key)) {
        return {};
    }
    if (state.error) {
        if (scheduler_.cancel.cancelled() && holds<Cancelled>(state.error)) {
            return {MetricPhase::canceled, {}};
        }
        return {MetricPhase::failed, why_failed(task).first};
    }
    std::string why;
    if (state.result) {
        if (const auto found = state.result->metric_failures.find(key);
            found != state.result->metric_failures.end()) {
            why = found->second;
        }
    }
    return {MetricPhase::failed, why.empty() ? "its scorer gave no score of it" : why};
}

}  // namespace vml::job_parts

namespace vml {

std::vector<PassPlacement> preview_passes(const VmafJob& job, bool together, int capacity) {
    const bool combine = together && capacity != gpu_pass_alone;
    const auto tasks = job_parts::arranged_tasks(job, combine, capacity);
    std::vector<PassPlacement> result;
    for (auto& task : job_parts::passes_of(tasks, job, combine)) {
        for (auto& pass : task) result.push_back(std::move(pass.metrics));
    }
    return result;
}

}  // namespace vml
