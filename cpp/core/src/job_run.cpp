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
#include "vml/gpu_decoders.h"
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

// Extracts the error message and optional tool stderr tail from a task exception.
std::pair<std::string, std::string> failure_of(const std::exception_ptr& error) {
    try {
        std::rethrow_exception(error);
    } catch (const VmafRunError& failure) {
        return {failure.what(), failure.stderr_tail()};
    } catch (const DirectRunError& failure) {
        return {failure.what(), failure.stderr_tail()};
    } catch (const std::exception& failure) {
        return {failure.what(), ""};
    } catch (...) {
        return {"an unknown error", ""};
    }
}

bool has_failure(const MetricFailures& failures, const std::string& key) {
    return vml::failure_of(failures, key) != nullptr;  // Qualify to avoid shadowing by local failure_of().
}

// Formats a concise video summary for log output (e.g. "3840x2160 23.976 fps vvc yuv420p10le HDR PQ, 1:45:36").
std::string media_text(const VideoInfo& info) {
    const std::string hdr = info.color_transfer == "smpte2084"      ? " HDR PQ"
                            : info.color_transfer == "arib-std-b67" ? " HDR HLG"
                                                                    : "";
    return std::to_string(info.width) + "x" + std::to_string(info.height) + " " + format_fixed(info.fps, 3) + " fps " +
           info.codec_name + " " + info.pix_fmt + hdr + ", " + format_hms(info.duration);
}

// Failure message when a single job is stopped at its time limit (JobScheduler::cancel_job).
constexpr const char* stopped_at_the_time_limit = "Stopped at the time limit";

// Formats a tool's trailing stderr lines for log output.
std::string stderr_note(const std::string& tail) { return tail.empty() ? "" : "\nLast output:\n" + tail; }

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

// Returns a task's primary metric keys, excluding those co-scheduled in `beside_vmaf`.
std::vector<std::string> own_keys(const MetricTask& task) {
    std::vector<std::string> keys;
    for (const std::string& key : task.metric_keys) {
        if (!contains(task.beside_vmaf, key)) {
            keys.push_back(key);
        }
    }
    return keys;
}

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
    std::vector<std::string> own = as_asked(own_keys(planned), job_.metric_keys);
    std::vector<std::string> beside = as_asked(planned.beside_vmaf, job_.metric_keys);
    // HDR VMAF alongside GPU VMAF scores its features on GPU, so list it under GPU metrics.
    if (pool_of(task) == Device::gpu && job_.options.devices.on_gpu("vmaf_hdr")) {
        if (const auto hdr = std::find(beside.begin(), beside.end(), "vmaf_hdr"); hdr != beside.end()) {
            own.push_back(*hdr);
            beside.erase(hdr);
        }
    }
    return {std::move(own), std::move(beside)};
}

std::string JobRun::task_name(std::size_t task) const {
    const auto [own, beside] = shown_keys(task);
    const bool on_cpu = pool_of(task) == Device::cpu;
    std::string name;
    if (!on_cpu) {
        name = "GPU metrics (" + metric_labels(own) + ")";
        if (beside.empty()) return name;
    }
    const DeviceChoices devices = devices_in(plan_[task], job_.options.devices);
    if (on_cpu) name = "CPU metrics (" + cpu_metrics_text(own, devices) + ")";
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
    tell_state([&](StateWriter& video) { others = video.waits(waits.tasks); });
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
    tell_state([&](StateWriter& video) {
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
    tell_state([&](StateWriter& video) { video.leaves_to(task, own, keys, restart); });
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
    tell_state([&](StateWriter& video) { video.begins_pass(task, keys, count - number + 1, number == 1); });
    tasks_[task].named = true;
    send_state();
}

void JobRun::report_cpu(std::size_t task, const std::vector<std::string>& keys) {
    const std::lock_guard lock(mutex_);
    name_pass(task, keys, true);  // Open CPU pass before marking task as on_cpu.
    tasks_[task].on_cpu = true;
    tasks_[task].named = false;
    tell_state([&](StateWriter& video) { video.goes_on_on_cpu(task, keys); });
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
        tell_state([&](StateWriter& video) { video.places(task, unplaced, {}); });
    }
    bool fell = false;
    tell_state([&](StateWriter& video) { fell = video.counts(task, {current, total}); });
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
        tell_state([&](StateWriter& video) { video.places(task, metrics, on_gpu); });
        send_state();
        return;
    }
    if (status.kind == StatusKind::part_counts) {
        const std::lock_guard lock(mutex_);
        const TaskCount counted{status.progress->done, status.progress->total};
        bool of_a_pass = false;
        tell_state([&](StateWriter& video) { of_a_pass = video.counts_part(task, status.counting, counted); });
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
    if (status.kind == StatusKind::gpu_decoder_failed || status.kind == StatusKind::vvdec_used ||
        status.kind == StatusKind::vvdec_off || status.kind == StatusKind::vulkan_prores_off) {
        // Internal decoder state change (already logged above); update shown decoding without altering step text.
        const std::lock_guard lock(mutex_);
        if (status.kind != StatusKind::vulkan_prores_off) {
            tasks_[task].on_vvdec_vulkan = status.kind == StatusKind::vvdec_used;
        }
        tell_state([&](StateWriter& video) { video.decodes(task, shown_decoding(tasks_[task])); });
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
    tell_state([&](StateWriter& video) { video.says(task, status); });
    for (const auto& key : status.to_cpu) {
        state.placement[key] = Device::cpu;
    }
    if (status.decoding) {
        state.decode = status.decoding;
        tell_state([&](StateWriter& video) { video.decodes(task, shown_decoding(state)); });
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
        tell_state([&](StateWriter& video) { video.takes(task); });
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
    tell_state([&](StateWriter& video) {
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

std::optional<FramesShort> JobRun::check_frame_pairing(const std::optional<ComparisonResult>& result) {
    if (scheduler_.cancel.cancelled()) {
        return job_.cached_result ? job_.cached_result->frames_short : std::nullopt;
    }
    if (!result) return std::nullopt;
    const auto seen = frames_short_of_lengths(
        *result, compares_to_the_end(job_.options, job_.source_info, job_.distorted_info), job_.options.n_subsample);
    if (!seen) return std::nullopt;
    FramesShort short_of = *seen;
    // Reuse cached counts for the same pair count, keeping newly computed length fields.
    if (job_.cached_result) {
        const auto& saved = job_.cached_result->frames_short;
        if (saved && !saved->to_count() && saved->scored_pairs == short_of.scored_pairs) {
            short_of.source_frames = saved->source_frames;
            short_of.test_frames = saved->test_frames;
            short_of.counts_refused = saved->counts_refused;
            return short_of;
        }
    }
    if (!scheduler_.events.count_frames) {
        return short_of;
    }
    does(VideoStep::counting_frames);
    if (scheduler_.cancel.cancelled()) return short_of;
    logger.info(name() + ": " + std::to_string(short_of.scored_pairs) + " frame pairs scored where the videos' " +
                "lengths hold " + std::to_string(short_of.length_frames) + "; counting each video's frames");
    try {
        return count_frames_short(short_of, job_.source_info, job_.distorted_info, scheduler_.events.count_frames,
                                  job_.options.leads);
    } catch (const Cancelled&) {
        return short_of;
    }
}

// Returns the bitrate of the scored sub-range (from cache if matching, otherwise read from packets).
std::optional<long long> JobRun::rate_of_the_part(const std::optional<ComparisonResult>& result) {
    if (scheduler_.cancel.cancelled()) {
        return job_.cached_result ? job_.cached_result->scored_bit_rate : std::nullopt;
    }
    if (!result) return std::nullopt;
    const std::optional<std::pair<long long, long long>> part = scored_test_frames(*result);
    if (!part) {
        return std::nullopt;
    }
    if (job_.cached_result && job_.cached_result->scored_bit_rate && scored_test_frames(*job_.cached_result) == part) {
        return job_.cached_result->scored_bit_rate;
    }
    if (!scheduler_.events.part_bit_rate) {
        return std::nullopt;
    }
    does(VideoStep::reading_bitrate);
    if (scheduler_.cancel.cancelled()) return std::nullopt;
    try {
        const std::optional<long long> rate =
            scheduler_.events.part_bit_rate(job_.distorted_info, part->first, part->second, scheduler_.cancel);
        if (rate) {
            logger.info(name() + ": the test video's frames " + std::to_string(part->first) + " to " +
                        std::to_string(part->second - 1) + ", scored, have " + std::to_string(*rate / 1000) +
                        " kb/s of video");
        }
        return rate;
    } catch (const std::exception& error) {
        logger.warning(name() + ": the bitrate of the part scored could not be read: " + error.what());
        return std::nullopt;
    }
}

void JobRun::end_state(VideoEnd end) {
    for (std::size_t task = 0; task < tasks_.size(); ++task) {
        if (!tasks_[task].ended()) {
            const auto came_out = [this, task](const std::string& key) {
                return scored(task, key) ? MetricEnd{} : MetricEnd{MetricPhase::canceled, {}};
            };
            tell_state([&](StateWriter& video) { video.ends(task, came_out); });
        }
    }
    tell_state([&](StateWriter& video) { video.ends_video(end); });
    send_state();
}

void JobRun::does(VideoStep step) {
    const std::lock_guard lock(mutex_);
    tell_state([&](StateWriter& video) { video.does(step); });
    send_state();
}

void JobRun::finish() {
    does(VideoStep::putting_scores_together);
    std::optional<ComparisonResult> result;
    {
        const std::lock_guard lock(mutex_);
        if (!scheduler_.cancel.cancelled()) result = merged();
    }
    const auto frames_short = check_frame_pairing(result);
    const auto part_rate = rate_of_the_part(result);
    const std::lock_guard lock(mutex_);
    finalized_ = true;
    const bool stopped = cancel_.cancelled();
    if (stopped) retire_suspect_results(std::nullopt);
    const bool cancelled = scheduler_.cancel.cancelled();
    const auto failed = failures_to_report(cancelled);
    MetricFailures failed_metrics = metric_failures();
    if (cancelled && !has_task_result()) {
        result.reset();  // Cached scores alone do not count as progress on a cancelled run.
    } else if (stopped) {
        result = merged();  // Retirement can withdraw scores without queuing a retry.
    }
    if (result) {
        result->frames_short = frames_short;
        result->scored_bit_rate = part_rate;
        if (frames_short) log_pairing(*frames_short);
        if (!cancelled) add_unmade_yuv_failures(*result, failed, failed_metrics);
    }
    // Emit per-metric facts once, deduplicated across task and per-metric failures.
    send_facts(result, failures_by_metric(failed_metrics, failed, FailureOrder::metrics_first));
    end_state(cancelled                                  ? VideoEnd::canceled
              : !result                                  ? VideoEnd::failed
              : failed.empty() && failed_metrics.empty() ? VideoEnd::finished
                                                         : VideoEnd::some_failed);
    release_task_results();
    report_outcome(result, failed, failed_metrics, cancelled);
}

MetricFailures JobRun::failures_by_metric(const MetricFailures& failed_metrics,
                                              const std::vector<std::size_t>& failed, FailureOrder order) const {
    const bool metrics_first = order == FailureOrder::metrics_first;
    MetricFailures failures = metrics_first ? failed_metrics : MetricFailures{};
    for (const std::size_t task : failed) {
        const std::string why = why_failed(task).first;
        for (const std::string& key : as_asked(plan_[task].metric_keys, job_.metric_keys)) {
            if (!metrics_first || !has_failure(failed_metrics, key)) {
                set_failure(failures, key, why);
            }
        }
    }
    if (!metrics_first) {
        for (const auto& [key, why] : failed_metrics) {
            set_failure(failures, key, why);  // Replaces any task-level failure in place.
        }
    }
    return failures;
}

void JobRun::release_task_results() {
    for (TaskState& state : tasks_) {
        state.result.reset();
    }
}

void JobRun::report_outcome(const std::optional<ComparisonResult>& result, const std::vector<std::size_t>& failed,
                            const MetricFailures& failed_metrics, bool cancelled) const {
    if (!result) {
        report_no_result(failed, cancelled);
        return;
    }
    const std::string metrics = metric_labels(as_asked(result->metric_results.keys(), job_.metric_keys));
    if (!failed.empty() || !failed_metrics.empty()) {
        report_partial(*result, metrics, failed, failed_metrics);
        return;
    }
    logger.info(name() + " finished: " + metrics);
    if (scheduler_.events.job_finished) {
        scheduler_.events.job_finished(index_, *result);
    }
}

void JobRun::report_no_result(const std::vector<std::size_t>& failed, bool cancelled) const {
    const RunEvents& events = scheduler_.events;
    if (!cancelled && cancel_.cancelled_itself()) {
        // Stopped individually (JobScheduler::cancel_job): fail only this video while the run continues.
        logger.info(name() + ": stopped");
        if (events.job_failed) {
            events.job_failed(index_, stopped_at_the_time_limit, "", FailureCause::other);
        }
        return;
    }
    if (cancelled || (!failed.empty() && holds<Cancelled>(tasks_[failed.front()].error))) {
        logger.info(name() + ": canceled");
        scheduler_.report_cancelled_once();
        return;
    }
    // Prefer the first failed task with a specific FailureCause (e.g. cut_short over generic "no frames").
    const auto told = std::find_if(failed.begin(), failed.end(), [this](std::size_t task) {
        return failure_cause(tasks_[task].error) != FailureCause::other;
    });
    const std::optional<std::size_t> first =
        failed.empty() ? std::nullopt : std::optional(told != failed.end() ? *told : failed.front());
    const auto [message, tail] = !first
                                     ? std::pair<std::string, std::string>("No executable metric task was planned.", "")
                                     : failure_of(tasks_[*first].error);
    logger.error(name() + " failed: " + message + stderr_note(tail));
    if (events.job_failed) {
        events.job_failed(index_, message, tail, first ? failure_cause(tasks_[*first].error) : FailureCause::other);
    }
}

void JobRun::report_partial(const ComparisonResult& result, const std::string& metrics,
                            const std::vector<std::size_t>& failed, const MetricFailures& failed_metrics) const {
    std::string message;
    std::string stderr_tail;
    for (const std::size_t task : failed) {
        const auto [why, tail] = why_failed(task);
        message += (message.empty() ? "" : "\n") + metric_labels(as_asked(plan_[task].metric_keys, job_.metric_keys)) +
                   " failed: " + why;
        if (stderr_tail.empty()) {
            stderr_tail = tail;
        }
    }
    for (const auto& [key, why] : failed_metrics) {
        message += (message.empty() ? "" : "\n") + std::string(metric_definition(key).label) + " failed: " + why;
    }
    logger.warning(name() + " finished with failed metrics (kept: " + (metrics.empty() ? "none" : metrics) + "):\n" +
                   message + stderr_note(stderr_tail));
    if (scheduler_.events.job_partially_failed) {
        // Deduplicate per-metric failure reasons, keeping the latest reason per metric.
        scheduler_.events.job_partially_failed(index_, result, message, stderr_tail,
                                               failures_by_metric(failed_metrics, failed, FailureOrder::tasks_first));
    }
}

void JobRun::open_pass(std::size_t task, const std::vector<std::string>& keys) {
    TaskState& state = tasks_[task];
    state.pass_gave_scores = false;
    state.pass_clock.open(keys, scheduler_.cancel.now(), scheduler_.cancel.paused_seconds(), state.counted);
}

void JobRun::close_pass(std::size_t task, const std::string& end, std::optional<long long> frames,
                        const ComparisonResult* output) {
    TaskState& state = tasks_[task];
    std::optional<PassTiming> pass =
        state.pass_clock.close(scheduler_.cancel.now(), scheduler_.cancel.paused_seconds(), state.counted, frames);
    if (!pass) {
        return;
    }
    tell_state([&](StateWriter& video) { video.timed(task, pass->fps); });
    pass->task = plan_[task].kind;
    // Attribute the pass to GPU unless it fell back to CPU, or if every metric in a CPU-route task ran on GPU.
    const std::vector<std::string>& keys = pass->metric_keys;
    const bool all_on_gpu = !keys.empty() && std::all_of(keys.begin(), keys.end(), [&state](const std::string& key) {
        const auto it = state.placement.find(key);
        return it != state.placement.end() && it->second == Device::gpu;
    });
    const bool gpu_route = plan_[task].on_gpu() && !state.on_cpu;
    pass->on = gpu_route || all_on_gpu ? Device::gpu : Device::cpu;
    pass->gpu_keys = video_.on_gpu(task, keys);
    // A direct pass may close before the whole task returns its combined result.
    if (!output && state.pass_gave_scores && state.result) output = &*state.result;
    if (output) {
        for (const auto& key : pass->gpu_keys) {
            const auto* frame = output->metric_results.frame(key);
            if (frame && !frame->provenance.adapter.model.empty()) {
                pass->adapter = frame->provenance.adapter;
                break;
            }
        }
    }
    pass->end = state.pass_gave_scores ? "done" : end;  // Mark done if scores were already emitted.
    pass->decode = shown_decoding(state);
    pass->decode_why = decode_why(state, pass->decode);
    if (decode_timing::enabled && state.timings.empty() && pass->end == "done" && pass->paused_seconds == 0) {
        const auto& timing = decode_timing::task;
        if (timing.requests == 1 && timing.measured.pairs == pass->frames && timing.measured.fps > 0) {
            pass->decoder_fps = timing.measured.fps;
        }
    }
    state.timings.push_back(std::move(*pass));
}

// Returns the task's decode plan for display, annotating VVC streams decoded by vvdec-vulkan.
std::optional<HardwareDecoding> JobRun::shown_decoding(const TaskState& state) const {
    std::optional<HardwareDecoding> shown = state.decode;
    if (shown) {
        shown = decoding_now(*shown);
    }
    if (!shown || !state.on_vvdec_vulkan || vvdec_turned_off()) {
        return shown;
    }
    if (ascii_lower(job_.source_info.codec_name) == "vvc") {
        shown->source = std::string(vvdec_decoder);
    }
    if (ascii_lower(job_.distorted_info.codec_name) == "vvc") {
        shown->distorted = std::string(vvdec_decoder);
    }
    return shown;
}

// Explains why each stream stayed on CPU, preferring the task's own planned reasons over inferred ones.
SoftwareDecodingWhy JobRun::decode_why(const TaskState& state, const std::optional<HardwareDecoding>& shown) const {
    if (!shown) {
        return {};
    }
    const VideoInfo& test = job_.options.resample_test ? job_.source_info : job_.distorted_info;
    SoftwareDecodingWhy why =
        software_decoding_why(shown, job_.source_info, test, job_.options.gpu_decode, gpu_decoding_distrusted());
    if (!shown->source && !state.plan_why.source.empty()) {
        why.source = state.plan_why.source;
    }
    if (!shown->distorted && !state.plan_why.distorted.empty()) {
        why.distorted = state.plan_why.distorted;
    }
    return why;
}

void JobRun::send_facts(const std::optional<ComparisonResult>& result, const MetricFailures& failed) {
    if (facts_sent_) {
        return;
    }
    facts_sent_ = true;
    if (!scheduler_.events.job_facts) {
        return;
    }
    const CancelToken& cancel = scheduler_.cancel;
    RunFacts facts;
    facts.settings = VideoSettings{job_.source_info, job_.distorted_info, job_.options,
                                   job_.metric_keys, job_.metric_backends, job_.cvvdp};
    if (claimed_) {
        facts.started_utc = started_utc_;
        facts.seconds = cancel.now() - began_;
        facts.paused_seconds = cancel.paused_seconds() - paused_before_;
    }
    for (std::size_t task = 0; task < tasks_.size(); ++task) {
        close_pass(task, "cancelled");  // No-op if the task already closed its pass.
        append(facts.passes, tasks_[task].timings);
    }
    const bool cancelled = cancel.cancelled();
    for (const std::string& key : job_.metric_keys) {
        MetricOutcome outcome;
        const auto failure =
            std::find_if(failed.begin(), failed.end(), [&key](const auto& item) { return item.first == key; });
        if (result && result->has_metric(key)) {
            // Distinguish cached metrics kept as-is from metrics calculated in this run.
            outcome.status = job_.cached_metrics.has(key) && !task_calculates(key) ? metric_saved : metric_calculated;
        } else if (failure != failed.end()) {
            outcome = {metric_failed, failure->second};
        } else if (cancelled) {
            outcome.status = metric_cancelled;
        } else {
            outcome = {metric_not_run, "no task was planned to calculate it"};
        }
        facts.metrics.emplace_back(key, std::move(outcome));
    }
    scheduler_.events.job_facts(index_, facts);
}

void JobRun::report_stopped(VideoEnd end) {
    const std::lock_guard lock(mutex_);
    if (claimed_ && video_.state().end == VideoEnd::none) {
        end_state(end);
    }
    send_facts(std::nullopt, {});
}

void JobRun::tell_state(const std::function<void(StateWriter& video)>& change) {
    try {
        change(video_);
    } catch (const std::exception& error) {
        if (!std::exchange(state_fault_logged_, true)) {
            logger.error(name() + ": what it does can no longer be told right: " + error.what());
        }
    }
}

void JobRun::send_state() {
    if (scheduler_.events.video_state) {
        VideoState state = video_.state();
        state.asked = job_.metric_keys;
        progress_.work_out(state, scheduler_.cancel.now() - scheduler_.cancel.paused_seconds());
        scheduler_.events.video_state(index_, state);
    }
}

void JobRun::send_result_so_far(std::optional<ComparisonResult> result) const {
    if (finalized_ || !scheduler_.events.result_updated) {
        return;
    }
    if (!result) {
        result = merged();
    }
    if (result) {
        scheduler_.events.result_updated(index_, *result);
    }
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
