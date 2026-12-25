#include "job_run.h"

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
#include "vml/metrics.h"
#include "vml/number_format.h"
#include "vml/options.h"
#include "vml/pass_clock.h"
#include "vml/perceptual.h"
#include "vml/platform/paths.h"
#include "vml/python_text.h"
#include "vml/result_json.h"
#include "vml/results.h"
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

// Reason reported when a cached score's black-bar crop differs from the current run.
constexpr const char* saved_with_other_black_bars =
    "Its saved score was made with other black bars: it is calculated again on the next run.";

// Extracts the error message and optional tool stderr tail from a task exception.
std::pair<std::string, std::string> failure_of(const std::exception_ptr& error) {
    try {
        std::rethrow_exception(error);
    } catch (const VmafRunError& failure) {
        return {failure.what(), failure.stderr_tail()};
    } catch (const PerceptualRunError& failure) {
        return {failure.what(), failure.stderr_tail()};
    } catch (const std::exception& failure) {
        return {failure.what(), ""};
    } catch (...) {
        return {"an unknown error", ""};
    }
}

bool has_failure(const PerceptualFailures& failures, const std::string& key) {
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
    try {
        size = planned_size(job.source_info, job.distorted_info, job.options)
                   .value_or(analysis_dimensions(job.source_info, job.distorted_info, job.options));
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
    const bool no_xpsnr_sub = job.options.n_subsample == 1 || !contains(job.metric_keys, "xpsnr");
    const bool share_engine = job.share_decode && no_xpsnr_sub;
    const bool share_structural = job.share_decode && no_xpsnr_sub;
    const bool can_share_vship = (parallel || job.gpu_answers.shares_when_serial) && no_xpsnr_sub;
    std::vector<MetricTask> tasks =
        share_vmafs_pass(arrange_gpu_tasks(job.tasks, gpu_metrics_together, width, height, job.source_info.fps, deep),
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

// Returns a task's primary metric keys, excluding those co-scheduled in `cpu_beside`.
std::vector<std::string> own_keys(const MetricTask& task) {
    std::vector<std::string> keys;
    for (const std::string& key : task.metric_keys) {
        if (!contains(task.cpu_beside, key)) {
            keys.push_back(key);
        }
    }
    return keys;
}

// Planned execution device (CPU or GPU) for `key` within `task`.
Device planned_place(const MetricTask& task, const std::string& key, bool vmaf_on_gpu) {
    if (contains(task.gpu_planned, key)) {
        return Device::gpu;
    }
    if (!task.on_gpu() || (task.perceptual() && task.heavy_cpu && is_vship_or_cpu(key))) {
        return Device::cpu;  // Runs in GPU lane but executes on CPU (e.g. Vship found no GPU).
    }
    if (contains(task.structural_beside, key)) {
        return Device::cpu;  // GPU-planned structural keys returned Device::gpu above.
    }
    const bool beside = contains(task.cpu_beside, key) && !(key == "vmaf_hdr" && vmaf_on_gpu);
    return beside ? Device::cpu : Device::gpu;
}

// Builds the initial PlannedPass list per task for video progress state tracking.
std::vector<std::vector<PlannedPass>> passes_of(const std::vector<MetricTask>& plan, const VmafJob& job,
                                                bool gpu_metrics_together) {
    std::vector<std::vector<PlannedPass>> tasks;
    for (const MetricTask& task : plan) {
        std::vector<std::vector<std::string>> passes{task.metric_keys};
        if (task.perceptual() && task.on_gpu()) {
            passes = vship_passes(task.metric_keys, job.options.n_subsample, gpu_metrics_together);
        }
        tasks.emplace_back();
        if (task.stands_by()) {
            continue;
        }
        for (const std::vector<std::string>& keys : passes) {
            PlannedPass pass{task.reserves_gpu() ? Device::gpu : Device::cpu, {}};
            for (const std::string& key : keys) {
                pass.metrics.emplace_back(key, planned_place(task, key, job.options.vmaf_on_gpu));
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
      options_(job.options),
      tasks_(plan_.size()),
      video_(passes_of(plan_, job, scheduler.gpu_metrics_together)),
      progress_(scheduler.events.recorded_speed, pixels_of(job.source_info),
                estimate_total_frames(job.source_info, job.options,
                                      job.options.resample_test ? nullptr : &job.distorted_info)) {
    finished_tasks_ = static_cast<std::size_t>(std::ranges::count_if(
        plan_, [](const MetricTask& task) { return task.stands_by(); }));  // Count standby tasks as finished until queued.
}

bool JobRun::vmaf_family_on_gpu(std::size_t task) const {
    const MetricTask& planned = plan_[task];
    const std::vector<std::string>& keys = planned.metric_keys;
    const bool kept_on_cpu = planned.kind != TaskKind::gpu_vmaf && (planned.vmaf_on_cpu || has_vmaf_model_key(keys));
    return job_.options.vmaf_on_gpu && !kept_on_cpu;
}

std::pair<std::vector<std::string>, std::vector<std::string>> JobRun::shown_keys(std::size_t task) const {
    const MetricTask& planned = plan_[task];
    std::vector<std::string> own = as_asked(own_keys(planned), job_.metric_keys);
    std::vector<std::string> beside = as_asked(planned.cpu_beside, job_.metric_keys);
    // HDR VMAF alongside GPU VMAF scores its features on GPU, so list it under GPU metrics.
    if (pool_of(task) == Device::gpu && job_.options.vmaf_on_gpu) {
        if (const auto hdr = std::find(beside.begin(), beside.end(), "vmaf_hdr"); hdr != beside.end()) {
            own.push_back(*hdr);
            beside.erase(hdr);
        }
    }
    return {std::move(own), std::move(beside)};
}

std::string JobRun::task_name(std::size_t task) const {
    const auto [own, beside] = shown_keys(task);
    const bool gpu_offered = vmaf_family_on_gpu(task);
    const bool on_cpu = pool_of(task) == Device::cpu;
    std::string name = std::string(on_cpu ? "CPU" : "GPU") + " metrics (" +
                       (on_cpu ? cpu_metrics_text(own, job_.options, gpu_offered) : metric_labels(own)) + ")";
    if (!beside.empty()) {
        name += " with CPU metrics (" + cpu_metrics_text(beside, job_.options, gpu_offered) + ") beside them";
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
    for (const auto& [key, backend] : job_.perceptual_backends) {
        settings += ", " + std::string(metric_definition(key).label) + " on " + ascii_upper(device_text(backend));
    }
    settings += ", Vship build " + std::string(vship_build_label(options.vship_build));
    if (const VshipBuild in_use = vship_build_in_use(options.vship_build); in_use != options.vship_build) {
        settings += " (" + std::string(vship_build_label(in_use)) + " in use)";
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
    options_ = job_.options;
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
    return !pass_outputs_.empty() ||
           std::any_of(tasks_.begin(), tasks_.end(), [](const TaskState& state) { return state.finished(); });
}

ComparisonResult JobRun::execute_task(std::size_t task) {
    VmafOptions options =
        options_.with_only([this, task](const std::string& key) { return contains(plan_[task].metric_keys, key); });
    for (const std::string& key : plan_[task].metric_keys) {
        if (metric_definition(key).is_plane()) {
            options.set_metric_enabled(key, true);  // Enable implicitly planned plane metrics.
        }
    }
    if (contains(plan_[task].metric_keys, "xpsnr")) {
        options.ssim_step = options.n_subsample;
    }
    if (!plan_[task].on_gpu() && contains(plan_[task].metric_keys, "xpsnr")) {
        options.n_subsample = 1;
    }
    options.vmaf_on_gpu = vmaf_family_on_gpu(task);
    options.vship_beside = plan_[task].vship_beside;
    options.cvvdp_beside = job_.cvvdp;
    options.structural_beside = plan_[task].structural_beside;
    ComparisonResult result = scheduler_.runner(
        job_, options,
        [this, task](long long current, long long total) { report_progress(task, current, total); },
        [this, task](const RunStatus& status) { report_status(task, status); }, cancel_);
    conform(result, job_);
    return result;
}

PerceptualTaskOutput JobRun::execute_perceptual(std::size_t task) {
    if (!scheduler_.perceptual_runner) {
        throw std::logic_error("no runner for the perceptual metrics");
    }
    PerceptualHooks hooks;
    hooks.on_progress = [this, task](long long current, long long total) {
        report_progress(task, current, total);
    };
    hooks.on_status = [this, task](const RunStatus& status) { report_status(task, status); };
    hooks.on_pass_done = [this, task](const PerceptualTaskOutput& output) { report_pass(task, output); };
    hooks.on_scores_dropped = [this, task] { drop_pass_scores(task); };
    hooks.on_pass = [this, task](int number, int count, const std::vector<std::string>& keys) {
        report_pass_start(task, number, count, keys);
    };
    hooks.on_cpu = [this, task](const std::vector<std::string>& keys) { report_cpu(task, keys); };
    return scheduler_.perceptual_runner(job_, plan_[task].metric_keys, scheduler_.gpu_metrics_together, hooks, cancel_);
}

std::exception_ptr JobRun::cut_short_before(std::size_t task) const {
    if (plan_[task].kind != TaskKind::perceptual) {
        return nullptr;
    }
    const std::lock_guard lock(mutex_);
    for (const std::size_t other : failed_) {
        if (plan_[other].kind == TaskKind::perceptual &&
            failure_cause(tasks_[other].error) == FailureCause::cut_short) {
            return tasks_[other].error;
        }
    }
    return nullptr;
}

void JobRun::report_pass(std::size_t task, const PerceptualTaskOutput& output) {
    const std::lock_guard lock(mutex_);
    pass_outputs_.emplace_back(task, output);
    TaskState& state = tasks_[task];
    state.pass_gave_scores = true;
    // The frames counted, not output.compared_frame_count, which leaves out those scored around a part of the video.
    const double fps =
        state.pass_clock.fps_so_far(scheduler_.cancel.now(), scheduler_.cancel.paused_seconds(), state.counted);
    tell_state([&](StateWriter& video) {
        video.timed(task, fps);  // First: a pass with all its scores ends in made(), before close_pass().
        video.made(task, output.metrics.keys());
    });
    send_state();
    if (job_.metric_keys.size() > 1) {  // Single-metric jobs emit their final result immediately.
        send_result_so_far();
    }
}

void JobRun::drop_pass_scores(std::size_t task) {
    const std::lock_guard lock(mutex_);
    const std::optional<ComparisonResult> before = merged();
    MetricResultSet own = scores_of(task);
    std::erase_if(pass_outputs_, [task](const auto& pass) { return pass.first == task; });
    begin_anew(task);
    tasks_[task].on_cpu = false;
    tell_state(
        [&](StateWriter& video) { video.starts_afresh(task, Restart::none, false); });  // Next status explains why.
    send_state();
    withdraw(std::move(own), before);
}

MetricResultSet JobRun::scores_of(std::size_t task) const {
    MetricResultSet own;
    if (tasks_[task].result) {
        own.add_all(tasks_[task].result->metric_results);
    } else if (tasks_[task].perceptual) {
        own.add_all(tasks_[task].perceptual->metrics);
    } else {
        for (const auto& [pass_task, output] : pass_outputs_) {
            if (pass_task == task) {
                own.add_all(output.metrics);
            }
        }
    }
    return own;
}

void JobRun::withdraw(MetricResultSet own, const std::optional<ComparisonResult>& before) {
    if (own.empty()) {
        return;
    }
    const std::optional<ComparisonResult> now = merged();
    const std::vector<std::string> keys = own.keys();
    for (const std::string& key : before->metric_results.keys()) {
        if (!own.has(key) && (!now || !now->has_metric(key))) {
            own.copy_from(before->metric_results, key);  // Also withdraw derived metrics (e.g. VMAF YUV).
        }
    }
    logger.info(name() + ": " + metric_labels(own.keys(), " and ") + " withdrawn: their pictures may have been wrong");
    if (scheduler_.events.scores_withdrawn) {
        scheduler_.events.scores_withdrawn(index_, own);
    }
    if (now && std::any_of(keys.begin(), keys.end(), [&now](const std::string& key) { return now->has_metric(key); })) {
        send_result_so_far();  // Restore any prior cached score that now shows again.
    }
}

std::vector<std::size_t> JobRun::made_from_wrong_pictures(std::optional<std::size_t> ended) const {
    using Crops = std::pair<std::optional<CropBox>, std::optional<CropBox>>;
    const auto crops_of = [this](std::size_t task) -> std::optional<Crops> {
        const TaskState& state = tasks_[task];
        const auto passed = std::find_if(pass_outputs_.begin(), pass_outputs_.end(),
                                         [task](const auto& pass) { return pass.first == task; });
        return state.result ? std::optional<Crops>({state.result->source_crop, state.result->distorted_crop})
               : state.perceptual
                   ? std::optional<Crops>({state.perceptual->source_crop, state.perceptual->distorted_crop})
               : passed != pass_outputs_.end()
                   ? std::optional<Crops>({passed->second.source_crop, passed->second.distorted_crop})
                   : std::nullopt;
    };
    // Skip crop comparison for resolution tests (tasks represent its single crop differently).
    const bool bars_found = detects_black_bars(options_.crop_mode) && !options_.resample_test;
    const std::optional<Crops> found_since = bars_found && ended ? crops_of(*ended) : std::nullopt;
    std::vector<std::size_t> wrong;
    for (std::size_t task = 0; task < tasks_.size(); ++task) {
        const TaskState& state = tasks_[task];
        const std::optional<Crops> crops = crops_of(task);  // nullopt if the task produced no scores.
        if ((state.finished() || state.error) && crops && !state.right_pictures &&
            (state.ffmpeg_gpu_decoding || (found_since && crops != found_since))) {
            wrong.push_back(task);
        }
    }
    return wrong;
}

void JobRun::forget_task(std::size_t task) {
    const std::optional<ComparisonResult> before = merged();
    MetricResultSet own = scores_of(task);
    TaskState fresh;
    fresh.timings = std::move(tasks_[task].timings);
    tasks_[task] = std::move(fresh);
    std::erase_if(pass_outputs_, [task](const auto& pass) { return pass.first == task; });
    std::erase(failed_, task);
    tell_state([&](StateWriter& video) { video.starts_afresh(task, Restart::other_decoder, true); });
    withdraw(std::move(own), before);
}

bool JobRun::make_wrong_tasks_again(std::size_t ended) {
    if (!gpu_decoding_distrusted() || cancel_.cancelled()) {
        return false;
    }
    const std::vector<std::size_t> wrong = made_from_wrong_pictures(ended);
    tasks_[ended].right_pictures = true;  // Already validated by this check.
    for (const std::size_t task : wrong) {
        logger.info(name() + ": " + task_name(task) + " are made again with the videos decoded on the CPU");
        forget_task(task);
        tasks_[task].right_pictures = true;  // Re-run will use CPU decoding; do not retry a second time.
        again_.push_back(task);
        --finished_tasks_;
    }
    if (!wrong.empty()) {
        send_state();
    }
    return !wrong.empty();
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
    while (plan_[task].feeds_vship && plan_[task].gpu_cost.memory_mb > room_mb) {
        // Pick the standby task with the largest VRAM footprint that has not yet been split off.
        const auto beside_mb = [](const MetricTask& other) {
            return other.stands_by() && other.metric_keys.empty() ? other.memory_beside_mb : -1;
        };
        const auto most = std::ranges::max_element(plan_, {}, beside_mb);
        if (beside_mb(*most) < 0) {
            break;
        }
        leave_to(task, static_cast<std::size_t>(most - plan_.begin()), most->stands_by_for,
                 "the GPU has too little free memory for all in one", Restart::none);
    }
}

void JobRun::leave_to(std::size_t task, std::size_t own, const std::vector<std::string>& keys, const std::string& why,
                      Restart restart) {
    MetricTask& planned = plan_[task];
    for (std::vector<std::string>* from :
         {&planned.metric_keys, &planned.vship_beside, &planned.structural_beside, &planned.gpu_planned}) {
        std::erase_if(*from, [&keys](const std::string& key) { return contains(keys, key); });
    }
    planned.gpu_cost.memory_mb -= plan_[own].memory_beside_mb;  // Keep cost accurate if `task` retries.
    tasks_[task].pass_clock.rename(planned.metric_keys);
    append(plan_[own].metric_keys, keys);
    tell_state([&](StateWriter& video) { video.leaves_to(task, own, keys, restart); });
    logger.info(name() + ": " + metric_labels(keys, " and ") + " gets a pass of its own, after VMAF's: " +
                std::string(without_full_stop(why)));
}

void JobRun::queue_vships_passes() {
    for (std::size_t task = 0; task < plan_.size(); ++task) {
        if (plan_[task].stands_by() && !plan_[task].metric_keys.empty()) {
            plan_[task].stands_by_for.clear();
            again_.push_back(task);
            --finished_tasks_;
        }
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
                     [&state](const std::string& key) { return !contains(state.placed_keys, key); });
        tell_state([&](StateWriter& video) { video.places(task, unplaced, {}); });
    }
    bool fell = false;
    tell_state([&](StateWriter& video) { fell = video.counts(task, {current, total}); });
    if (fell) {
        logger.warning(name() + ": " + task_name(task) + " count from " + std::to_string(current) + " again after " +
                       std::to_string(state.counted) + ", and no status said why");
    }
    state.counted = current;
    if (state.pass_clock.awaits_first_report()) {
        state.pass_clock.first_report(scheduler_.cancel.now(), scheduler_.cancel.paused_seconds(), current);
    }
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
        std::vector<std::string>& gpu_keys = tasks_[task].gpu_keys;
        std::erase_if(gpu_keys, [&metrics](const std::string& key) { return contains(metrics, key); });
        gpu_keys.insert(gpu_keys.end(), on_gpu.begin(), on_gpu.end());
        std::vector<std::string>& placed = tasks_[task].placed_keys;
        std::copy_if(metrics.begin(), metrics.end(), std::back_inserter(placed),
                     [&placed](const std::string& key) { return !contains(placed, key); });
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
    begin_another_attempt(task, status);
    tell_state([&](StateWriter& video) { video.says(task, status); });
    if (!status.to_cpu.empty()) {  // Record CPU fallback immediately before the replacement scorer starts.
        std::erase_if(state.gpu_keys, [&status](const std::string& key) { return contains(status.to_cpu, key); });
        append(state.placed_keys, status.to_cpu);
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

void JobRun::begin_another_attempt(std::size_t task, const RunStatus& status) {
    const bool alone = status.kind == StatusKind::gpu_retry_alone;
    // Perceptual tasks signal CPU fallback via report_cpu() instead.
    const bool to_the_cpu = !plan_[task].perceptual() && status.restart == Restart::gpu_error && !status.to_cpu.empty();
    if (alone || to_the_cpu) {
        begin_anew(task);
    }
}

void JobRun::begin_anew(std::size_t task) {
    TaskState& state = tasks_[task];
    close_pass(task, "failed");
    state.named = false;
    state.counts = false;
    state.counted = 0;
    open_pass(task, plan_[task].metric_keys);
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
    std::optional<PerceptualTaskOutput> perceptual;
    std::exception_ptr error;
    try {
        if (const std::exception_ptr cut_short = cut_short_before(task)) {
            std::rethrow_exception(cut_short);
        }
        if (plan_[task].perceptual()) {
            perceptual = execute_perceptual(task);
        } else {
            output = execute_task(task);
        }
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
        if (perceptual) {
            for (const auto& [key, why] : perceptual->failures) {
                logger.error(name() + ": " + std::string(metric_definition(key).label) + " failed: " + why);
            }
        }
    }
    const std::lock_guard lock(mutex_);
    TaskState& state = tasks_[task];
    if (!error || (!holds<Cancelled>(error) && failure_cause(error) == FailureCause::other)) {
        leave_to_vships_passes(task, output ? &*output : nullptr,
                               error ? "VMAF failed: " + failure_of(error).first : std::string(), Restart::error);
    }
    if (plan_[task].feeds_vship) {
        queue_vships_passes();
    }
    // Use exact compared_frame_count for non-perceptual results (last progress tick may lag final frame).
    close_pass(task,
               output                             ? "done"
               : error && holds<Cancelled>(error) ? "cancelled"
                                                  : "failed",
               output ? std::optional(output->compared_frame_count) : std::nullopt);
    if (error) {
        state.error = error;
        failed_.push_back(task);
    } else {
        state.result = std::move(output);
        state.perceptual = std::move(perceptual);
    }
    tell_state([&](StateWriter& video) {
        video.ends(task, [this, task](const std::string& key) { return metric_end(task, key); });
    });
    send_state();
    ++finished_tasks_;
    const bool some_again = make_wrong_tasks_again(task);
    const bool last = finished_tasks_ == tasks_.size();
    if ((state.finished() || some_again) && !last) {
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
    if (state.result) {
        return state.result->has_metric(key);
    }
    if (state.perceptual) {
        return state.perceptual->metrics.has(key);
    }
    return std::any_of(pass_outputs_.begin(), pass_outputs_.end(),
                       [&key, task](const auto& pass) { return pass.first == task && pass.second.metrics.has(key); });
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
    if (state.perceptual) {
        const std::string* found = vml::failure_of(state.perceptual->failures, key);
        why = found != nullptr ? *found : std::string();
    } else if (const auto found = state.result->metric_failures.find(key);
               found != state.result->metric_failures.end()) {
        why = found->second;
    }
    return {MetricPhase::failed, why.empty() ? "its scorer gave no score of it" : why};
}

std::optional<FramesShort> JobRun::check_frame_pairing() {
    FramesShort short_of;
    {
        const std::lock_guard lock(mutex_);
        if (scheduler_.cancel.cancelled()) {
            // Skip frame-count verification on cancel; preserve any cached verdict.
            return job_.cached_result ? job_.cached_result->frames_short : std::nullopt;
        }
        const std::optional<ComparisonResult> result = merged();
        if (!result) {
            return std::nullopt;
        }
        const std::optional<FramesShort> seen = frames_short_of_lengths(
            *result, compares_to_the_end(options_, job_.source_info, job_.distorted_info), options_.n_subsample);
        if (!seen) {
            return std::nullopt;
        }
        short_of = *seen;
        // Reuse cached frame counts if they were already counted for the same scored pair count.
        if (job_.cached_result) {
            const std::optional<FramesShort>& saved = job_.cached_result->frames_short;
            if (saved && !saved->to_count() && saved->scored_pairs == short_of.scored_pairs) {
                short_of.source_frames = saved->source_frames;
                short_of.test_frames = saved->test_frames;
                short_of.counts_refused = saved->counts_refused;  // Do not re-attempt a previously refused count.
                return short_of;  // Keeps newly computed length fields that older cached verdicts lacked.
            }
        }
    }
    if (!scheduler_.events.count_frames) {
        return short_of;
    }
    does(VideoStep::counting_frames);
    logger.info(name() + ": " + std::to_string(short_of.scored_pairs) + " frame pairs scored where the videos' " +
                "lengths hold " + std::to_string(short_of.length_frames) + "; counting each video's frames");
    try {
        return count_frames_short(short_of, job_.source_info, job_.distorted_info, scheduler_.events.count_frames,
                                  options_.leads);
    } catch (const Cancelled&) {
        return short_of;
    }
}

// Returns the bitrate of the scored sub-range (from cache if matching, otherwise read from packets).
std::optional<long long> JobRun::rate_of_the_part() {
    std::optional<ComparisonResult> result;
    {
        const std::lock_guard lock(mutex_);
        if (scheduler_.cancel.cancelled()) {
            return job_.cached_result ? job_.cached_result->scored_bit_rate : std::nullopt;
        }
        result = merged();
    }
    if (!result) {
        return std::nullopt;
    }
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
        if (!tasks_[task].finished() && !tasks_[task].error) {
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
    const std::optional<FramesShort> frames_short = check_frame_pairing();
    const std::optional<long long> part_rate = rate_of_the_part();
    const std::lock_guard lock(mutex_);
    finalized_ = true;
    if (gpu_decoding_distrusted() && cancel_.cancelled()) {
        // Do not re-run tainted tasks after cancel; mark them cancelled instead.
        for (const std::size_t wrong : made_from_wrong_pictures(std::nullopt)) {
            forget_task(wrong);
            tasks_[wrong].error = std::make_exception_ptr(Cancelled());
            failed_.push_back(wrong);
            tell_state([&](StateWriter& video) {
                video.ends(wrong, [this, wrong](const std::string& key) { return metric_end(wrong, key); });
            });
        }
    }
    const bool cancelled = scheduler_.cancel.cancelled();
    const std::vector<std::size_t> failed = failures_to_report(cancelled);
    const std::optional<PerceptualTaskOutput> perceptual = perceptual_so_far();
    PerceptualFailures failed_metrics = metric_failures(perceptual);
    const std::optional<ComparisonResult> result =
        result_of(cancelled, perceptual.has_value(), frames_short, part_rate);
    if (result && !cancelled) {
        add_unmade_yuv_failures(*result, failed, failed_metrics);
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

std::vector<std::size_t> JobRun::failures_to_report(bool cancelled) const {
    std::vector<std::size_t> failed;
    for (const std::size_t task : failed_) {
        if (!cancelled || !holds<Cancelled>(tasks_[task].error)) {
            failed.push_back(task);
        }
    }
    return failed;
}

// Collects per-metric failures from completed tasks and incompatible cached scores.
PerceptualFailures JobRun::metric_failures(const std::optional<PerceptualTaskOutput>& perceptual) const {
    PerceptualFailures failed_metrics = perceptual ? perceptual->failures : PerceptualFailures{};
    for (const TaskState& state : tasks_) {
        if (state.result) {
            for (const auto& [key, why] : state.result->metric_failures) {
                // Attribute implicit VMAF U/V failures to vmaf_yuv; other planes report via their parent metric.
                const std::string name = name_as_asked(key, job_.metric_keys);
                if (name == key || name == "vmaf_yuv") {
                    set_failure(failed_metrics, name, why);
                }
            }
        }
    }
    if (job_.cached_result && !saved_scores_fit()) {
        for (const std::string& key : job_.cached_metrics.keys()) {
            const bool luma_kept_alone =
                std::any_of(planes_metrics.begin(), planes_metrics.end(),
                            [&key](const PlanesMetric& metric) { return metric.y == key; }) &&
                !contains(job_.metric_keys, key);  // Implicit luma for a YUV metric; reported under the YUV metric.
            if (!task_calculates(key) && !luma_kept_alone) {
                set_failure(failed_metrics, key, saved_with_other_black_bars);
            }
        }
        // Also mark any YUV metric that depended on a cached Y plane that no longer fits.
        for (const PlanesMetric& metric : planes_metrics) {
            const std::string key(metric.key);
            if (contains(job_.metric_keys, key) && !task_calculates(key)) {
                set_failure(failed_metrics, key, saved_with_other_black_bars);
            }
        }
    }
    return failed_metrics;
}

std::optional<ComparisonResult> JobRun::result_of(bool cancelled, bool perceptual_scored,
                                                  const std::optional<FramesShort>& frames_short,
                                                  std::optional<long long> part_rate) const {
    // If cancelled before any task produced scores, treat the job as cancelled even if cached scores existed.
    const bool calculated = perceptual_scored || std::any_of(tasks_.begin(), tasks_.end(), [](const TaskState& state) {
                                return state.result.has_value();
                            });
    if (cancelled && !calculated) {
        return std::nullopt;
    }
    std::optional<ComparisonResult> result = merged();
    if (result) {
        result->frames_short = frames_short;  // Replaces any cached verdict (preserved when cancelled).
        result->scored_bit_rate = part_rate;
        if (frames_short) {
            log_pairing(*frames_short);
        }
    }
    return result;
}

void JobRun::log_pairing(const FramesShort& frames_short) const {
    if (!frames_short.in_step()) {
        logger.warning(name() + ": " + frames_short_text(frames_short));
    } else if (*frames_short.source_frames == *frames_short.test_frames) {
        logger.info(name() + ": the two videos have the same number of frames (" +
                    std::to_string(*frames_short.source_frames) + "): their frames are paired in step");
    } else {
        logger.info(name() + ": the reference has " + std::to_string(*frames_short.source_frames) +
                    " frames and the test video " + std::to_string(*frames_short.test_frames) +
                    ", of different lengths, and the one with fewer lacks no more of its length: their frames "
                    "are paired in step");
    }
}

void JobRun::add_unmade_yuv_failures(const ComparisonResult& result, const std::vector<std::size_t>& failed,
                                     PerceptualFailures& failed_metrics) const {
    // Report vmaf_yuv if VMAF failed or its planes had mismatched frame sets.
    if (contains(job_.metric_keys, "vmaf_yuv") && !result.has_metric("vmaf_yuv") &&
        !has_failure(failed_metrics, "vmaf_yuv") && !any_task_failed(failed, [this](const MetricTask& task) {
            return contains(as_asked(task.metric_keys, job_.metric_keys), "vmaf_yuv");
        })) {
        set_failure(failed_metrics, "vmaf_yuv",
                    result.has_metric("vmaf") ? "it needs VMAF and its U and V scored on the same frames"
                                              : "it is made from VMAF's score, which failed");
    }
    // Report any 6:1:1 YUV metric whose cached Y and newly scored U/V had mismatched frame sets.
    for (const PlanesMetric& metric : planes_metrics) {
        const std::string key(metric.key);
        if (contains(job_.metric_keys, key) && !result.has_metric(key) && !task_calculates(key) &&
            !has_failure(failed_metrics, key) && !any_task_failed(failed, [&metric](const MetricTask& task) {
                return contains(task.metric_keys, metric.u) || contains(task.cpu_beside, metric.u);
            })) {
            set_failure(failed_metrics, key, "it needs its saved Y and its U and V scored on the same frames");
        }
    }
}

PerceptualFailures JobRun::failures_by_metric(const PerceptualFailures& failed_metrics,
                                              const std::vector<std::size_t>& failed, FailureOrder order) const {
    const bool metrics_first = order == FailureOrder::metrics_first;
    PerceptualFailures failures = metrics_first ? failed_metrics : PerceptualFailures{};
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
        state.perceptual.reset();
    }
    pass_outputs_.clear();
}

void JobRun::report_outcome(const std::optional<ComparisonResult>& result, const std::vector<std::size_t>& failed,
                            const PerceptualFailures& failed_metrics, bool cancelled) const {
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
                            const std::vector<std::size_t>& failed, const PerceptualFailures& failed_metrics) const {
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

void JobRun::close_pass(std::size_t task, const std::string& end, std::optional<long long> frames) {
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
        return contains(state.gpu_keys, key);
    });
    const bool gpu_route = plan_[task].on_gpu() && !state.on_cpu;
    pass->on = gpu_route || all_on_gpu ? Device::gpu : Device::cpu;
    pass->gpu_keys = video_.on_gpu(task, keys);
    pass->end = state.pass_gave_scores ? "done" : end;  // Mark done if scores were already emitted.
    pass->decode = shown_decoding(state);
    pass->decode_why = decode_why(state, pass->decode);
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
    const VideoInfo& test = options_.resample_test ? job_.source_info : job_.distorted_info;
    SoftwareDecodingWhy why =
        software_decoding_why(shown, job_.source_info, test, options_.gpu_decode, gpu_decoding_distrusted());
    if (!shown->source && !state.plan_why.source.empty()) {
        why.source = state.plan_why.source;
    }
    if (!shown->distorted && !state.plan_why.distorted.empty()) {
        why.distorted = state.plan_why.distorted;
    }
    return why;
}

void JobRun::send_facts(const std::optional<ComparisonResult>& result, const PerceptualFailures& failed) {
    if (facts_sent_) {
        return;
    }
    facts_sent_ = true;
    if (!scheduler_.events.job_facts) {
        return;
    }
    const CancelToken& cancel = scheduler_.cancel;
    RunFacts facts;
    facts.settings = VideoSettings{job_.source_info, job_.distorted_info,      begun_ ? options_ : job_.options,
                                   job_.metric_keys, job_.perceptual_backends, job_.cvvdp};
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

void JobRun::send_result_so_far() const {
    if (finalized_ || !scheduler_.events.result_updated) {
        return;
    }
    if (const std::optional<ComparisonResult> result = merged()) {
        scheduler_.events.result_updated(index_, *result);
    }
}

}  // namespace vml::job_parts
