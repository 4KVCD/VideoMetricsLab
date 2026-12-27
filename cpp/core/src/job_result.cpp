#include "job_result.h"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "job_parts.h"
#include "job_run.h"
#include "vml/app_log.h"
#include "vml/cancel.h"
#include "vml/ffmpeg_run.h"
#include "vml/frame_pairing.h"
#include "vml/metrics.h"
#include "vml/direct_metrics.h"
#include "vml/results.h"
#include "vml/size_changes.h"
#include "vml/task_kinds.h"
#include "vml/task_plan.h"
#include "vml/video.h"
#include "vml/vmaf_job.h"
#include "yuv_scores.h"

namespace vml::job_parts {

namespace {

// Reason reported when a cached score's black-bar crop differs from the current run.
constexpr const char* saved_with_other_black_bars =
    "Its saved score was made with other black bars: it is calculated again on the next run.";

}  // namespace

// True if the requested crops match `saved`'s crops (treating full-frame no-op crops as equivalent to none).
bool cuts_as_saved(const ComparisonResult& saved, const VideoInfo& source, const VideoInfo& distorted,
                   const std::optional<CropBox>& source_crop, const std::optional<CropBox>& distorted_crop) {
    const auto same_box = [](const std::optional<CropBox>& first, const std::optional<CropBox>& second,
                             const VideoInfo& info) {
        const auto [width, height] = info.frame_size();
        const auto cuts_nothing = [&](const std::optional<CropBox>& box) { return !box || box->is_noop(width, height); };
        return first == second || (cuts_nothing(first) && cuts_nothing(second));
    };
    return same_box(saved.source_crop, source_crop, source) && same_box(saved.distorted_crop, distorted_crop, distorted);
}

// Preserve the full XPSNR timeline when combining it with sampled frame metrics.
void conform(ComparisonResult& result, const VmafJob& job) {
    const bool libvmaf = std::any_of(job.metric_keys.begin(), job.metric_keys.end(), [](const std::string& key) {
        return key != "xpsnr" && metric_definition(key).ffmpeg_binding;
    });
    const int step = libvmaf ? job.options.n_subsample : 1;
    if (step <= 1 || (result.has_metric("xpsnr") && result.metric_results.keys().size() == 1)) {
        return;
    }
    MetricResultSet conformed;
    for (const std::string& key : result.metric_results.keys()) {
        if (const FrameMetricResult* frame = result.metric_results.frame(key)) {
            conformed.add(key == "xpsnr" ? *frame : sampled_every(*frame, step));
        } else {
            conformed.add(*result.metric_results.sequence(key));
        }
    }
    result.metric_results = std::move(conformed);
}

ComparisonResult comparison_from_direct(const VmafJob& job, const VmafOptions& options,
                                            const DirectTaskOutput& output) {
    ComparisonResult result;
    result.source = job.source_info.path;
    result.distorted = job.result_distorted_path.value_or(job.distorted_info.path);
    result.fps = job.source_info.fps;
    result.source_crop = output.source_crop;
    result.distorted_crop = output.distorted_crop;
    result.source_info = job.source_info;
    result.distorted_info = job.distorted_info;
    // Record mid-stream size changes at the cropped resolution (size_changes.h).
    mark_size_changes(result.source_info, result.distorted_info);
    result.scale_direction = options.scale_direction;
    result.scale_algorithm = options.scale_algorithm;
    result.compared_frame_count = output.compared_frame_count;
    result.leads = options.pair_leads();
    if (options.resample_test) {  // Match resample_test_on_gpu() synthetic path and metadata.
        result.distorted = job.result_distorted_path.value_or(
            synthetic_resample_distorted_path(job.source_info.path, *options.resample_test));
        result.resample_target = options.resample_test;
        result.scale_algorithm = options.resample_test->scaler;
    }
    result.metric_results = output.metrics;
    for (const auto& [key, reason] : output.failures) {
        result.metric_failures[key] = reason;
    }
    return result;
}

bool JobRun::task_calculates(const std::string& key) const {
    return std::any_of(plan_.begin(), plan_.end(), [&key](const MetricTask& task) {
        return contains(task.metric_keys, key) || contains(task.beside_vmaf, key);
    });
}

// True if cached scores were computed with the same crops as this run's tasks (avoiding mixing different black-bar crops).
bool JobRun::saved_scores_fit() const {
    return std::ranges::all_of(tasks_, [&](const TaskState& state) {
        return !state.result || cuts_as_saved(*job_.cached_result, job_.source_info, job_.distorted_info,
                                              state.result->source_crop, state.result->distorted_crop);
    });
}

// Metadata comes from the first primary result, then the cache, then the
// first direct metric. Fresh scores always take priority over saved ones.
std::optional<ComparisonResult> JobRun::merged() const {
    std::optional<ComparisonResult> result;
    const auto add_scores = [&](const ComparisonResult& from, const MetricResultSet& scores, bool saved) {
        for (const auto& key : scores.keys()) {
            if (saved && result->has_metric(key)) {
                continue;
            }
            result->metric_results.copy_from(scores, key);
            // Keep a fresh model choice when backfilling only its score.
            if (key == "vmaf" && (!saved || result->model.empty())) {
                result->model = from.model;
            } else if (key == "vmaf_v1" && (!saved || !result->model_choice_v1)) {
                result->model_v1 = from.model_v1;
                result->model_choice_v1 = from.model_choice_v1;
            } else if (key == "vmaf_hdr" && (!saved || !result->model_choice_hdr)) {
                result->model_hdr = from.model_hdr;
                result->model_choice_hdr = from.model_choice_hdr;
            }
        }
    };
    for (std::size_t task = 0; task < tasks_.size(); ++task) {
        const auto& part = tasks_[task].result;
        if (part && !plan_[task].is_direct()) {
            if (!result) {
                result = *part;
            } else {
                add_scores(*part, part->metric_results, false);
            }
        }
    }
    const bool cached = job_.cached_result && !job_.cached_metrics.empty() && saved_scores_fit();
    if (!result && cached) {
        result = *job_.cached_result;
        result->source_info.take_current_reading(job_.source_info);
        result->distorted_info.take_current_reading(job_.distorted_info);
    }
    const bool direct_only = !result;
    for (std::size_t task = 0; task < tasks_.size(); ++task) {
        const auto& part = tasks_[task].result;
        if (!part || !plan_[task].is_direct()) {
            continue;
        }
        if (!result) {
            result = *part;
        } else {
            result->metric_results.add_all(part->metric_results);
            if (direct_only) {
                result->compared_frame_count = std::max(result->compared_frame_count, part->compared_frame_count);
            }
        }
    }
    if (cached) {
        add_scores(*job_.cached_result, job_.cached_metrics, true);
    }
    if (result) {
        make_vmaf_yuv(result->metric_results, job_.metric_keys);
        make_611(result->metric_results, job_.metric_keys);
    }
    return result;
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

// Collects per-metric failures from completed/partial tasks and incompatible cached scores.
MetricFailures JobRun::metric_failures() const {
    MetricFailures failed_metrics;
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

std::optional<ComparisonResult> JobRun::result_of(bool cancelled, const std::optional<FramesShort>& frames_short,
                                                  std::optional<long long> part_rate) const {
    // If cancelled before any task produced scores, treat the job as cancelled even if cached scores existed.
    const bool calculated =
        std::any_of(tasks_.begin(), tasks_.end(), [](const TaskState& state) { return state.result.has_value(); });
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
                                     MetricFailures& failed_metrics) const {
    // Report vmaf_yuv if VMAF failed or its planes had mismatched frame sets.
    if (contains(job_.metric_keys, "vmaf_yuv") && !result.has_metric("vmaf_yuv") &&
        vml::failure_of(failed_metrics, "vmaf_yuv") == nullptr &&
        !any_task_failed(failed, [this](const MetricTask& task) {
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
            vml::failure_of(failed_metrics, key) == nullptr && !any_task_failed(failed, [&metric](const MetricTask& task) {
                return contains(task.metric_keys, metric.u) || contains(task.beside_vmaf, metric.u);
            })) {
            set_failure(failed_metrics, key, "it needs its saved Y and its U and V scored on the same frames");
        }
    }
}

}  // namespace vml::job_parts
