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
#include "vml/perceptual.h"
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

// Combines completed perceptual task outputs (and in-progress pass outputs) so far, or nullopt if none.
std::optional<PerceptualTaskOutput> JobRun::perceptual_so_far() const {
    std::vector<const PerceptualTaskOutput*> parts;
    for (std::size_t task = 0; task < tasks_.size(); ++task) {
        if (tasks_[task].perceptual) {
            parts.push_back(&*tasks_[task].perceptual);
        } else if (plan_[task].perceptual()) {
            for (const auto& [pass_task, output] : pass_outputs_) {
                if (pass_task == task) {
                    parts.push_back(&output);
                }
            }
        }
    }
    if (parts.empty()) {
        return std::nullopt;
    }
    if (parts.size() == 1) {
        return *parts.front();
    }
    PerceptualTaskOutput combined;
    combined.source_crop = parts.front()->source_crop;
    combined.distorted_crop = parts.front()->distorted_crop;
    for (const PerceptualTaskOutput* part : parts) {
        combined.metrics.add_all(part->metrics);
        for (const auto& [key, reason] : part->failures) {
            set_failure(combined.failures, key, reason);
        }
        combined.compared_frame_count = std::max(combined.compared_frame_count, part->compared_frame_count);
    }
    return combined;
}

bool JobRun::task_calculates(const std::string& key) const {
    return std::any_of(plan_.begin(), plan_.end(), [&key](const MetricTask& task) {
        return contains(task.metric_keys, key) || contains(task.cpu_beside, key);
    });
}

// True if cached scores were computed with the same crops as this run's tasks (avoiding mixing different black-bar crops).
bool JobRun::saved_scores_fit() const {
    const auto fits = [this](const std::optional<CropBox>& source_crop, const std::optional<CropBox>& distorted_crop) {
        return cuts_as_saved(*job_.cached_result, job_.source_info, job_.distorted_info, source_crop, distorted_crop);
    };
    const std::optional<PerceptualTaskOutput> perceptual = perceptual_so_far();
    return (!perceptual || fits(perceptual->source_crop, perceptual->distorted_crop)) &&
           std::all_of(tasks_.begin(), tasks_.end(), [&fits](const TaskState& state) {
               return !state.result || fits(state.result->source_crop, state.result->distorted_crop);
           });
}

// Merges finished tasks, partial perceptual passes, and compatible cached scores into a single ComparisonResult.
std::optional<ComparisonResult> JobRun::merged() const {
    // Collect finished non-perceptual task results in plan order (the first serves as the base result).
    std::vector<const ComparisonResult*> parts;
    for (const TaskState& state : tasks_) {
        if (state.result) {
            parts.push_back(&*state.result);
        }
    }
    const ComparisonResult* ffmpeg = parts.empty() ? nullptr : parts.front();
    // Keep cached metrics only when their crops match this run.
    const bool cached = job_.cached_result && !job_.cached_metrics.empty() && saved_scores_fit();
    std::optional<ComparisonResult> result;
    if (ffmpeg != nullptr) {
        result = *ffmpeg;
    } else if (cached) {
        // Use the cached result as the base, refreshing VideoInfo fields with the current probe.
        result = *job_.cached_result;
        result->source_info.take_current_reading(job_.source_info);
        result->distorted_info.take_current_reading(job_.distorted_info);
    }
    for (std::size_t part = 1; part < parts.size(); ++part) {
        const ComparisonResult& other = *parts[part];
        result->metric_results.add_all(other.metric_results);
        // Preserve VMAF model metadata from whichever task actually computed each VMAF variant.
        if (other.has_metric("vmaf")) {
            result->model = other.model;
        }
        if (other.has_metric("vmaf_v1")) {
            result->model_v1 = other.model_v1;
            result->model_choice_v1 = other.model_choice_v1;
        }
        if (other.has_metric("vmaf_hdr")) {
            result->model_hdr = other.model_hdr;
            result->model_choice_hdr = other.model_choice_hdr;
        }
    }
    if (const std::optional<PerceptualTaskOutput> perceptual = perceptual_so_far()) {
        if (!result) {
            // Perceptual-only job: construct the base result from job metadata and perceptual crops/counts.
            result.emplace();
            result->source = job_.source_info.path;
            result->distorted = job_.result_distorted_path.value_or(job_.distorted_info.path);
            result->fps = job_.source_info.fps;
            result->source_crop = perceptual->source_crop;
            result->distorted_crop = perceptual->distorted_crop;
            result->source_info = job_.source_info;
            result->distorted_info = job_.distorted_info;
            // Record mid-stream size changes at the cropped resolution (size_changes.h).
            mark_size_changes(result->source_info, result->distorted_info);
            result->scale_direction = options_.scale_direction;
            result->scale_algorithm = options_.scale_algorithm;
            result->compared_frame_count = perceptual->compared_frame_count;
            result->leads = options_.pair_leads();
            if (options_.resample_test) {  // Match resample_test_on_gpu() synthetic path and metadata.
                result->distorted = job_.result_distorted_path.value_or(
                    synthetic_resample_distorted_path(job_.source_info.path, *options_.resample_test));
                result->resample_target = options_.resample_test;
                result->scale_algorithm = options_.resample_test->scaler;
            }
        }
        result->metric_results.add_all(perceptual->metrics);
    }
    if (result && cached) {
        // Backfill only metrics not computed in this run (new scores always take precedence).
        bool carried_vmaf = false;
        bool carried_v1 = false;
        bool carried_hdr = false;
        for (const std::string& key : job_.cached_metrics.keys()) {
            if (result->has_metric(key)) {
                continue;
            }
            result->metric_results.copy_from(job_.cached_metrics, key);
            carried_vmaf = carried_vmaf || key == "vmaf";
            carried_v1 = carried_v1 || key == "vmaf_v1";
            carried_hdr = carried_hdr || key == "vmaf_hdr";
        }
        // Retain cached VMAF model metadata when the corresponding VMAF metric came from cache.
        if (carried_vmaf && result->model.empty()) {
            result->model = job_.cached_result->model;
        }
        if (carried_v1 && !result->model_choice_v1) {
            result->model_v1 = job_.cached_result->model_v1;
            result->model_choice_v1 = job_.cached_result->model_choice_v1;
        }
        if (carried_hdr && !result->model_choice_hdr) {
            result->model_hdr = job_.cached_result->model_hdr;
            result->model_choice_hdr = job_.cached_result->model_choice_hdr;
        }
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
                return contains(task.metric_keys, metric.u) || contains(task.cpu_beside, metric.u);
            })) {
            set_failure(failed_metrics, key, "it needs its saved Y and its U and V scored on the same frames");
        }
    }
}

}  // namespace vml::job_parts
