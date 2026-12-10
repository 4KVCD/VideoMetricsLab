#include "job_result.h"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "job_parts.h"
#include "job_run.h"
#include "vml/ffmpeg_run.h"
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

// Whether a run cutting `source_crop` and `distorted_crop` from `source` and
// `distorted` scores the picture `saved` was scored on: the same boxes, or
// none and a box of the whole frame, which every route cuts as none.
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

// A task's result with each metric on the frames the video's request covers
// (the Python app's as_requested). FFmpeg's metrics cover every
// n_subsample-th frame when libvmaf calculates any of them, and XPSNR alone
// covers every frame. XPSNR in one FFmpeg run with libvmaf's metrics is
// reported for the frames libvmaf's log has. Scored apart from them, beside
// VMAF on the GPU, it comes back for every frame, and kept that way it would
// fall off the shared frames, out of the table and the CSV.
void conform(ComparisonResult& result, const VmafJob& job) {
    const bool libvmaf = std::any_of(job.metric_keys.begin(), job.metric_keys.end(), [](const std::string& key) {
        return key != "xpsnr" && metric_definition(key).ffmpeg_binding;
    });
    const int step = libvmaf ? job.options.n_subsample : 1;
    if (step <= 1) {
        return;
    }
    MetricResultSet conformed;
    for (const std::string& key : result.metric_results.keys()) {
        if (const FrameMetricResult* frame = result.metric_results.frame(key)) {
            conformed.add(sampled_every(*frame, step));
        } else {
            conformed.add(*result.metric_results.sequence(key));
        }
    }
    result.metric_results = std::move(conformed);
}

// The scores of SSIMULACRA2, Butteraugli and CVVDP so far: the output of each
// of Vship's tasks (or, until one has it, of its finished passes), with that
// of the CPU's perceptual task. Nothing until one has scores.
std::optional<PerceptualTaskOutput> JobRun::perceptual_so_far() const {
    std::vector<const PerceptualTaskOutput*> parts;
    for (std::size_t task = 0; task < tasks_.size(); ++task) {
        if (tasks_[task].perceptual) {
            parts.push_back(&*tasks_[task].perceptual);
        } else if (plan_[task].kind == TaskKind::perceptual) {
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

// The video's result from its finished tasks (the Python app's
// JobRun._merged): FFmpeg's, with VMAF, NEG and VMAF v1 from the GPU's task
// beside it, and the perceptual metrics so far. Nothing until a task, or a
// pass of Vship's, has finished.
bool JobRun::task_calculates(const std::string& key) const {
    return std::any_of(plan_.begin(), plan_.end(), [&key](const MetricTask& task) {
        return contains(task.metric_keys, key) || contains(task.cpu_beside, key);
    });
}

// Whether the saved scores are of the picture this run scored. The black-bar
// detection can find another box than the one they were made with (v2.4's
// replaced FFmpeg's cropdetect, or a black-bar rule changed since they were
// saved): together they would mix scores of different pictures without a word.
// calculate_saved_scores_of_other_bars has such scores calculated before the
// run where it can tell.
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

std::optional<ComparisonResult> JobRun::merged() const {
    // The tasks' results in the plan's order: the base is the first (FFmpeg's, with the CPU-only metrics, where
    // it has one: plan_tasks), and the others' scores are added to it.
    std::vector<const ComparisonResult*> parts;
    for (const TaskState& state : tasks_) {
        if (state.result) {
            parts.push_back(&*state.result);
        }
    }
    const ComparisonResult* ffmpeg = parts.empty() ? nullptr : parts.front();
    // The saved scores the run keeps, if it keeps any.
    const bool cached = job_.cached_result && !job_.cached_metrics.empty() && saved_scores_fit();
    std::optional<ComparisonResult> result;
    if (ffmpeg != nullptr) {
        result = *ffmpeg;
    } else if (cached) {
        // FFmpeg's metrics are all saved: the saved result is the base, with
        // its crops and frame count, but the videos as this run reads and
        // scores them (saved scores keep fewer details, and one saved before
        // the film grain was known has none: its scores would be saved under
        // another identity).
        result = *job_.cached_result;
        result->source_info.take_current_reading(job_.source_info);
        result->distorted_info.take_current_reading(job_.distorted_info);
    }
    for (std::size_t part = 1; part < parts.size(); ++part) {
        const ComparisonResult& other = *parts[part];
        result->metric_results.add_all(other.metric_results);
        // Each VMAF's model comes from the task that calculated it: VMAF with
        // a custom model file is FFmpeg's.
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
            // Only perceptual metrics: the result is made from the job, with
            // the perceptual task's crops and frame count.
            result.emplace();
            result->source = job_.source_info.path;
            result->distorted = job_.result_distorted_path.value_or(job_.distorted_info.path);
            result->fps = job_.source_info.fps;
            result->source_crop = perceptual->source_crop;
            result->distorted_crop = perceptual->distorted_crop;
            result->source_info = job_.source_info;
            result->distorted_info = job_.distorted_info;
            // As the task scored them: a video whose size changes at the size
            // its crop is in (size_changes.h).
            mark_size_changes(result->source_info, result->distorted_info);
            result->scale_direction = options_.scale_direction;
            result->scale_algorithm = options_.scale_algorithm;
            result->compared_frame_count = perceptual->compared_frame_count;
            if (!options_.resample_test) {
                result->source_lead_frames = std::max(0LL, options_.source_lead_frames);
                result->test_lead_frames = std::max(0LL, options_.test_lead_frames);
            }
            if (options_.resample_test) {  // as resample_test_on_gpu's, named by the job where it is
                result->distorted = job_.result_distorted_path.value_or(
                    synthetic_resample_distorted_path(job_.source_info.path, *options_.resample_test));
                result->resample_target = options_.resample_test;
                result->scale_algorithm = options_.resample_test->scaler;
            }
        }
        result->metric_results.add_all(perceptual->metrics);
    }
    if (result && cached) {
        // Saved metrics fill in only what this run did not calculate: a new
        // score always replaces the saved one.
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
        // A saved VMAF keeps its model when the run calculated no VMAF (only
        // NEG, say, or only PSNR, its result the base).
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

}  // namespace vml::job_parts
