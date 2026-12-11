// One video of a run and what to calculate for it (job_runner.h).
#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "vml/cvvdp.h"
#include "vml/device.h"
#include "vml/options.h"
#include "vml/results.h"
#include "vml/task_plan.h"
#include "vml/video.h"

namespace vml {

// One video to compare with its source, with what to calculate.
struct VmafJob {
    VideoInfo source_info;
    VideoInfo distorted_info;
    VmafOptions options;
    // Replaces the result's `distorted` path; none keeps distorted_info's.
    std::optional<std::filesystem::path> result_distorted_path;
    std::vector<std::string> metric_keys;  // the metrics asked for
    std::vector<MetricTask> tasks;         // which calculate them (plan_tasks)
    PerceptualBackends perceptual_backends;
    CvvdpSettings cvvdp;  // the display CVVDP models
    // The saved result, where the run keeps some of its scores, and those
    // scores (the Python app's cached_result and cached_metrics): they fill
    // in what the run does not calculate, and a new score replaces a saved
    // one. With every metric FFmpeg or the GPU's VMAF would calculate saved,
    // the saved result is the base.
    std::optional<ComparisonResult> cached_result;
    MetricResultSet cached_metrics;
    // The video's name in the log: its file's name without the extension
    // (the Python app's VmafJob.label).
    std::string label;
    // Whether its tasks share one decode of each video (plan_tasks's
    // share_decode), for a plan made anew (calculate_saved_scores_of_other_bars).
    bool share_decode = false;
    // The GPU answers its tasks were planned with (plan_tasks's `gpu`), for a plan made anew.
    GpuAnswers gpu_answers;
    // Whether VMAF's pass may score SSIMULACRA2 too (plan_tasks's share_vship), for a plan made anew.
    bool share_vship = false;
};

}  // namespace vml
