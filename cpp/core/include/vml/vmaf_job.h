// Job descriptor for comparing one distorted video against its reference (job_runner.h).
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

// Complete specification for scoring one test video against its reference.
struct VmafJob {
    VideoInfo source_info;
    VideoInfo distorted_info;
    VmafOptions options;
    // Optional override for ComparisonResult::distorted (uses distorted_info.path if unset).
    std::optional<std::filesystem::path> result_distorted_path;
    std::vector<std::string> metric_keys;  // requested metric keys
    std::vector<MetricTask> tasks;         // planned execution tasks (plan_tasks())
    PerceptualBackends perceptual_backends;
    CvvdpSettings cvvdp;  // display configuration for CVVDP
    // Optional cached result and scores to reuse; newly computed scores overwrite
    // cached ones, and cached_result serves as the base when all FFmpeg/GPU VMAF metrics are cached.
    std::optional<ComparisonResult> cached_result;
    MetricResultSet cached_metrics;
    // Display label for logging (filename stem).
    std::string label;
    // Planning inputs preserved in case tasks must be re-planned (e.g. black-bar mismatch).
    bool share_decode = false;
    GpuAnswers gpu_answers;
    bool share_vship = false;
};

}  // namespace vml
