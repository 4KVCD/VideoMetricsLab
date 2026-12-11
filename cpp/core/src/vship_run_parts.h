// What the files of vship_run (vship_run.h) share: vship_run.cpp, a task's
// Vship metrics in one pass or several (VshipTask); vship_pass.cpp, one
// pass over a pair of videos (VshipPass, with vship_frames.h,
// vship_lanes.h and vship_pass_parts.h); perceptual_routing.cpp, where each metric of a task is
// calculated (MetricRouting). Private to vml_core: in a namespace of its
// own, so that no name here meets another file's own helper of the same
// name.
#pragma once

#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "vml/app_log.h"
#include "vml/cancel.h"
#include "vml/hardware_decoding.h"
#include "vml/options.h"
#include "vml/perceptual.h"
#include "vml/video.h"
#include "vml/vship.h"
#include "vml/vship_run.h"

namespace vml::vship_parts {

// The Vship runs' log, one for all the files of vship_run (its name a constant: no state).
inline const app_log::Logger logger("vml.perceptual_vship");

// What a pass is given, beside the request: its metrics, the GPU, the
// black-bar crops, each video's decoder, and whether it runs on stock Vship
// 5.1.2 (the fallback after Vship-fast failed) rather than Vship-fast.
struct PassPlan {
    std::vector<std::string> keys;
    VshipDevice device;
    std::optional<CropBox> source_crop;
    std::optional<CropBox> distorted_crop;
    HardwareDecoding decoding;
    VshipBuild build = VshipBuild::fast;
};

// vship_run.cpp: where the pairs end in the reference's frames
// (pair_frames); the metrics of `keys` a device does not calculate at the
// size the videos are compared at (size_refusals).
long long pair_frames(const VmafOptions& options, const VideoInfo& source, const VideoInfo& distorted);
PerceptualFailures size_refusals(const PerceptualRequest& request, const std::vector<std::string>& keys,
                                 const VshipDevice& device, const std::optional<CropBox>& source_crop,
                                 const std::optional<CropBox>& distorted_crop);

// vship_pass.cpp: one pass, in a process of its own where a program to run
// it is set (run_vship_pass).
PerceptualTaskOutput run_vship_pass(const PerceptualRequest& request, const PassPlan& plan,
                                    const ProgressCallback& on_progress, const StatusCallback& on_status,
                                    const CancelToken& cancel);

// vship_run.cpp: the metrics `keys` of one task on Vship's `build`, in one pass or several, each made by `make_pass`: a
// stand-in in the tests.
using PassMaker = std::function<PerceptualTaskOutput(const PerceptualRequest& request, const PassPlan& plan,
                                                     const ProgressCallback& on_progress,
                                                     const StatusCallback& on_status, const CancelToken& cancel)>;
PerceptualTaskOutput run_vship_task(const PerceptualRequest& request, const std::vector<std::string>& keys,
                                    const VshipDevice& device, const CropPair& crops, bool together,
                                    const PerceptualHooks& hooks, const CancelToken& cancel, VshipBuild build,
                                    const PassMaker& make_pass = run_vship_pass);

}  // namespace vml::vship_parts
