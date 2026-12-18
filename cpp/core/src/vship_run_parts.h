// Internal helpers shared by vship_run.cpp (VshipTask), vship_pass.cpp (VshipPass),
// vship_frames.h, vship_lanes.h, vship_pass_parts.h, and perceptual_routing.cpp.
// Private to vml_core.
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

// Shared logger for all vship_run translation units.
inline const app_log::Logger logger("vml.perceptual_vship");

// Per-pass configuration: metrics, target GPU, crops, hardware decode plan, and Vship build.
struct PassPlan {
    std::vector<std::string> keys;
    VshipDevice device;
    std::optional<CropBox> source_crop;
    std::optional<CropBox> distorted_crop;
    HardwareDecoding decoding;
    VshipBuild build = VshipBuild::fast;
};

// vship_run.cpp: paired frame count (pair_frames) and per-device resolution refusals (size_refusals).
long long pair_frames(const VmafOptions& options, const VideoInfo& source, const VideoInfo& distorted);
PerceptualFailures size_refusals(const PerceptualRequest& request, const std::vector<std::string>& keys,
                                 const VshipDevice& device, const std::optional<CropBox>& source_crop,
                                 const std::optional<CropBox>& distorted_crop);

// vship_pass.cpp: executes one Vship pass (in an isolated child process when configured).
PerceptualTaskOutput run_vship_pass(const PerceptualRequest& request, const PassPlan& plan,
                                    const ProgressCallback& on_progress, const StatusCallback& on_status,
                                    const CancelToken& cancel);

// vship_run.cpp: executes a task's Vship metrics across one or more passes (`make_pass` is injectable for tests).
using PassMaker = std::function<PerceptualTaskOutput(const PerceptualRequest& request, const PassPlan& plan,
                                                     const ProgressCallback& on_progress,
                                                     const StatusCallback& on_status, const CancelToken& cancel)>;
PerceptualTaskOutput run_vship_task(const PerceptualRequest& request, const std::vector<std::string>& keys,
                                    const VshipDevice& device, const CropPair& crops, bool together,
                                    const PerceptualHooks& hooks, const CancelToken& cancel, VshipBuild build,
                                    const PassMaker& make_pass = run_vship_pass);

}  // namespace vml::vship_parts
