// Helpers shared between task_plan.cpp, planned_gpu_checks.cpp, and job_run.cpp.
// Private to vml_core.
#pragma once

#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "vml/device.h"
#include "vml/options.h"
#include "vml/video.h"

namespace vml::job_parts {

// Returns the comparison dimensions when known before the run (no crop or manual crop).
std::optional<std::pair<int, int>> planned_size(const VideoInfo& source, const VideoInfo& test,
                                                const VmafOptions& options);
// Returns true if `metric_keys` includes SSIMULACRA2 or Butteraugli configured for GPU.
bool perceptual_on_vship(const std::vector<std::string>& metric_keys, const PerceptualBackends& perceptual_backends);

}  // namespace vml::job_parts
