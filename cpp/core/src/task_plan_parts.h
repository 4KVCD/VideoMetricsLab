// What task_plan.cpp shares with planned_gpu_checks.cpp and job_run.cpp. Private to
// vml_core.
#pragma once

#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "vml/device.h"
#include "vml/options.h"
#include "vml/video.h"

namespace vml::job_parts {

// The size frames are compared at, where it is known before the run.
std::optional<std::pair<int, int>> planned_size(const VideoInfo& source, const VideoInfo& test,
                                                const VmafOptions& options);
// Whether `metric_keys` has SSIMULACRA2 or Butteraugli set to the GPU.
bool perceptual_on_vship(const std::vector<std::string>& metric_keys, const PerceptualBackends& perceptual_backends);

}  // namespace vml::job_parts
