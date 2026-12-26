// Helpers shared between task_plan.cpp, planned_gpu_checks.cpp, and job_run.cpp.
// Private to vml_core.
#pragma once

#include <optional>
#include <set>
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
// The Vship versions that `metric_keys` need: none for SSIMULACRA2 and Butteraugli on the CPU.
std::set<VshipBuild> vship_builds_for(const VmafOptions& options, const std::vector<std::string>& metric_keys,
                                      const MetricBackends& metric_backends);

}  // namespace vml::job_parts
