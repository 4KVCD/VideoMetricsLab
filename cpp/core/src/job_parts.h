// What the files of job_runner.h share: task_plan.cpp, planned_gpu_checks.cpp,
// yuv_scores.cpp, job_run.cpp, job_result.cpp, task_snapshot.cpp and job_runner.cpp.
// Private to vml_core: in a namespace of its own, so that no name here meets another
// file's own helper of the same name.
#pragma once

#include <algorithm>
#include <string>
#include <string_view>
#include <vector>

#include "vml/app_log.h"
#include "vml/metrics.h"

namespace vml::job_parts {

inline bool contains(const std::vector<std::string>& keys, std::string_view key) {
    return std::find(keys.begin(), keys.end(), key) != keys.end();
}

// `key` as the video's metrics (`asked`) name it: a plane not asked for
// itself, which plan_tasks calculates with its metric, by its metric (VMAF
// YUV for its U and V).
inline std::string name_as_asked(const std::string& key, const std::vector<std::string>& asked) {
    const MetricDefinition* metric = find_metric(key);
    return metric != nullptr && metric->is_plane() && !contains(asked, key) ? std::string(metric->plane_of) : key;
}

// A task's `keys` as the video's metrics (`asked`) name them (name_as_asked),
// each once.
inline std::vector<std::string> as_asked(const std::vector<std::string>& keys, const std::vector<std::string>& asked) {
    std::vector<std::string> named;
    for (const std::string& key : keys) {
        const std::string name = name_as_asked(key, asked);
        if (!contains(named, name)) {
            named.push_back(name);
        }
    }
    return named;
}

inline const app_log::Logger logger("vml.job_runner");

}  // namespace vml::job_parts
