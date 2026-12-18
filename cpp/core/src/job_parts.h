// Internal helpers shared across the job_runner implementation files.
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

// Maps an implicitly computed plane key (e.g. VMAF U/V) to its parent metric key unless explicitly requested.
inline std::string name_as_asked(const std::string& key, const std::vector<std::string>& asked) {
    const MetricDefinition* metric = find_metric(key);
    return metric != nullptr && metric->is_plane() && !contains(asked, key) ? std::string(metric->plane_of) : key;
}

// Maps `keys` through name_as_asked(), deduplicating while preserving order.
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
