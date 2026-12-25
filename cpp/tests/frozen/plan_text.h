// A video's planned tasks (plan_tasks) as one line, for the frozen answers: every fact of each task that says where
// and beside what its metrics are scored.
#pragma once

#include <string>
#include <string_view>
#include <vector>

#include "vml/job_runner.h"

namespace vml::frozen {

inline std::string joined(const std::vector<std::string>& words) {
    std::string text;
    for (const std::string& word : words) {
        text += (text.empty() ? "" : " ") + word;
    }
    return text;
}

inline std::string task_text(const MetricTask& task) {
    std::string text = std::string(task_kind_text(task.kind)) + (task.engine_lane ? " on the engine: " : ": ");
    text += joined(task.metric_keys);
    const auto add_list = [&text](std::string_view name, const std::vector<std::string>& words) {
        if (!words.empty()) {
            text += "; " + std::string(name) + ": " + joined(words);
        }
    };
    add_list("beside", task.beside_vmaf);
    add_list("planned for the GPU", task.gpu_planned);
    std::vector<std::string> noted;
    for (const FallbackNote& note : task.fallbacks) {
        noted.push_back(note.text + "\xE2\x80\xA6");
    }
    add_list("noted", noted);
    text += task.vmaf_on_cpu ? "; VMAF on the CPU" : "";
    text += task.heavy_cpu ? "; heavy" : "";
    return text;
}

inline std::string plan_text(const std::vector<MetricTask>& tasks) {
    std::string text;
    for (const MetricTask& task : tasks) {
        text += (text.empty() ? "" : " | ") + task_text(task);
    }
    return text.empty() ? "nothing" : text;
}

}  // namespace vml::frozen
