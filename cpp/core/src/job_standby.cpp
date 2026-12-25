#include "job_standby.h"

#include <algorithm>
#include <ranges>

#include "vml/append.h"

namespace vml::job_parts {

std::optional<std::size_t> next_standby_to_drop(const std::vector<MetricTask>& plan, std::size_t host_task,
                                                int room_mb) {
    if (!plan[host_task].hosts_side_scorers || plan[host_task].gpu_cost.memory_mb <= room_mb) {
        return std::nullopt;
    }
    const auto beside_mb = [](const MetricTask& other) {
        return other.stands_by() && other.metric_keys.empty() ? other.memory_beside_mb : -1;
    };
    const auto most = std::ranges::max_element(plan, {}, beside_mb);
    if (most == plan.end() || beside_mb(*most) < 0) {
        return std::nullopt;
    }
    return static_cast<std::size_t>(most - plan.begin());
}

void transfer_keys_to_standby(std::vector<MetricTask>& plan, std::size_t host_task, std::size_t standby_task,
                              const std::vector<std::string>& keys) {
    MetricTask& host = plan[host_task];
    for (std::vector<std::string>* from :
         {&host.metric_keys, &host.vship_beside, &host.structural_beside, &host.gpu_planned}) {
        std::erase_if(*from, [&keys](const std::string& key) {
            return std::ranges::find(keys, key) != keys.end();
        });
    }
    host.gpu_cost.memory_mb -= plan[standby_task].memory_beside_mb;
    append(plan[standby_task].metric_keys, keys);
}

std::vector<std::size_t> promote_ready_standby(std::vector<MetricTask>& plan) {
    std::vector<std::size_t> promoted;
    for (std::size_t task = 0; task < plan.size(); ++task) {
        if (plan[task].stands_by() && !plan[task].metric_keys.empty()) {
            plan[task].stands_by_for.clear();
            promoted.push_back(task);
        }
    }
    return promoted;
}

}  // namespace vml::job_parts
