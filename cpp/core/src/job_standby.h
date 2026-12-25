// Pure standby-task handoff helpers for JobRun: choosing which piggybacked tasks to
// peel off under low VRAM, transferring keys to standby passes, and collecting tasks
// ready to wake once the host pass finishes. Private to vml_core.
#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include "vml/task_plan.h"

namespace vml::job_parts {

// Returns the index of the standby task with the largest VRAM footprint that has not yet
// been split off from `host_task`, or std::nullopt if `host_task` fits `room_mb` or no
// eligible standby task remains.
std::optional<std::size_t> next_standby_to_drop(const std::vector<MetricTask>& plan, std::size_t host_task,
                                                int room_mb);

// Moves `keys` from `host_task` (metric_keys, vship_beside, structural_beside, gpu_planned)
// into `standby_task.metric_keys` and subtracts `standby_task.memory_beside_mb` from
// `host_task.gpu_cost.memory_mb`.
void transfer_keys_to_standby(std::vector<MetricTask>& plan, std::size_t host_task, std::size_t standby_task,
                              const std::vector<std::string>& keys);

// Promotes every standby task that received keys (clearing its `stands_by_for`) and
// returns the promoted task indices in plan order.
std::vector<std::size_t> promote_ready_standby(std::vector<MetricTask>& plan);

}  // namespace vml::job_parts
