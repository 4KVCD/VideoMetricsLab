// Internal helpers shared between notification_message.cpp and notification_services.cpp (private to vml_core).
#pragma once

#include <optional>
#include <string_view>

#include "vml/stats.h"

namespace vml::notification_parts {

// Returns the named statistic from `stats` (matching notification_statistics()), or nullopt if empty/unknown.
std::optional<double> statistic(const ScoreStats& stats, std::string_view name);

}  // namespace vml::notification_parts
