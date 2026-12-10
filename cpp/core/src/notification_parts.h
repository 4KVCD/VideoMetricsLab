// What notification_message.cpp shares with notification_services.cpp. Private to
// vml_core.
#pragma once

#include <optional>
#include <string_view>

#include "vml/stats.h"

namespace vml::notification_parts {

// notification_message.cpp: the statistic a field's suffix (notification_statistics)
// names; nothing where there are no scores, or for another name.
std::optional<double> statistic(const ScoreStats& stats, std::string_view name);

}  // namespace vml::notification_parts
