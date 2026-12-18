// Duration (H:MM:SS) and ISO 8601 UTC timestamp formatting.
#pragma once

#include <chrono>
#include <string>

namespace vml {

// Formats `seconds` as H:MM:SS (or H:MM:SS.sss with `decimals`, rounding before
// splitting so 59.96 s becomes "0:01:00.0"; truncates when decimals == 0).
std::string format_hms(double seconds, int decimals = 0);

// Formats `time` as ISO 8601 UTC to whole seconds (e.g. "2026-11-14T20:28:02Z").
std::string utc_text(std::chrono::system_clock::time_point time);

}  // namespace vml
