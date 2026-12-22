// Shared internals for ffprobe.cpp, ffprobe_json.cpp, frame_counts.cpp, and raw_probe.cpp. Private to vml_core.
#pragma once

#include <nlohmann/json.hpp>

#include <chrono>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "vml/app_log.h"
#include "vml/cancel.h"
#include "vml/platform/system.h"
#include "vml/video.h"

namespace vml::ffprobe_parts {

std::optional<std::string> raw_metadata(const std::filesystem::path& path, const CancelToken& cancel);

std::optional<std::string> raw_start(const VideoInfo& info, const CancelToken& cancel);

struct RawFacts {
    double reported_rate = 0;
    long long packets = 0;
    std::string prefix;
};

std::optional<RawFacts> raw_facts(const VideoInfo& info, const std::string& rate, bool count,
                                  const CancelToken& cancel, long long end = 0, bool collect_prefix = false);

// Shared ffprobe logger.
inline const app_log::Logger logger("vml.ffprobe");

// Preserve JSON key order so first-match tag lookups match ffprobe's output order.
using Json = nlohmann::ordered_json;

inline std::string text(const std::filesystem::path& path) { return platform::path_text(path); }

// ffprobe_json.cpp helpers.
const Json* member(const Json& object, const char* key);
std::string string_member(const Json& object, const char* key, const std::string& fallback = "");
int integer_member(const Json& object, const char* key);
const Json* video_of(const Json& streams);
double parse_frame_rate(const std::string& rate);

// Runs ffprobe with timeout and cancellation (ffprobe.cpp). Throws ProbeError or Cancelled.
std::string run_ffprobe(const std::vector<std::string>& command, const std::filesystem::path& path,
                        std::chrono::seconds limit, const CancelToken& cancel);

}  // namespace vml::ffprobe_parts
