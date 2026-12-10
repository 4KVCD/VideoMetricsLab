// What the files of ffprobe.h share: ffprobe.cpp, which runs ffprobe and reads a
// video's details, ffprobe_json.cpp, which reads them in its JSON, frame_counts.cpp
// and raw_probe.cpp. Private to vml_core: in a namespace of its own, so that no
// name here meets another file's own helper of the same name.
#pragma once

#include <nlohmann/json.hpp>

#include <chrono>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "vml/app_log.h"
#include "vml/cancel.h"
#include "vml/platform/system.h"

namespace vml::ffprobe_parts {

// The log of all its files (its name a constant: no state).
inline const app_log::Logger logger("vml.ffprobe");

// Keys in the order ffprobe wrote them, as Python's dicts keep them: a tag
// is found by the first key that matches.
using Json = nlohmann::ordered_json;

inline std::string text(const std::filesystem::path& path) { return platform::path_text(path); }

// ffprobe_json.cpp: an object's member, nullptr without one (member), and its
// text (string_member); a whole number in it (integer_member); the video among
// ffprobe's streams (video_of); a rate written as ffprobe writes it
// (parse_frame_rate).
const Json* member(const Json& object, const char* key);
std::string string_member(const Json& object, const char* key, const std::string& fallback = "");
int integer_member(const Json& object, const char* key);
const Json* video_of(const Json& streams);
double parse_frame_rate(const std::string& rate);

// ffprobe.cpp: ffprobe's output for `command` (ffprobe reading `path`), within
// `limit`. Throws ProbeError, with why, when it cannot be had, and Cancelled.
std::string run_ffprobe(const std::vector<std::string>& command, const std::filesystem::path& path,
                        std::chrono::seconds limit, const CancelToken& cancel);

}  // namespace vml::ffprobe_parts
