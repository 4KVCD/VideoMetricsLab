// Normalization of FFmpeg and ffprobe log output to strip per-run nondeterminism.
#pragma once

#include <string>
#include <string_view>

namespace vml {

// Strips pointer addresses from FFmpeg log context tags
// (e.g., "[data @ 00000272b96cd040] " -> "[data] ").
std::string without_log_addresses(std::string_view line);

// Normalizes FFmpeg/ffprobe output for deterministic reporting: strips context
// addresses, trailing progress lines ("frame=... speed=..."), and per-process
// random pipe IDs (platform::without_pipe_ids).
std::string repeatable_ffmpeg_text(std::string_view text);

}  // namespace vml
