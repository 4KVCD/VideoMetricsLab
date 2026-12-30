// Playback's media readers and converters can start without a display device.
#pragma once

#include <optional>
#include <string>

namespace vml::app {

// Check the bundled libraries once, before any FFmpeg call. Return the
// reason to use external tools if native playback is unavailable.
std::optional<std::string> load_ffmpeg_libraries();

}  // namespace vml::app
