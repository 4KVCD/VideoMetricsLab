// Shared helpers for Windows and macOS native playback (native_presentation*, native_device*).
#pragma once

#include <array>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

#include "native_device.h"
#include "native_frame.h"

namespace vml::app {

// Cached 3x4 YUV-to-RGB conversion matrix rows for `frame`'s matrix, range, and bit depth.
const std::array<float, 12>& rows_for(const NativeFrame& frame);

// The system's part of load_ffmpeg_libraries(): makes the libraries in `folder` callable, or says why it cannot.
std::optional<std::string> load_bundled_ffmpeg(const std::filesystem::path& folder);

// Lazily created shared GPU playback device.
struct SharedDevice {
    std::mutex mutex;
    std::shared_ptr<NativeDevice> device;
};
SharedDevice& shared_device();

}  // namespace vml::app
