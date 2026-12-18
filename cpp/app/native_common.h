// Shared helpers for Windows and macOS native playback (native_presentation*, native_device*).
#pragma once

#include <array>
#include <memory>
#include <mutex>

#include "native_device.h"
#include "native_frame.h"

namespace vml::app {

// Cached 3x4 YUV-to-RGB conversion matrix rows for `frame`'s matrix, range, and bit depth.
const std::array<float, 12>& rows_for(const NativeFrame& frame);

// Lazily created shared GPU playback device.
struct SharedDevice {
    std::mutex mutex;
    std::shared_ptr<NativeDevice> device;
};
SharedDevice& shared_device();

}  // namespace vml::app
