// Shared native presentation helpers.
#pragma once

#include <array>

#include "native_frame.h"

namespace vml::app {

// Precomputed 3x4 YUV-to-RGB conversion matrix rows for `frame`'s matrix, range, and bit depth.
const std::array<float, 12>& rows_for(const NativeFrame& frame);

}  // namespace vml::app
