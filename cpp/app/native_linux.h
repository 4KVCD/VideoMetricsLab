#pragma once

#include "ffmpeg_handles.h"

namespace vml::app {

// Retain the decoder frame through redraws. The direct CUDA route leases
// one of the decoder's extra hardware frames until the last reference dies.
struct NativeSurface {
    OwnedFrame planes;
};

}  // namespace vml::app
