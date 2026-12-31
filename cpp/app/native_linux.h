#pragma once

#include "ffmpeg_handles.h"

namespace vml::app {

// A reference keeps the software decoder or transfer buffer alive through
// redraws. Decoder-owned GPU slots are returned before the frame is queued.
struct NativeSurface {
    OwnedFrame planes;
};

}  // namespace vml::app
