#pragma once

#include <array>
#include <optional>
#include <cstdint>

#include "ffmpeg_handles.h"

namespace vml::app {

// Each layer addresses one independently importable plane. The referenced
// descriptors belong to the mapped AVFrame, including for a shared object.
struct DmaPlane {
    int fd;
    int width, height;
    int pitch, offset;
    uint32_t format;
    uint64_t modifier;
    size_t size;
};

struct DmaPicture {
    OwnedFrame mapping;
    std::array<DmaPlane, 2> planes{};
};

std::optional<DmaPicture> map_va_picture(const AVFrame& source, bool deep);

}  // namespace vml::app
