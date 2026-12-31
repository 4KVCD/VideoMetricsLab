#pragma once

#include "native_dav1d.h"
#include "vml/video.h"

struct AVStream;

namespace vml::app {
std::unique_ptr<SoftwareVideo> vulkan_video(const VideoInfo& info, const AVStream& stream);
}  // namespace vml::app
