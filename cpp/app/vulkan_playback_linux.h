#pragma once
#include <libplacebo/vulkan.h>
#include "ffmpeg_handles.h"
extern "C" {
#include <libavutil/hwcontext_vulkan.h>
}

namespace vml::app {
AVHWDeviceContext* picture_device(const AVFrame&);
AVBufferRef* picture_device_ref(const AVFrame&);
VkInstance playback_instance(AVHWDeviceContext&, bool hdr);
pl_vulkan share_vulkan(AVHWDeviceContext&, VkSurfaceKHR);
bool planar_vulkan(const AVFrame&);

// Scope the FFmpeg frame lock and the two timeline transitions to a render.
class VulkanPlanes {
public:
    VulkanPlanes() = default;
    VulkanPlanes(const VulkanPlanes&) = delete;
    VulkanPlanes& operator=(const VulkanPlanes&) = delete;
    ~VulkanPlanes();
    bool acquire(pl_vulkan, const AVFrame&);
    bool finish();
    pl_tex planes[3]{};
private:
    pl_gpu gpu_ = nullptr;
    AVHWFramesContext* frames_ = nullptr;
    AVVkFrame* picture_ = nullptr;
};
OwnedFrame download_picture(const AVFrame&, bool ten_bit);
}  // namespace vml::app
