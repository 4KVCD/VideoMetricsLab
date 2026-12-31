#pragma once

#include "native_playback_parts.h"

class QWidget;
struct AVHWDeviceContext;

namespace vml::app {

// An HDR child surface must never change the encoding of Qt's SDR window.
class VulkanOutput {
public:
    virtual ~VulkanOutput() = default;
    static std::unique_ptr<VulkanOutput> open(QWidget& host, AVHWDeviceContext* device, bool hdr);
    virtual bool show(const NativeFramePtr&, const NativeOutput::Placement&, bool source_hdr, bool hlg) = 0;
    virtual void hide() = 0;
    virtual bool device_lost() const = 0;
    enum class Input { upload, dma, cuda, vulkan };
    virtual Input input() const = 0;
};

}  // namespace vml::app
