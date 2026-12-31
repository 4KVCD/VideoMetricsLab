#pragma once

#include "native_playback_parts.h"

class QWidget;

namespace vml::app {

// An HDR child surface must never change the encoding of Qt's SDR window.
class HdrOutput {
public:
    virtual ~HdrOutput() = default;
    static std::unique_ptr<HdrOutput> open(QWidget& host);
    virtual bool show(const NativeFramePtr&, const NativeOutput::Placement&, bool hlg) = 0;
    virtual void hide() = 0;
};

}  // namespace vml::app
