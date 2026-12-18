// Queries the HDR capability of the display containing a top-level window and watches for display
// configuration changes (for Video Compare's display-aware preview). Windows delegates to
// platform::query_display_hdr; macOS queries NSScreen EDR headroom via AppKit (display_hdr_mac.mm).
#pragma once

#include <functional>
#include <memory>
#include <optional>

#include "vml/platform/system.h"

class QWidget;

namespace vml::app {

// Returns HDR info for `window`'s current display, or std::nullopt if unavailable (e.g. unshown
// or non-Cocoa offscreen test window on macOS).
std::optional<platform::DisplayHdrInfo> window_display_hdr(QWidget* window);

// Invokes `changed` on the main thread when display parameters or colour profiles change on macOS
// (no-op on Windows/Linux, where screen changes are tracked via Qt window events).
class DisplayWatch {
public:
    explicit DisplayWatch(std::function<void()> changed);
    ~DisplayWatch();
    DisplayWatch(const DisplayWatch&) = delete;
    DisplayWatch& operator=(const DisplayWatch&) = delete;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace vml::app
