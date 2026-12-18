// Observes macOS application hide (Cmd+H) via AppKit to pause Video Compare.
// Qt does not emit a hide event or application state change for Cmd+H.
#pragma once

#include <functional>
#include <memory>

namespace vml::app {

// Invokes `hidden` on the main thread when the app is hidden (no-op on Windows/Linux).
// Unregisters automatically on destruction.
class AppHideWatch {
public:
    explicit AppHideWatch(std::function<void()> hidden);
    ~AppHideWatch();
    AppHideWatch(const AppHideWatch&) = delete;
    AppHideWatch& operator=(const AppHideWatch&) = delete;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace vml::app
