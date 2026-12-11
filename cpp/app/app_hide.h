// A watch on the app being hidden (macOS's Cmd+H), which pauses Video
// Compare. Qt says nothing of it, neither a hide event nor an application
// state: AppKit does.
#pragma once

#include <functional>
#include <memory>

namespace vml::app {

// Calls `hidden`, on the window's thread, when the app is hidden; never
// where the system hides no apps (Windows, Linux). Ends with this object.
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
