// No-op AppHideWatch implementation for Windows and Linux (no OS-level app hiding).
#include "app_hide.h"

namespace vml::app {

struct AppHideWatch::Impl {};

AppHideWatch::AppHideWatch(std::function<void()> /*hidden*/) {}

AppHideWatch::~AppHideWatch() = default;

}  // namespace vml::app
