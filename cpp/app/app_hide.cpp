// app_hide.h on Windows and Linux, which hide no apps: no watch.
#include "app_hide.h"

namespace vml::app {

struct AppHideWatch::Impl {};

AppHideWatch::AppHideWatch(std::function<void()> /*hidden*/) {}

AppHideWatch::~AppHideWatch() = default;

}  // namespace vml::app
