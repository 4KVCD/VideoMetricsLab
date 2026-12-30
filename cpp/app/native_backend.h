// Construction and preloading of the system player. Only builds with a
// native backend need to link FFmpeg and the device implementations.
#pragma once

#include <QFuture>

#include "native_pool.h"

namespace vml::app::native_backend {

NativePool::Parts default_parts(const PreviewColorSettings& colors);
std::optional<QString> unavailable();
// Share one background load across requests. Offscreen never loads a device.
QFuture<void> load();
bool loaded();
// Returns false while the device is still loading.
bool unload();

}  // namespace vml::app::native_backend
