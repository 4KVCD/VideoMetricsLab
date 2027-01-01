#pragma once

#include <QFile>
#include <QtGlobal>

#include "vml/gpu_choice.h"

namespace vml::app {

// An Intel D3D12 presentation on WSLg ended in device removal (141).
// Never let Mesa default to that adapter when NVIDIA is unavailable.
inline QByteArray wsl_display_adapter(QByteArray requested, bool nvidia_available) {
    if (requested.isEmpty() && nvidia_available) return "NVIDIA";
    const auto lower = requested.toLower();
    if (lower.contains("intel") || requested.contains(" #")) return {};
    if (lower.contains("nvidia") || lower.contains("geforce") || lower.contains("radeon") ||
        lower.contains("amd ")) return requested;
    return {};
}

#ifdef VML_MESA_D3D12_DRIVER
// WSLg can expose NVIDIA decoding while Mesa silently renders with
// llvmpipe. Leave ordinary Linux desktops and explicit Mesa choices alone.
// Call before Qt creates a display connection or any child is launched.
inline void prepare_linux_graphics() {
    if (!qEnvironmentVariableIsSet("WSL_DISTRO_NAME") || !QFile::exists("/dev/dxg") ||
        !QFile::exists("/usr/lib/wsl/lib/libd3d12.so") ||
        !QFile::exists(VML_MESA_D3D12_DRIVER) ||
        qEnvironmentVariableIsSet("GALLIUM_DRIVER") || qEnvironmentVariableIsSet("LIBGL_ALWAYS_SOFTWARE") ||
        qEnvironmentVariableIsSet("MESA_LOADER_DRIVER_OVERRIDE")) return;
    const auto selected = chosen_gpu();
    const auto requested = qEnvironmentVariableIsSet("MESA_D3D12_DEFAULT_ADAPTER_NAME")
                               ? qgetenv("MESA_D3D12_DEFAULT_ADAPTER_NAME")
                               : QByteArray::fromStdString(selected.value_or(""));
    const auto adapter = wsl_display_adapter(requested, QFile::exists("/usr/lib/wsl/lib/libnvcuvid.so.1"));
    if (adapter.isEmpty()) {
        qputenv("LIBGL_ALWAYS_SOFTWARE", "1");
        qputenv("GALLIUM_DRIVER", "llvmpipe");
        return;
    }
    qputenv("MESA_D3D12_DEFAULT_ADAPTER_NAME", adapter);
    qputenv("GALLIUM_DRIVER", "d3d12");
}
#endif

}  // namespace vml::app
