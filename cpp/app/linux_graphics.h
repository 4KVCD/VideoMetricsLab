#pragma once

#include <QFile>
#include <QtGlobal>

#include "vml/gpu_choice.h"

namespace vml::app {

// WSLg can expose NVIDIA decoding while Mesa silently renders with
// llvmpipe. Leave ordinary Linux desktops and explicit Mesa choices alone.
// Call before Qt creates a display connection or any child is launched.
inline void prepare_linux_graphics() {
    if (!qEnvironmentVariableIsSet("WSL_DISTRO_NAME") || !QFile::exists("/dev/dxg") ||
        !QFile::exists("/usr/lib/wsl/lib/libd3d12.so") ||
        !QFile::exists(VML_MESA_D3D12_DRIVER) ||
        qEnvironmentVariableIsSet("GALLIUM_DRIVER") || qEnvironmentVariableIsSet("LIBGL_ALWAYS_SOFTWARE") ||
        qEnvironmentVariableIsSet("MESA_LOADER_DRIVER_OVERRIDE")) return;
    qputenv("GALLIUM_DRIVER", "d3d12");
    if (!qEnvironmentVariableIsSet("MESA_D3D12_DEFAULT_ADAPTER_NAME")) {
        if (const auto gpu = chosen_gpu()) {
            qputenv("MESA_D3D12_DEFAULT_ADAPTER_NAME", QByteArray::fromStdString(*gpu));
        } else if (QFile::exists("/usr/lib/wsl/lib/libnvcuvid.so.1")) {
            qputenv("MESA_D3D12_DEFAULT_ADAPTER_NAME", "NVIDIA");
        }
    }
}

}  // namespace vml::app
