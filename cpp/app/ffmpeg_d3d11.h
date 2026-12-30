// FFmpeg's D3D11 device context is used only when creating the Windows device.
#pragma once

#include <d3d11.h>  // Include C++ declarations before FFmpeg's C interface.

#include "ffmpeg_api.h"

extern "C" {
#include <libavutil/hwcontext_d3d11va.h>  // IWYU pragma: export
}
