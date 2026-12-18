// Umbrella header for bundled FFmpeg libraries used by Video Compare's native playback
// (vendored into native/ffmpeg by scripts/build_ffmpeg_decoders*.ps1/.sh).
// On Windows: D3D11VA + WASAPI; on macOS: VideoToolbox + CoreAudio.
#pragma once

// App code includes FFmpeg only through this header so clang-tidy's include-cleaner treats it as
// the canonical provider.
// IWYU pragma: begin_exports
#ifdef _WIN32
// Include C++ D3D11 header before extern "C" because libavutil/hwcontext_d3d11va.h includes it.
#include <d3d11.h>
#endif

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/hwcontext.h>
#ifdef _WIN32
#include <libavutil/hwcontext_d3d11va.h>
#endif
#include <libavutil/channel_layout.h>
#include <libavutil/pixdesc.h>
#include <libswresample/swresample.h>
#include <libswscale/swscale.h>
}
// IWYU pragma: end_exports
