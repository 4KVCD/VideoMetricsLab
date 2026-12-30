// Umbrella header for bundled FFmpeg libraries used by Video Compare's native playback
// (vendored into native/ffmpeg by scripts/build_ffmpeg_decoders*.ps1/.sh).
#pragma once

// App code includes FFmpeg through this header so clang-tidy's include-cleaner treats it as
// the canonical provider.
// IWYU pragma: begin_exports
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/hwcontext.h>
#include <libavutil/channel_layout.h>
#include <libavutil/pixdesc.h>
#include <libswresample/swresample.h>
#include <libswscale/swscale.h>
}
// IWYU pragma: end_exports
