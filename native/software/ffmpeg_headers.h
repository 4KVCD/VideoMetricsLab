// FFmpeg's headers (native/ffmpeg), C's, as software_frames uses them.

#pragma once

extern "C" {
#include "libavcodec/avcodec.h"
#include "libavformat/avformat.h"
#include "libavutil/dict.h"
#include "libavutil/error.h"
#include "libavutil/frame.h"
#include "libavutil/log.h"
#include "libavutil/mem.h"
#include "libavutil/pixdesc.h"
#ifdef __APPLE__
#include "libavutil/buffer.h"
#include "libavutil/hwcontext.h"
#endif
}
