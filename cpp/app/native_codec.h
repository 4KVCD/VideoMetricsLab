#pragma once

#include "ffmpeg_api.h"
#include "native_frame.h"

namespace vml::app {

// Maximum frames of one video held outside its decoder (decoder ready + pool
// kept + presenter waiting + 1 currently being drawn).
constexpr int held_frames = static_cast<int>(decoder_ready_frames + pool_kept_frames + presenter_waiting_frames + 1);

// Decoder capability, FFmpeg format negotiation and the name used by grain
// policy and status must all describe the same device.
struct NativeCodec {
    AVHWDeviceType type;
    AVPixelFormat format;
    const char* name;
    const char* label;
    const char* player;
    AVPixelFormat (*choose)(AVCodecContext*, const AVPixelFormat*);

    // VideoToolbox retains H.264 references across flush and can warm up
    // ProRes independently while the first picture is decoded in software.
    bool keeps_h264_references = false;
    bool (*ready_prores)(const AVFrame*) = nullptr;

    bool supports(const AVCodec* codec) const;
};

// Descriptors have static lifetime and are selected from the actual device.
const NativeCodec& native_codec(const AVBufferRef& hardware);
bool supported_prores(AVPixelFormat format);

}  // namespace vml::app
