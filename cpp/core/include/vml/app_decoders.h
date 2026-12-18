// Registry of codecs decoded by the app's bundled decoders instead of FFmpeg
// (because FFmpeg either misdecodes or does not support them). Query via
// decoded_by_the_app() in film_grain_scoring.h rather than hardcoding codec names.
#pragma once

#include <array>
#include <string_view>

namespace vml {

struct AppDecodedCodec {
    std::string_view codec;     // lowercase ffprobe codec name
    std::string_view decoder;   // display name for logs and messages
    // True if FFmpeg can serve as a fallback when the app decoder cannot feed a
    // route; false rejects the metric on FFmpeg-only routes.
    bool ffmpeg_decodes;
};

inline constexpr std::array<AppDecodedCodec, 2> app_decoded_codecs{{
    // FFmpeg's VVC decoder misdecodes 10-bit VVenC streams with H.274 model-1 grain.
    {"vvc", "VVdeC", true},
    // FFmpeg 9 lacks an AV2 decoder and container demuxer (av2_stream.h).
    {"av2", "splot", false},
}};

// Looks up `codec` (lowercase ffprobe name), returning nullptr for FFmpeg-decoded codecs.
inline const AppDecodedCodec* app_decoded_codec(std::string_view codec) {
    for (const AppDecodedCodec& entry : app_decoded_codecs) {
        if (entry.codec == codec) {
            return &entry;
        }
    }
    return nullptr;
}

}  // namespace vml
