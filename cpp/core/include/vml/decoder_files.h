// Shared FFmpeg ABI used by playback, packet reading and the in-process decoder.
#pragma once

#include <array>

namespace vml::decoder_files {

#ifdef __APPLE__
inline constexpr auto util = "libavutil.61.dylib";
inline constexpr auto resample = "libswresample.7.dylib";
inline constexpr auto codec = "libavcodec.63.dylib";
inline constexpr auto format = "libavformat.63.dylib";
inline constexpr auto scale = "libswscale.10.dylib";
#else
inline constexpr auto util = "avutil-61.dll";
inline constexpr auto resample = "swresample-7.dll";
inline constexpr auto codec = "avcodec-63.dll";
inline constexpr auto format = "avformat-63.dll";
inline constexpr auto scale = "swscale-10.dll";
#endif

// Load in dependency order.
inline constexpr std::array decoding{util, codec};
inline constexpr std::array demuxing{util, codec, format};
inline constexpr std::array playback{util, resample, codec, format, scale};

}  // namespace vml::decoder_files
