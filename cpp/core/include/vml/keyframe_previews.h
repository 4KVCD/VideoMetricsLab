// In-process keyframe and preview luma decoding for black-bar detection and
// clip alignment search (avoids spawning FFmpeg subprocesses).
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "vml/video.h"

namespace vml {

// Outcome of an in-process keyframe/preview decode: decoded a frame, hit EOF,
// declined (fall back to ffmpeg.exe; `why` explains), or cancelled by `stop`.
enum class KeyframeLuma { picture, none, refused, stopped };

// Decodes the 8-bit luma plane of the keyframe landed on by seeking to
// `start_us` microseconds using the bundled software decoder. `target`
// allocates/returns the destination buffer for (width, height, pix_fmt) (null
// returns refused); `stop` polls for cancellation.
KeyframeLuma software_keyframe_luma(const std::filesystem::path& path, long long start_us,
                                    const std::function<bool()>& stop,
                                    const std::function<unsigned char*(int, int, std::string_view)>& target,
                                    std::string& why);

// Decodes `count` consecutive 8-bit luma frames starting from each timestamp
// in `starts_us` that shares the first keyframe (using `threads` decoder
// threads; supported for H.264, HEVC, VP9, and MPEG-2). Records per-preview
// frame counts in `pictures`.
KeyframeLuma software_previews_luma(const std::filesystem::path& path, const std::vector<long long>& starts_us,
                                    int count, int threads, const std::function<bool()>& stop,
                                    const std::function<unsigned char*(int, int, std::string_view)>& target,
                                    std::vector<int>& pictures, std::string& why);

// Borrowed view of a decoded keyframe's luma plane (16-bit low-aligned if depth > 8).
struct KeyframePicture {
    double at = 0.0;
    const std::uint8_t* luma = nullptr;
    std::ptrdiff_t pitch = 0;
    int width = 0;
    int height = 0;
    int depth = 8;
};

// Seeks and decodes keyframes at ascending `times` (seconds) on one open
// decoder instance, passing each to `sink`. Returns `no_index` if seeking
// degrades into linear reading, `refused` if unsupported, or `stopped`.
enum class SampledKeyframes { done, no_index, refused, stopped };
SampledKeyframes software_sampled_keyframes(const std::filesystem::path& path, const std::vector<double>& times,
                                            const std::function<bool()>& stop,
                                            const std::function<void(const KeyframePicture&)>& sink,
                                            std::string& why);

// Decodes the luma plane of the last closed-loop AV2 keyframe at or before
// `start` seconds via the app's AV2 reader and splot (without film grain),
// passing "yuv420p" or "yuv420p10le" to `target`.
KeyframeLuma av2_keyframe_luma(const VideoInfo& info, double start, const std::function<bool()>& stop,
                               const std::function<unsigned char*(int, int, std::string_view)>& target,
                               std::string& why);

}  // namespace vml
