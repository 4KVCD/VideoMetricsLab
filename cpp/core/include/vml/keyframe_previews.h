// Pictures of a video decoded in this process for its black-bar previews: a
// keyframe's luma, or that of the frames at a time.
#pragma once

#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "vml/video.h"

namespace vml {

// How software_keyframe_luma went: the luma written; the file ended with no
// keyframe; left to ffmpeg.exe (why says why); stopped by `stop`.
enum class KeyframeLuma { picture, none, refused, stopped };

// The luma of the picture a black-bar keyframe preview's ffmpeg.exe gives
// (crop_keyframes.h's keyframe_preview_command with `-vf extractplanes=y`:
// the keyframe a seek to `start_us` microseconds lands on), at 8 bits,
// decoded in this process by the software decoder's FFmpeg instead: no
// program started, no filter, no pipe. `stop` is asked between steps and
// while libavformat waits (true: stop; it may wait while the run is
// paused); `target` gives where the luma goes for a picture's size and
// pixel format (null: leave it to ffmpeg.exe). Refused where the software
// decoder or libavformat is not bundled or VML_SOFTWARE_DECODE is ffmpeg,
// and for what is not decoded here (nvf_keyframe_luma in
// native/software_frames.cpp).
KeyframeLuma software_keyframe_luma(const std::filesystem::path& path, long long start_us,
                                    const std::function<bool()>& stop,
                                    const std::function<unsigned char*(int, int, std::string_view)>& target,
                                    std::string& why);

// The same for black-bar previews' own frames: the lumas of the `count`
// pictures each one's ffmpeg.exe gives (crop_previews.cpp's preview_command
// in software: the pictures from its time of `starts_us` on, in order,
// decoded from the keyframe before), `target` asked for each in turn, one
// preview's after another's, decoded here on `threads` threads. The first
// previews only, whose times are the same keyframe's (one at least): decoded
// once for them all. `pictures` gets how many each of those has. picture:
// all `count` of each written; none: the file ended first (those before
// written). Refused, besides, for codecs other than H.264, HEVC, VP9 and
// MPEG-2 (nvf_previews_luma).
KeyframeLuma software_previews_luma(const std::filesystem::path& path, const std::vector<long long>& starts_us,
                                    int count, int threads, const std::function<bool()>& stop,
                                    const std::function<unsigned char*(int, int, std::string_view)>& target,
                                    std::vector<int>& pictures, std::string& why);

// The same for an AV2 video, which no ffmpeg.exe reads: the luma of its last
// closed-loop keyframe at or before `start` seconds, that keyframe's unit
// alone read by the app's AV2 reader and decoded by the software decoder's
// splot, without film grain (as the scorer decodes it, without the grain);
// `target` is given "yuv420p" or "yuv420p10le". Refused (why says why) where
// the software decoder cannot decode the video.
KeyframeLuma av2_keyframe_luma(const VideoInfo& info, double start, const std::function<bool()>& stop,
                               const std::function<unsigned char*(int, int, std::string_view)>& target,
                               std::string& why);

}  // namespace vml
