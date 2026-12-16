// How the app decodes one video: what is cut from it, the size and depth it is
// handed on at, its film grain, and why FFmpeg must decode or scale it instead.
#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "vml/cancel.h"
#include "vml/option_values.h"
#include "vml/range_seek.h"
#include "vml/video.h"

namespace vml {

// How an 8-bit video is widened to the 10 bits it is compared at, as FFmpeg
// converts it: shifted left by 2, or, for full-range luma, also with its top
// bits repeated in the bottom ones.
inline constexpr int widen_shift = 1;
inline constexpr int widen_repeat = 2;

// A picture's chroma planes: half the luma's columns and rows (4:2:0), half its columns (4:2:2), or all of both (4:4:4).
enum class ChromaLayout { yuv420, yuv422, yuv444 };

// The bit depth and chroma layout of the pixel formats that are decoded here: 4:2:0, 4:2:2 and 4:4:4 at 8 and 10
// bits. Nothing for any other.
std::optional<std::pair<int, ChromaLayout>> decoded_format(std::string_view pix_fmt);

// How one video is decoded here: its codec and bit depth, the rectangle
// handed on (FFmpeg's crop, rounded as FFmpeg rounds it), the size it is
// scaled to and with which filter, and the sample layout.
struct DecodePlan {
    std::string codec;  // FFmpeg's name, lower case
    int bit_depth = 8;
    ChromaLayout chroma = ChromaLayout::yuv420;      // the video's own
    ChromaLayout out_chroma = ChromaLayout::yuv420;  // the pictures': 4:2:0, or the video's own (Vship)
    // Of a 4:2:2 or 4:4:4 video that is not scaled: its own U and V are kept beside the pictures handed back, for
    // Vship in VMAF's pass (GpuFrameStream::copy_own_planes, download_own_chroma).
    bool keeps_own_chroma = false;
    std::string profile;                             // ffprobe's name for it (ProRes's "HQ")
    int width = 0;  // the video's own size
    int height = 0;
    int crop_x = 0;
    int crop_y = 0;
    int crop_w = 0;
    int crop_h = 0;
    // The right shift of 16-bit samples: 6 for yuv420p10le, 0 to keep P016's
    // layout (Vship reads it as 16-bit).
    int shift = 0;
    bool luma_only = false;  // only the luma plane, which VMAF reads
    // Where a ranged run starts reading (plan_range_seek); none: the video's start.
    std::optional<RangeSeek> seek;
    int out_w = 0;           // the size the crop is scaled to (0: not scaled)
    int out_h = 0;
    std::string scaler = std::string(default_scaler);  // the app's scaling algorithm
    // A resolution test's test video: the crop scaled to this size first,
    // then that to the output size, as its two scale filters do (0: one
    // step). NVIDIA's decoder alone does it.
    int via_w = 0;
    int via_h = 0;
    int widen = 0;  // widen_shift or widen_repeat: 8-bit pictures handed back as 10-bit (0: no)
    // The stream's film grain as the video is scored (film_grain_scoring.h):
    // 1 added, 0 left out, -1 as the decoder adds it by itself (none, or not
    // known); and the kinds the stream describes (FilmGrainKind bits).
    int film_grain = -1;
    unsigned film_grain_kinds = 0;
    // Whether only the software decoder may make the pictures, as it alone
    // adds the H.274 film grain the video is scored with (only_the_app_adds).
    // FFmpeg could not decode the video instead, so the software decoder then
    // also scales, and decodes a raw stream.
    bool software_only = false;
    // A raw stream: its packets have no timestamps, so each is given the sum
    // of the frame durations before it, and each picture, in display order,
    // the earliest of those still waiting (frames are paired by number).
    bool untimed = false;

    // The bytes per sample of the pictures handed back.
    int bytes_per_sample() const { return bit_depth > 8 || widen ? 2 : 1; }
    // The size of the pictures handed back.
    std::pair<int, int> output_size() const { return {out_w ? out_w : crop_w, out_h ? out_h : crop_h}; }
    bool scaled() const { return via_w > 0 || output_size() != std::pair(crop_w, crop_h); }
    // Whether 4:2:0 chroma is made of the video's 4:2:2 or 4:4:4, which no plan of the luma alone needs.
    bool makes_chroma() const { return chroma != out_chroma && !luma_only; }
    // The bytes of one picture handed back, its planes packed.
    std::size_t frame_bytes() const;
};

// The plan for decoding the video here, cropped to `crop` and scaled to
// `size` with `algorithm`, its pictures 4:2:0 or, with `keep_chroma`, of the
// video's own chroma layout. Throws GpuDecodeUnavailableError, with the
// reason, when FFmpeg must decode it instead.
DecodePlan plan_decode(const VideoInfo& info, const std::optional<CropBox>& crop, int shift = 0,
                       bool luma_only = false, const std::optional<std::pair<int, int>>& size = std::nullopt,
                       const std::string& algorithm = std::string(default_scaler), bool keep_chroma = false);

// Why a decoder cannot scale the plan's pictures, or make their chroma
// 4:2:0 (makes_chroma), exactly as this FFmpeg's scale filter does, or
// nothing (nothing too for a plan that needs neither): so large a downscale that swscale makes it in two steps, or an
// FFmpeg whose scale filter gives other pictures (checked once for each FFmpeg
// and algorithm, at 8 and 10 bits; `cancel` ends the check with Cancelled).
// FFmpeg then scales the video.
std::optional<std::string> scaling_refusal(const DecodePlan& plan, const std::string& ffmpeg,
                                           const CancelToken& cancel = CancelToken());

}  // namespace vml
