// In-app video decode planning: crop rectangle, target size and bit depth,
// film grain handling, and conditions requiring FFmpeg fallback.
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

// Methods for widening 8-bit samples to 10-bit to match FFmpeg: left shift by 2,
// or bit-replication into the low 2 bits for full-range luma.
inline constexpr int widen_shift = 1;
inline constexpr int widen_repeat = 2;

// Chroma subsampling layout: 4:2:0 (half W & H), 4:2:2 (half W), or 4:4:4 (full).
enum class ChromaLayout { yuv420, yuv422, yuv444 };

// Returns {bit_depth, ChromaLayout} for supported in-app pixel formats
// (8-bit and 10-bit 4:2:0, 4:2:2, and 4:4:4), or std::nullopt.
std::optional<std::pair<int, ChromaLayout>> decoded_format(std::string_view pix_fmt);

// Complete parameters for decoding a single video in-app: codec, bit depth,
// chroma layout, crop rectangle (rounded to match FFmpeg), scaling, and film grain.
struct DecodePlan {
    std::string codec;  // lowercase FFmpeg codec name
    int bit_depth = 8;
    ChromaLayout chroma = ChromaLayout::yuv420;      // input video's chroma layout
    ChromaLayout out_chroma = ChromaLayout::yuv420;  // output chroma layout (4:2:0 or native for Vship)
    // For unscaled 4:2:2/4:4:4 inputs, retains native U/V planes alongside
    // output pictures for Vship in a shared VMAF pass (copy_own_planes / download_own_chroma).
    bool keeps_own_chroma = false;
    std::string profile;                             // ffprobe profile name (e.g., ProRes "HQ")
    int width = 0;  // native coded frame dimensions
    int height = 0;
    int crop_x = 0;
    int crop_y = 0;
    int crop_w = 0;
    int crop_h = 0;
    // Right shift applied to 16-bit samples: 6 for yuv420p10le, 4 for yuv420p12le, 0 to
    // preserve P016 high-bit alignment (read directly as 16-bit by Vship).
    int shift = 0;
    // For the 8- or 10-bit video of a 12-bit comparison: decoded at 10 bits, and raised to 12 by
    // GpuFrameStream's downloads. Its pictures are neither handed over on the GPU nor lent.
    bool raised_to_12 = false;
    bool luma_only = false;  // deliver Y plane only (sufficient for VMAF)
    // Optional start seek for ranged runs (plan_range_seek); std::nullopt starts at frame 0.
    std::optional<RangeSeek> seek;
    int out_w = 0;           // target scaled dimensions (0 = unscaled)
    int out_h = 0;
    std::string scaler = std::string(default_scaler);  // scaling algorithm name
    // Two-step scaling intermediate dimensions for resolution tests (downscale
    // to via_w x via_h, then back to out_w x out_h). Supported only by NVIDIA NVDEC.
    int via_w = 0;
    int via_h = 0;
    int widen = 0;  // widen_shift or widen_repeat for 8->10-bit widening (0 = none)
    // Film grain setting (film_grain_scoring.h): 1 = apply, 0 = omit, -1 = decoder default;
    // `film_grain_kinds` holds the stream's FilmGrainKind bitmask.
    int film_grain = -1;
    unsigned film_grain_kinds = 0;
    // Forces software decoding when only the app's software decoder can synthesize
    // the stream's H.274 film grain (only_the_app_adds); also handles scaling and raw streams.
    bool software_only = false;
    // True for raw streams without packet timestamps: synthesizes monotonically
    // spaced timestamps so frames pair by index in display order.
    bool untimed = false;

    // Bytes per sample in delivered output frames.
    int bytes_per_sample() const { return bit_depth > 8 || widen ? 2 : 1; }
    // Output frame dimensions after cropping and optional scaling.
    std::pair<int, int> output_size() const { return {out_w ? out_w : crop_w, out_h ? out_h : crop_h}; }
    bool scaled() const { return via_w > 0 || output_size() != std::pair(crop_w, crop_h); }
    // True if the decoder must downsample 4:2:2/4:4:4 chroma to 4:2:0.
    bool makes_chroma() const { return chroma != out_chroma && !luma_only; }
    // Packed byte size of one output frame.
    std::size_t frame_bytes() const;
};

// Builds a DecodePlan for `info` with optional `crop`, target `size`, and
// `algorithm` (outputting 4:2:0, or native chroma when `keep_chroma` is true).
// Throws GpuDecodeUnavailableError explaining why if FFmpeg must decode instead.
DecodePlan plan_decode(const VideoInfo& info, const std::optional<CropBox>& crop, int shift = 0,
                       bool luma_only = false, const std::optional<std::pair<int, int>>& size = std::nullopt,
                       const std::string& algorithm = std::string(default_scaler), bool keep_chroma = false);

// Returns a reason if in-app scaling or chroma conversion cannot match FFmpeg's
// scale filter bit-for-bit (e.g., extreme downscales that swscale performs in
// two passes, or an FFmpeg build whose output differs — probed once per FFmpeg
// binary/algorithm at 8 and 10 bits). Returns std::nullopt if compatible or no
// scaling/conversion is needed. Throws Cancelled if `cancel` is triggered.
std::optional<std::string> scaling_refusal(const DecodePlan& plan, const std::string& ffmpeg,
                                           const CancelToken& cancel = CancelToken());

}  // namespace vml
