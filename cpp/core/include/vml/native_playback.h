// Native Video Compare playback eligibility and shader color-conversion math
// (decoding and presentation live in cpp/app/native_*).
#pragma once

#include <array>
#include <optional>
#include <string>
#include <string_view>

#include "vml/frame_extract.h"

namespace vml {

// Returns a reason if `comparison` cannot play natively under `colors`
// (unmanaged color, forced HDR on untagged video, or unsupported HDR primaries),
// or std::nullopt if eligible.
std::optional<std::string> native_playback_problem(const FrameComparison& comparison,
                                                   const PreviewColorSettings& colors);

// Returns true if HDR content should be tone-mapped to SDR (user selected HDR
// to SDR, or display is not known to be in HDR mode).
bool needs_sdr_tonemap(const PreviewColorSettings& colors);

// Normalizes an HDR primaries tag to FFmpeg's name (defaults untagged to bt2020).
std::string hdr_primaries(std::string_view tag);

// Returns true if the presenter shader supports `primaries` (BT.709, BT.2020, Display P3).
bool shader_supports(std::string_view primaries);

// Per-video presenter shader mode: pass-through (`none`), HDR-to-SDR BT.709
// tone-mapping (`sdr`), or HDR conversion to BT.2020 PQ (`hdr`).
enum class NativeShading { none, sdr, hdr };
NativeShading native_shading_mode(const VideoInfo& info, const PreviewColorSettings& colors);

// Packs the 16-float uniform block for `vmaf_present_frame`: mode (1=SDR,
// 2=HDR), transfer (1=PQ, 2=HLG), 3 source luminance weights, 3x3 linear RGB
// matrix, 1000-nit reference peak, and 100-nit SDR white.
std::array<float, 16> shading_parameters(std::string_view kind, std::string_view primaries, bool hdr);

// Computes the 3x4 YUV-to-RGB matrix + offset for normalized NV12 (8-bit) or
// P010 (10-bit high-aligned) shader samples (`bt709`, `bt601`, `bt2020`,
// `smpte240m`, `fcc`; defaults to BT.709).
std::array<float, 12> yuv_to_rgb(std::string_view matrix, bool full_range, bool ten_bit);

// Maps an FFmpeg colorspace name to yuv_to_rgb()'s matrix name (guessing BT.601
// for height <= 576 and BT.709 above when unspecified).
std::string_view yuv_matrix_name(std::string_view ffmpeg_space, int height);

}  // namespace vml
