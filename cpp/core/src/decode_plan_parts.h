// Shared decode-plan internals for decoder loading and packet reading. Private to vml_core.
#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "gpu_frames_parts.h"
#include "scale_filter.h"
#include "vml/cancel.h"
#include "vml/decode_plan.h"

namespace vml::frames_parts {

// Codec table mapping FFmpeg codec names to native decoder ABI IDs (CODEC_*),
// required bitstream filters, and default GPU-decode eligibility (Apple's
// decoder additionally supports VP9 and ProRes in decodes_codec()).
//
// Notes on bitstream filters:
// - H.264/HEVC/VVC: mp4toannexb converts to Annex B; PacketReader strips
//   redundant per-keyframe parameter sets so changing in-band PPS (e.g.
//   Blu-ray, issue #23) isn't overwritten. setts assigns monotonic synthetic
//   DTS (N - 1e9) so FFmpeg stream copy preserves raw PTS on Matroska VVC and
//   open-GOP HEVC cuts without "repairing" timestamps.
// - MPEG-2: dump_extra=freq=keyframe prepends container sequence headers.
// - AV1/FFV1/VP9/ProRes/DNx: packets pass through as-is (extradata sent separately).
struct Codec {
    std::string_view name;
    int number;
    std::string_view filters;
    bool gpu;
};
inline constexpr Codec codecs[] = {
    {"h264", CODEC_H264, "h264_mp4toannexb,setts=pts=PTS:dts=N-1000000000", true},
    {"hevc", CODEC_HEVC, "hevc_mp4toannexb,setts=pts=PTS:dts=N-1000000000", true},
    {"av1", CODEC_AV1, "", true},
    {"vvc", CODEC_VVC, "vvc_mp4toannexb,setts=pts=PTS:dts=N-1000000000", false},
    {"vp9", CODEC_VP9, "", false},
    {"mpeg2video", CODEC_MPEG2, "dump_extra=freq=keyframe", false},
    {"ffv1", CODEC_FFV1, "", false},
    {"prores", CODEC_PRORES, "", false},
    {"dnxhd", CODEC_DNXHD, "", false},  // FFmpeg uses one decoder for DNxHD and DNxHR.
    {"av2", CODEC_AV2, "", false},  // read by av2_stream.h (FFmpeg has no AV2 demuxer)
};

// decode_plan.cpp helpers: codec lookup, swscale rounding detection/caching,
// native parameter packing, non-4:2:0 stream format, and ProRes FourCC tag
// (little-endian, 0 if unknown).
const Codec* find_codec(std::string_view name);
int native_chroma(ChromaLayout chroma);
std::optional<Rounding> ffmpeg_column_rounding(const std::string& ffmpeg, const std::string& algorithm,
                                               const CancelToken& cancel = CancelToken());
void note_column_rounding(const std::string& ffmpeg, const std::string& algorithm, Rounding rounding);
Rounding plan_rounding(const DecodePlan& plan, const std::string& ffmpeg);
NativeParams native_params(const DecodePlan& plan, Rounding rounding, int device, int pool,
                           const std::vector<unsigned char>& extradata, bool handover = false);
std::optional<StreamFormat> stream_format(const DecodePlan& plan);
unsigned prores_tag(std::string_view profile);

}  // namespace vml::frames_parts
