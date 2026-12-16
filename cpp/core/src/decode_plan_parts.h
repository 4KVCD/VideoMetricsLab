// What decode_plan.cpp shares with the files that open decoders and read packets
// for them. Private to vml_core.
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

// For each codec FFmpeg names: the decoders' number for it (native/decoder_abi.h's
// CODEC_*), the bitstream filters that turn the container's packets
// into what the decoder's parser reads, and whether the GPUs' decoders are
// used for it (NVIDIA's would take VP9, but it is untried; MPEG-2 is decoded
// in software, gpu_decodes_exactly). Apple's decoder takes VP9 and ProRes as
// well (decodes_codec).
//
// H.264, HEVC and VVC get Annex B start codes (mp4toannexb), and the
// decoder the parameter sets FFmpeg's own decoding uses: the stream's
// configuration first, then the newest in-band ones. The configuration put
// before every keyframe (dump_extra, and HEVC's and VVC's mp4toannexb)
// replaced a newer in-band PPS where a keyframe does not repeat it (a
// Blu-ray stream's changing PPS, issue #23), and the pictures up to the next
// parameter sets were decoded wrongly. PacketReader takes those copies out
// again, and gives a first packet without parameter sets the
// configuration's (decode_with_stream_parameter_sets). AV1's packets are
// already in its low-overhead OBU format, and its sequence header goes to
// the parser separately. MPEG-2's sequence header, which a container may
// keep only in its configuration, is put before every keyframe too. VP9's
// packets need nothing, nor do ProRes's, and FFV1's configuration goes to its
// decoder separately (configuration()).
//
// H.264's, HEVC's and VVC's packets are given decode times that count up from far
// below any presentation time (setts). Matroska stores presentation times
// only, and FFmpeg's demuxer gives most of a VVC stream's packets decode
// times equal to their presentation times, out of order, and the rest none;
// an HEVC stream copy cut at an open-GOP random access point starts with
// leading pictures that have no times at all. FFmpeg's stream copy then
// "repairs" the times by overwriting the presentation times of the pictures
// after them, but the packet listing needs those as they are. The decoders
// are given presentation times only; the listing's check that decode times
// go up (take_listing_line) always passes these made-up ones.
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
    {"av2", CODEC_AV2, "", false},  // read by the app's own AV2 reader (av2_stream.h), FFmpeg having no AV2
};

// decode_plan.cpp: the codec FFmpeg names so, nullptr for one no decoder here has
// (find_codec); how this FFmpeg rounds a scaled picture's columns, none where it
// scales otherwise than the decoders, checked once for each FFmpeg and algorithm
// (ffmpeg_column_rounding), or told by the process that started this one
// (note_column_rounding), as the check starts FFmpeg twice; that of a plan which
// scaling_refusal let through (plan_rounding); a plan as the
// decoders' libraries take it (native_params), with what that does not say of one
// that is not 4:2:0 (stream_format; nothing for the others); a layout as a
// ChromaFormat (native_chroma); ProRes's codec tag,
// which QuickTime names its profile by, from ffprobe's name of that (prores_tag):
// as FFmpeg has it, the first letter in the lowest byte, 0 for a name not known
// (the software decoder then takes 10 bits, as FFmpeg's does).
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
