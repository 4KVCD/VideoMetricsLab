// Bitstream-level film grain detection without decoding: parses H.274 SEI
// messages (H.264/HEVC/VVC), AOM AFGS1 T.35 SEI messages, and AV1 sequence
// headers. Avoids decoder buffering delay and FFmpeg's VVC parser rejecting
// VVenC --fga 3 (H.274 model 1) SEI messages.
#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "grain_decoding.h"
#include "vml/cancel.h"
#include "vml/video.h"

namespace vml {

// Bitmask flags for film grain types signaled in a bitstream (shared with
// VideoInfo::film_grain and native Params::film_grain_kinds).
enum FilmGrainKind : unsigned {
    film_grain_h274 = GRAIN_H274,                  // H.274 frequency filtering model (model 0)
    film_grain_h274_model_1 = GRAIN_H274_MODEL_1,  // H.274 auto-regressive model (model 1)
    film_grain_afgs1 = GRAIN_AFGS1,                // AOM AFGS1 in T.35 SEI
    film_grain_av1 = GRAIN_AV1,                    // AV1 sequence-header film grain
    film_grain_av2 = GRAIN_AV2,                    // AV2 film grain (detected by av2_probe.h)
};

// Converts between FilmGrainKind bitmasks and serialized names ("h274",
// "h274 model 1", "afgs1", "av1"); unknown names are ignored.
std::vector<std::string> film_grain_names(unsigned kinds);
unsigned film_grain_from_names(const std::vector<std::string>& names);

// Scans layer-0 prefix SEI messages in an H.264/HEVC/VVC Annex B stream for
// active H.274 (model 0/1) and AFGS1 film grain flags. Returns 0 if none.
unsigned film_grain_in_annex_b(std::string_view stream, std::string_view codec);

// Reads `film_grain_params_present` from the first sequence header in an AV1
// low-overhead OBU stream, or std::nullopt if missing/malformed.
std::optional<unsigned> film_grain_in_av1(std::string_view obus);

// Returns true if an AV1 temporal unit begins with a sequence header followed
// by a shown key frame (safe random-access point that resets references and
// film grain state; excludes hidden forward key frames and show_existing_frame).
bool av1_opens_with_shown_key_frame(std::string_view temporal_unit);

// Builds the FFmpeg command to copy the first few packets as raw bitstream for
// inspection. Disables stream analysis unless `analysed` is true; for VVC
// without analysis, also traces sequence headers to stderr for palette checks.
std::vector<std::string> film_grain_scan_command(const std::string& ffmpeg, const VideoInfo& info,
                                                 bool analysed = false);

// Returns true if an H.264 Annex B stream's first SPS signals monochrome
// (chroma_format_idc == 0). Needed because FFmpeg reports these as 4:2:0 and
// NVDEC leaves chroma uninitialized.
bool h264_monochrome_in_annex_b(std::string_view stream);

// Parses FFmpeg's `trace_headers` stderr output for a VVC stream to check
// whether the last `sps_palette_enabled_flag` is 1.
bool palette_in_header_trace(std::string_view trace);

// Stream-level properties extracted from a video's first 3 frames.
struct StreamStart {
    // FilmGrainKind bitmask (0 if none or codec has no film grain); std::nullopt if unreadable.
    std::optional<unsigned> film_grain;
    // True for monochrome H.264 (false if unreadable).
    bool monochrome_h264 = false;
    // True if VVC SPS enables palette mode (false if unreadable).
    bool vvc_palette = false;
};

// Inspects the first frames of `info` via film_grain_scan_command(). Throws Cancelled.
StreamStart scan_stream_start(const VideoInfo& info, const std::string& ffmpeg, const CancelToken& cancel,
                              std::string_view prefix = {});

}  // namespace vml
