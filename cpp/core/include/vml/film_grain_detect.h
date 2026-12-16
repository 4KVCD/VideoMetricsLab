// Whether a video's stream describes film grain for its player to add, read
// from the stream itself without decoding it: H.274 film grain
// characteristics SEI messages in H.264, HEVC and VVC, AOM's AFGS1 grain in a
// T.35 SEI message, and AV1's own film grain. FFmpeg's decoders would say so
// too, but a decoder with delay gives no frame from the first packets, and
// FFmpeg's VVC parser rejects VVenC's --fga 3 (H.274 model 1) messages.
#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "grain_decoding.h"
#include "vml/cancel.h"
#include "vml/video.h"

namespace vml {

// The kinds of film grain a stream describes, as bits of VideoInfo::film_grain: the decoder libraries' too
// (Params::film_grain_kinds).
enum FilmGrainKind : unsigned {
    film_grain_h274 = GRAIN_H274,                  // H.274's frequency filtering model (model 0)
    film_grain_h274_model_1 = GRAIN_H274_MODEL_1,  // H.274's auto-regression model
    film_grain_afgs1 = GRAIN_AFGS1,                // AOM's AFGS1, in a T.35 SEI message
    film_grain_av1 = GRAIN_AV1,                    // AV1's own, in its sequence header
    film_grain_av2 = GRAIN_AV2,                    // AV2's film grain model (av2_probe.h finds it)
};

// The kinds' names, as run files keep them ("h274", "h274 model 1", "afgs1",
// "av1"), and back; a name it does not know is left out.
std::vector<std::string> film_grain_names(unsigned kinds);
unsigned film_grain_from_names(const std::vector<std::string>& names);

// The film grain an H.264, HEVC or VVC elementary stream (`codec`: "h264",
// "hevc" or "vvc"; Annex B, start codes and all) describes in its prefix SEI
// messages of layer 0: an H.274 film grain characteristics message that does
// not cancel the grain (with its model), and AFGS1. 0 for none.
unsigned film_grain_in_annex_b(std::string_view stream, std::string_view codec);

// Whether an AV1 stream of OBUs (the low-overhead format, as MKV and MP4 hold
// it) has film grain: its first sequence header's film_grain_params_present.
// Nothing when it has no sequence header, or one that does not end where
// its fields do (damaged, or not read as written).
std::optional<unsigned> film_grain_in_av1(std::string_view obus);

// Whether an AV1 temporal unit (one MKV or MP4 packet) has a sequence header,
// then a shown key frame as its first frame: decoding can start there, and
// gives the pictures a decode from the start gives, film grain included (a
// shown key frame resets every reference and sends its own grain). A key
// frame kept hidden for later (a forward key frame) or a frame shown again
// does not.
bool av1_opens_with_shown_key_frame(std::string_view temporal_unit);

// The FFmpeg command that copies the first frames of `info`'s video out of
// its file as the stream itself, for the functions above: without FFmpeg's
// stream analysis (no_stream_analysis), or with it (`analysed`) for a file
// that fails without. Without it, VVC's sequence header is written field by
// field to standard error too (palette_in_header_trace).
std::vector<std::string> film_grain_scan_command(const std::string& ffmpeg, const VideoInfo& info,
                                                 bool analysed = false);

// Whether an H.264 Annex B stream is monochrome: its first sequence parameter
// set's chroma_format_idc is 0 (only the High profiles code it; the others
// are 4:2:0). FFmpeg reports such a video as 4:2:0, its software decoder
// giving it grey chroma (128) and NVIDIA's leaving the chroma unset.
bool h264_monochrome_in_annex_b(std::string_view stream);

// VideoInfo::vvc_palette, from the fields FFmpeg's trace_headers filter names in a VVC stream's sequence header
// (`trace`: standard error's text): whether the last sps_palette_enabled_flag in it is 1.
bool palette_in_header_trace(std::string_view trace);

// What a video's first 3 frames say, read from its stream by FFmpeg.
struct StreamStart {
    // The film grain it describes (FilmGrainKind bits, 0 for none); 0
    // without reading for a codec with no film grain. Nothing when it cannot
    // be read (FFmpeg missing or failing, no sequence header).
    std::optional<unsigned> film_grain;
    // VideoInfo::monochrome_h264; false where it cannot be read.
    bool monochrome_h264 = false;
    // VideoInfo::vvc_palette; false where it cannot be read.
    bool vvc_palette = false;
};

// Reads `info`'s video's first frames (film_grain_scan_command). Throws
// Cancelled once `cancel` says so.
StreamStart scan_stream_start(const VideoInfo& info, const std::string& ffmpeg, const CancelToken& cancel);

}  // namespace vml
