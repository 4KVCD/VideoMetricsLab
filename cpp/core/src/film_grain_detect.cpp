#include "vml/film_grain_detect.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <utility>

#include "bitstream.h"
#include "ffprobe_parts.h"
#include "vml/app_log.h"
#include "vml/append.h"
#include "vml/ffprobe.h"
#include "vml/platform/process.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"

namespace vml {

using namespace bitstream;

namespace {

const app_log::Logger logger("vml.film_grain_detect");

constexpr std::array<std::pair<FilmGrainKind, std::string_view>, 5> kind_names{{
    {film_grain_h274, "h274"},
    {film_grain_h274_model_1, "h274 model 1"},
    {film_grain_afgs1, "afgs1"},
    {film_grain_av1, "av1"},
    {film_grain_av2, "av2"},
}};

// SEI payload types (identical across H.264, H.265, and H.266 Annex D).
constexpr std::size_t sei_user_data_registered_itu_t_t35 = 4;
constexpr std::size_t sei_film_grain_characteristics = 19;
// ITU-T T.35 prefix for AFGS1: US country code (0xB5), AOM provider (0x5890), app ID (0x01).
constexpr std::array<std::uint8_t, 4> afgs1_t35_prefix{0xB5, 0x58, 0x90, 0x01};

// Returns true if `unit` is a base-layer prefix SEI NAL unit.
bool is_prefix_sei(const NalUnit& unit, NalCodec codec) {
    const int type = codec == NalCodec::h264   ? h264_unit::sei
                     : codec == NalCodec::hevc ? hevc_unit::prefix_sei
                                               : vvc_unit::prefix_sei;
    return unit.type == type && unit.layer == 0;
}

// Extracts film grain flags from an SEI NAL unit's RBSP payload.
unsigned film_grain_in_sei(Bytes rbsp) {
    unsigned kinds = 0;
    for_each_sei_message(rbsp, [&kinds](std::size_t type, Bytes message) {
        if (type == sei_film_grain_characteristics && !message.empty()) {
            const bool cancelled = (message[0] & 0x80) != 0;
            const unsigned model = (message[0] >> 5) & 3;
            if (!cancelled && model == 0) {
                kinds |= film_grain_h274;
            } else if (!cancelled && model == 1) {
                kinds |= film_grain_h274_model_1;
            }
        } else if (type == sei_user_data_registered_itu_t_t35 && message.size() >= afgs1_t35_prefix.size() &&
                   std::ranges::equal(message.first(afgs1_t35_prefix.size()), afgs1_t35_prefix)) {
            kinds |= film_grain_afgs1;
        }
        return true;
    });
    return kinds;
}

// Parses `film_grain_params_present` from an AV1 sequence header OBU (spec 5.5).
// Returns nullopt if truncated or trailing_bits() validation fails.
std::optional<bool> av1_film_grain_params_present(Bytes header) {
    BitReader bits(header);
    const unsigned profile = bits.read(3);
    bits.skip(1);  // still_picture
    const bool reduced_still_picture_header = bits.read(1);
    if (reduced_still_picture_header) {
        bits.skip(5);  // seq_level_idx[0]
    } else {
        bool decoder_model_info = false;
        unsigned buffer_delay_length = 0;
        if (bits.read(1)) {    // timing_info_present_flag: timing_info()
            bits.skip(32 + 32);  // num_units_in_display_tick, time_scale
            if (bits.read(1)) {  // equal_picture_interval
                bits.skip_uvlc();  // num_ticks_per_picture_minus_1
            }
            decoder_model_info = bits.read(1);
            if (decoder_model_info) {  // decoder_model_info()
                buffer_delay_length = bits.read(5) + 1;
                bits.skip(32 + 5 + 5);  // num_units_in_decoding_tick, two lengths
            }
        }
        const bool initial_display_delay = bits.read(1);
        const unsigned operating_points = bits.read(5) + 1;
        for (unsigned i = 0; i < operating_points; ++i) {
            bits.skip(12);  // operating_point_idc
            if (bits.read(5) > 7) {  // seq_level_idx
                bits.skip(1);        // seq_tier
            }
            if (decoder_model_info && bits.read(1)) {  // decoder_model_present_for_this_op
                bits.skip(2 * buffer_delay_length + 1);  // operating_parameters_info()
            }
            if (initial_display_delay && bits.read(1)) {
                bits.skip(4);  // initial_display_delay_minus_1
            }
        }
    }
    const unsigned width_bits = bits.read(4) + 1;
    const unsigned height_bits = bits.read(4) + 1;
    bits.skip(width_bits + height_bits);  // max_frame_width_minus_1, max_frame_height_minus_1
    if (!reduced_still_picture_header && bits.read(1)) {  // frame_id_numbers_present_flag
        bits.skip(4 + 3);
    }
    bits.skip(3);  // use_128x128_superblock, enable_filter_intra, enable_intra_edge_filter
    if (!reduced_still_picture_header) {
        bits.skip(4);  // interintra, masked compound, warped motion, dual filter
        const bool order_hint = bits.read(1);
        if (order_hint) {
            bits.skip(2);  // enable_jnt_comp, enable_ref_frame_mvs
        }
        unsigned force_screen_content_tools = 2;
        if (!bits.read(1)) {  // seq_choose_screen_content_tools
            force_screen_content_tools = bits.read(1);
        }
        if (force_screen_content_tools > 0 && !bits.read(1)) {  // seq_choose_integer_mv
            bits.skip(1);                                       // seq_force_integer_mv
        }
        if (order_hint) {
            bits.skip(3);  // order_hint_bits_minus_1
        }
    }
    bits.skip(3);  // enable_superres, enable_cdef, enable_restoration
    // color_config()
    const bool high_bitdepth = bits.read(1);
    const bool twelve_bit = profile == 2 && high_bitdepth && bits.read(1);
    const bool mono_chrome = profile != 1 && bits.read(1);
    unsigned primaries = 2, transfer = 2, matrix = 2;
    if (bits.read(1)) {  // color_description_present_flag
        primaries = bits.read(8);
        transfer = bits.read(8);
        matrix = bits.read(8);
    }
    if (mono_chrome) {
        bits.skip(1);  // color_range; no separate_uv_delta_q
    } else {
        const bool srgb = primaries == 1 && transfer == 13 && matrix == 0;  // 4:4:4, full range: nothing read
        if (!srgb) {
            bits.skip(1);  // color_range
            bool subsampled_x = profile == 0 || (profile == 2 && !twelve_bit);
            bool subsampled_y = profile == 0;
            if (profile == 2 && twelve_bit) {
                subsampled_x = bits.read(1);
                subsampled_y = subsampled_x && bits.read(1);
            }
            if (subsampled_x && subsampled_y) {
                bits.skip(2);  // chroma_sample_position
            }
        }
        bits.skip(1);  // separate_uv_delta_q
    }
    const bool film_grain_params_present = bits.read(1);
    // trailing_bits(): a one, then zeros to the header's end. Anything else
    // means the reading strayed (or the header is damaged): no answer.
    if (bits.read(1) != 1 || !bits.rest_is_zero() || bits.overrun) {
        return std::nullopt;
    }
    return film_grain_params_present;
}

// Parses `chroma_format_idc` from an H.264 SPS RBSP (spec 7.3.2.1.1); returns nullopt on overrun.
std::optional<unsigned> h264_chroma_format_idc(Bytes sps) {
    // The profiles whose SPS codes chroma_format_idc; all others are 4:2:0.
    constexpr std::array<unsigned, 13> profiles_with_chroma_format{100, 110, 122, 244, 44,  83, 86,
                                                                   118, 128, 138, 139, 134, 135};
    BitReader bits(sps);
    const unsigned profile_idc = bits.read(8);
    bits.skip(8 + 8);  // the constraint flags and reserved bits, level_idc
    bits.read_ue();    // seq_parameter_set_id
    unsigned chroma_format_idc = 1;
    if (std::find(profiles_with_chroma_format.begin(), profiles_with_chroma_format.end(), profile_idc) !=
        profiles_with_chroma_format.end()) {
        chroma_format_idc = bits.read_ue();
    }
    if (bits.overrun) {
        return std::nullopt;
    }
    return chroma_format_idc;
}

}  // namespace

std::vector<std::string> film_grain_names(unsigned kinds) {
    std::vector<std::string> names;
    for (const auto& [kind, name] : kind_names) {
        if (kinds & kind) {
            names.emplace_back(name);
        }
    }
    return names;
}

unsigned film_grain_from_names(const std::vector<std::string>& names) {
    unsigned kinds = 0;
    for (const std::string& name : names) {
        for (const auto& [kind, known] : kind_names) {
            if (name == known) {
                kinds |= kind;
            }
        }
    }
    return kinds;
}

unsigned film_grain_in_annex_b(std::string_view stream, std::string_view codec) {
    const std::optional<NalCodec> units = nal_codec(codec);
    if (!units) {
        return 0;
    }
    const Bytes bytes = bytes_of(stream);
    const std::size_t header = *units == NalCodec::h264 ? 1 : 2;
    unsigned kinds = 0;
    for_each_nal_unit(bytes, *units, [&](const NalUnit& unit) {
        if (is_prefix_sei(unit, *units)) {
            kinds |= film_grain_in_sei(without_emulation_prevention(unit_bytes(bytes, unit).subspan(header)));
        }
        return true;
    });
    return kinds;
}

bool h264_monochrome_in_annex_b(std::string_view stream) {
    const Bytes bytes = bytes_of(stream);
    std::optional<unsigned> chroma_format_idc;
    for_each_nal_unit(bytes, NalCodec::h264, [&](const NalUnit& unit) {
        if (unit.type == h264_unit::sps) {
            chroma_format_idc = h264_chroma_format_idc(without_emulation_prevention(unit_bytes(bytes, unit).subspan(1)));
        }
        return !chroma_format_idc.has_value();
    });
    return chroma_format_idc == 0u;
}

namespace {

constexpr unsigned obu_sequence_header = 1;

// Iterates low-overhead AV1 OBUs in `obus`, invoking `visit(type, payload)`
// until it returns false or an OBU header/size overruns the buffer.
template <typename Visit>
void for_each_av1_obu(Bytes obus, Visit visit) {
    std::size_t at = 0;
    while (at < obus.size()) {
        const std::uint8_t header = obus[at++];
        const unsigned type = (header >> 3) & 0xF;
        const bool has_extension = (header >> 2) & 1;
        const bool has_size = (header >> 1) & 1;
        if (has_extension) {
            ++at;
        }
        std::size_t size = obus.size() > at ? obus.size() - at : 0;  // without a size: the rest
        if (has_size) {
            const auto coded = at < obus.size() ? leb128(obus.subspan(at)) : std::nullopt;
            if (!coded) {
                return;
            }
            size = static_cast<std::size_t>(coded->first);
            at += coded->second;
        }
        if (at > obus.size() || size > obus.size() - at || !visit(type, obus.subspan(at, size))) {
            return;
        }
        at += size;
    }
}

}  // namespace

std::optional<unsigned> film_grain_in_av1(std::string_view obus) {
    std::optional<unsigned> grain;
    for_each_av1_obu(bytes_of(obus), [&grain](unsigned type, Bytes payload) {
        if (type != obu_sequence_header) {
            return true;
        }
        if (const std::optional<bool> present = av1_film_grain_params_present(payload)) {
            grain = *present ? film_grain_av1 : 0u;
        }
        return false;  // the first sequence header's answer, or none
    });
    return grain;
}

bool av1_opens_with_shown_key_frame(std::string_view temporal_unit) {
    constexpr unsigned obu_frame_header = 3, obu_frame = 6, key_frame = 0;
    std::optional<bool> reduced_still_picture_header;  // once the sequence header is read
    bool opens = false;
    for_each_av1_obu(bytes_of(temporal_unit), [&](unsigned type, Bytes payload) {
        if (payload.empty()) {
            return type != obu_frame_header && type != obu_frame;
        }
        const std::uint8_t first = payload[0];
        if (type == obu_sequence_header) {
            reduced_still_picture_header = ((first >> 3) & 1) != 0;  // after seq_profile (3 bits), still_picture
            return true;
        }
        if (type != obu_frame_header && type != obu_frame) {
            return true;  // a temporal delimiter, metadata, padding
        }
        // uncompressed_header() (AV1 spec 5.9.2): a reduced still picture header's frame is a shown key frame;
        // otherwise show_existing_frame, frame_type (2 bits), show_frame lead it.
        if (reduced_still_picture_header) {
            const bool shows_existing = (first >> 7) != 0;
            const unsigned frame_type = (first >> 5) & 3;
            const bool shown = ((first >> 4) & 1) != 0;
            opens = *reduced_still_picture_header || (!shows_existing && frame_type == key_frame && shown);
        }
        return false;  // the first frame decides
    });
    return opens;
}

std::vector<std::string> film_grain_scan_command(const std::string& ffmpeg, const VideoInfo& info, bool analysed) {
    const std::string codec = ascii_lower(info.codec_name);
    const bool names_header = codec == "vvc" && !analysed;
    std::vector<std::string> command{ffmpeg, "-nostdin", "-v", names_header ? "info" : "error"};
    const std::vector<std::string> input = info.input_options();
    append(command, input);
    if (!analysed) {
        append(command, no_stream_analysis());
    }
    // The first video stream (V: not a cover picture), copied from its first
    // key frame on.
    command.insert(command.end(), {"-i", platform::path_text(info.path), "-map", "0:V:0", "-c:v", "copy",
                                   "-frames:v", "3"});
    // In MKV and MP4 an H.264, HEVC or VVC stream's NAL units are prefixed by
    // their length, not by start codes; a raw stream already has start codes.
    if (codec != "av1" && !info.is_raw_stream()) {
        command.insert(command.end(), {"-bsf:v", codec + "_mp4toannexb"});
    }
    command.insert(command.end(), {"-f", "data", "pipe:1"});
    if (names_header) {
        // Second output: trace VVC SPS (NAL type 15) only, avoiding FFmpeg's parser
        // choking on VVenC film-grain SEI messages.
        const std::string annex_b = info.is_raw_stream() ? "" : "vvc_mp4toannexb,";
        command.insert(command.end(), {"-map", "0:V:0", "-c:v", "copy", "-frames:v", "1", "-bsf:v",
                                       annex_b + "filter_units=pass_types=15,trace_headers", "-f", "null", "-"});
    }
    return command;
}

bool palette_in_header_trace(std::string_view trace) {
    const std::size_t field = trace.rfind("sps_palette_enabled_flag");
    if (field == std::string_view::npos) {
        return false;
    }
    const std::string_view line = trace.substr(field, trace.find_first_of("\r\n", field) - field);
    return line.ends_with("= 1");
}

StreamStart scan_stream_start(const VideoInfo& info, const std::string& ffmpeg, const CancelToken& cancel,
                              std::string_view prefix) {
    const std::string codec = ascii_lower(info.codec_name);
    if (codec == "av2") {
        return {info.film_grain, false};  // found as the video was probed (av2_probe.h): FFmpeg cannot read AV2
    }
    if (codec != "h264" && codec != "hevc" && codec != "vvc" && codec != "av1") {
        return {0u, false};
    }
    if (info.is_raw_stream() && codec != "vvc") {
        cancel.throw_if_cancelled();
        std::optional<std::string> bytes;
        if (prefix.empty()) {
            bytes = ffprobe_parts::raw_start(info, cancel);
            if (bytes) {
                prefix = *bytes;
            }
        }
        if (!prefix.empty()) {
            logger.info(platform::path_text(info.path.filename()) + ": checked film grain in-process");
            if (codec == "av1") {
                return {film_grain_in_av1(prefix), false};
            }
            return {film_grain_in_annex_b(prefix, codec), codec == "h264" && h264_monochrome_in_annex_b(prefix)};
        }
    }
    platform::ProcessOutput output;
    // Without the stream analysis first; with it where FFmpeg fails without
    for (const bool analysed : {false, true}) {
        try {
            // Seconds even for 4K from a slow disk, more on a busy PC; a file whose
            // packets are never marked as key frames would be read to its end,
            // which the limit stops.
            output = platform::run_program(film_grain_scan_command(ffmpeg, info, analysed), std::chrono::seconds(30),
                                           {}, [&cancel] { return cancel.cancelled(); });
        } catch (const platform::ProcessError& error) {
            logger.warning("Looking for film grain in " + platform::path_text(info.path.filename()) + ": " +
                           error.what());
            return {};  // no FFmpeg to run: unknown, as for a failed reading
        }
        if (output.stopped) {
            throw Cancelled();
        }
        if (output.timed_out || output.exit_code == 0) {
            break;
        }
    }
    // Only the exit code: FFmpeg's VVC parser logs errors for --fga 3's
    // messages while the copy itself is fine.
    if (output.timed_out || output.exit_code != 0) {
        logger.warning("Looking for film grain in " + platform::path_text(info.path.filename()) +
                       (output.timed_out ? " took too long" : " failed"));
        return {};
    }
    if (codec == "av1") {
        return {film_grain_in_av1(output.standard_output), false};
    }
    return {film_grain_in_annex_b(output.standard_output, codec),
            codec == "h264" && h264_monochrome_in_annex_b(output.standard_output),
            codec == "vvc" && palette_in_header_trace(output.standard_error)};
}

}  // namespace vml
