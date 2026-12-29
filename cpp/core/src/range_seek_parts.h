// Packet-level range-seek rules. Neither the reader nor a decoder is needed
// to decide whether the first packet can start a comparison.
#pragma once

#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

#include "bitstream.h"
#include "vml/annex_b.h"
#include "vml/film_grain_detect.h"

namespace vml::frames_parts {

enum class SeekOpening { intra, h264, hevc, vvc, av1 };

// Both the early refusal and the packet check use this list.
inline std::optional<SeekOpening> seek_opening(std::string_view codec) {
    if (codec == "prores" || codec == "dnxhd") return SeekOpening::intra;
    if (codec == "h264") return SeekOpening::h264;
    if (codec == "hevc") return SeekOpening::hevc;
    if (codec == "vvc") return SeekOpening::vvc;
    if (codec == "av1") return SeekOpening::av1;
    return std::nullopt;
}

// The first picture must be on the timestamp grid at or before the requested
// decode start. HEVC and VVC must also open on the base layer. LeadingPictures
// handles any following RASL pictures.
inline bool accepts_landing(std::string_view codec, const std::vector<std::uint8_t>& packet,
                            long long landed, long long decode_start) {
    if (landed < 0 || landed > decode_start) return false;
    const auto opening = seek_opening(codec);
    if (!opening) return false;
    switch (*opening) {
        case SeekOpening::intra: return true;
        case SeekOpening::h264: return h264_opens_cleanly(packet);  // IDR or exact recovery point
        case SeekOpening::av1:
            return av1_opens_with_shown_key_frame(
                std::string_view(reinterpret_cast<const char*>(packet.data()), packet.size()));
        case SeekOpening::hevc: {
            const auto picture = bitstream::base_layer_picture(packet, bitstream::NalCodec::hevc);
            return picture && *picture >= hevc_unit::first_random_access && *picture <= hevc_unit::cra;
        }
        case SeekOpening::vvc: {
            const auto picture = bitstream::base_layer_picture(packet, bitstream::NalCodec::vvc);
            return picture && *picture >= vvc_unit::idr_w_radl && *picture <= vvc_unit::cra;
        }
    }
    return false;
}

}  // namespace vml::frames_parts
