// H.264's NAL units read from an Annex B packet (annex_b.h): its
// recovery points, whether a picture opens cleanly, what kind of keyframe a
// packet holds, and the parameter sets of a configuration.

#include "vml/annex_b.h"

#include <algorithm>
#include <cstdint>
#include <cstring>

#include "bitstream.h"
#include "packet_reader.h"

namespace vml {

using namespace bitstream;
using namespace frames_parts;

bool h264_exact_recovery_point(const std::vector<std::uint8_t>& packet) {
    constexpr std::size_t recovery_point = 6;
    bool exact = false;
    for_each_nal_unit(packet, NalCodec::h264, [&](const NalUnit& unit) {
        if (unit.type == h264_unit::slice || unit.type == h264_unit::idr_slice) {
            return false;  // only an SEI before the picture's first slice is its own
        }
        if (unit.type != h264_unit::sei) {
            return true;
        }
        bool found = false;
        const std::vector<std::uint8_t> rbsp = without_emulation_prevention(unit_bytes(packet, unit).subspan(1));
        for_each_sei_message(rbsp, [&](std::size_t type, Bytes message) {
            if (type != recovery_point) {
                return type != 0x80;  // taken for the trailing bits, which end the messages
            }
            found = true;
            BitReader bits(message);
            const std::uint32_t frames = bits.read_ue();
            const std::uint32_t exact_match = bits.read(1);
            const std::uint32_t broken_link = bits.read(1);
            exact = !bits.overrun && frames == 0 && exact_match == 1 && broken_link == 0;
            return false;
        });
        return !found;
    });
    return exact;
}

std::string keyframe_kind(std::string_view codec, const std::vector<std::uint8_t>& packet) {
    const std::optional<NalCodec> units = nal_codec(codec);
    if (!units) {
        return "keyframe";
    }
    std::optional<int> slice;  // the picture's first, on any layer
    for_each_nal_unit(packet, *units, [&](const NalUnit& unit) {
        if (is_slice(*units, unit.type)) {
            slice = unit.type;
        }
        return !slice.has_value();
    });
    if (!slice) {
        return "other";
    }
    switch (*units) {
        case NalCodec::h264:
            return *slice == h264_unit::idr_slice ? "idr" : h264_opens_cleanly(packet) ? "recovery_point" : "other";
        case NalCodec::hevc:
            return *slice >= hevc_unit::first_random_access && *slice < hevc_unit::first_idr ? "bla"
                   : *slice >= hevc_unit::first_idr && *slice < hevc_unit::cra               ? "idr"
                   : *slice == hevc_unit::cra                                                ? "cra"
                                                                                             : "other";
        case NalCodec::vvc:
            return *slice == vvc_unit::idr_w_radl || *slice == vvc_unit::idr_n_lp ? "idr"
                   : *slice == vvc_unit::cra                                      ? "cra"
                   : *slice == vvc_unit::gdr                                      ? "gdr"
                                                                                  : "other";
    }
    return "other";
}

namespace {

// The first slice of an H.264 packet's picture.
struct FirstSlice {
    bool idr = false;
    bool intra = false;
};

FirstSlice h264_first_slice(Bytes packet) {
    FirstSlice first;
    for_each_nal_unit(packet, NalCodec::h264, [&](const NalUnit& unit) {
        if (unit.type == h264_unit::idr_slice) {
            first = {.idr = true, .intra = true};
            return false;
        }
        if (unit.type != h264_unit::slice) {
            return true;
        }
        // Its first slice's type (7.3.3: first_mb_in_slice, then slice_type): I (2, 7) or SI (4, 9). In its first
        // bytes, so that the rest of a large slice is not read.
        constexpr std::size_t header_bytes = 16;
        const Bytes start = packet.first(std::min(packet.size(), unit.at + 1 + header_bytes));
        const std::vector<std::uint8_t> rbsp = without_emulation_prevention(unit_bytes(start, unit).subspan(1));
        BitReader bits(rbsp);
        bits.read_ue();
        const std::uint32_t slice_type = bits.read_ue();
        first.intra = !bits.overrun && (slice_type % 5 == 2 || slice_type % 5 == 4);
        return false;
    });
    return first;
}

}  // namespace

bool h264_i_picture(std::span<const std::uint8_t> packet) { return h264_first_slice(packet).intra; }

bool h264_idr_picture(std::span<const std::uint8_t> packet, int length_bytes) {
    if (length_bytes == 0) {
        return h264_first_slice(packet).idr;
    }
    const auto prefix = static_cast<std::size_t>(length_bytes);
    while (packet.size() > prefix) {
        std::size_t length = 0;
        for (const std::uint8_t byte : packet.first(prefix)) {
            length = length << 8 | byte;
        }
        packet = packet.subspan(prefix);
        const int type = h264_unit::type_of(packet.front());
        if (length == 0 || length > packet.size() || type == h264_unit::slice) {
            return false;
        }
        if (type == h264_unit::idr_slice) {
            return true;
        }
        packet = packet.subspan(length);
    }
    return false;
}

std::span<const std::uint8_t> h264_sets_before_picture(std::span<const std::uint8_t> packet) {
    bool sps = false;
    std::size_t end = packet.size();
    for_each_nal_unit(packet, NalCodec::h264, [&](const NalUnit& unit) {
        if (unit.type == h264_unit::slice || unit.type == h264_unit::idr_slice) {
            end = unit.at - 3;  // its start code
            return false;
        }
        sps = sps || unit.type == h264_unit::sps;
        return true;
    });
    return sps ? packet.first(end) : std::span<const std::uint8_t>();
}

bool h264_opens_cleanly(const std::vector<std::uint8_t>& packet) {
    const FirstSlice first = h264_first_slice(packet);
    return first.idr || (first.intra && h264_exact_recovery_point(packet));
}

std::vector<unsigned char> h264_parameter_sets(const std::vector<unsigned char>& extradata) {
    if (is_annex_b(extradata)) {
        return extradata;  // a raw or MPEG-TS stream's
    }
    // avcC (ISO 14496-15): version 1, profile, compatibility, level, length
    // size; then a count of SPS (low 5 bits), each a 2-byte length and its
    // bytes; then a count of PPS, each the same.
    if (extradata.size() < 6 || extradata[0] != 1) {
        return {};
    }
    std::vector<unsigned char> sets;
    std::size_t at = 5;
    for (const int count_mask : {0x1F, 0xFF}) {  // the SPS, then the PPS
        if (at >= extradata.size()) {
            return {};
        }
        const int count = extradata[at++] & count_mask;
        for (int i = 0; i < count; ++i) {
            if (at + 2 > extradata.size()) {
                return {};
            }
            const std::size_t size = std::size_t{extradata[at]} << 8 | extradata[at + 1];
            at += 2;
            if (size == 0 || at + size > extradata.size()) {
                return {};
            }
            sets.insert(sets.end(), {0, 0, 0, 1});
            sets.insert(sets.end(), extradata.begin() + static_cast<std::ptrdiff_t>(at),
                        extradata.begin() + static_cast<std::ptrdiff_t>(at + size));
            at += size;
        }
    }
    return sets;
}

}  // namespace vml
