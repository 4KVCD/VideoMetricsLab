// H.264/HEVC/VVC Annex B NAL unit parsing: recovery points, clean random-access
// detection, keyframe classification, and avcC parameter-set extraction (annex_b.h).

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
            return false;  // only SEIs preceding the first slice apply to this picture
        }
        if (unit.type != h264_unit::sei) {
            return true;
        }
        bool found = false;
        const std::vector<std::uint8_t> rbsp = without_emulation_prevention(unit_bytes(packet, unit).subspan(1));
        for_each_sei_message(rbsp, [&](std::size_t type, Bytes message) {
            if (type != recovery_point) {
                return type != 0x80;  // 0x80 marks rbsp_trailing_bits at end of SEI payload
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
    std::optional<int> slice;  // first slice NAL type on any layer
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

// Classification of the first slice in an H.264 packet.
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
        // Parse H.264 slice header (7.3.3: first_mb_in_slice, slice_type): I (2, 7) or SI (4, 9).
        // Only the first 16 bytes are needed, avoiding copying large slice payloads.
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
            end = unit.at - 3;  // exclude slice's 3-byte start code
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
        return extradata;  // already Annex B (raw or MPEG-TS)
    }
    // Parse ISO 14496-15 avcC: 5-byte header, then SPS list (count in low 5 bits)
    // and PPS list (8-bit count), each entry prefixed by a 2-byte big-endian length.
    if (extradata.size() < 6 || extradata[0] != 1) {
        return {};
    }
    std::vector<unsigned char> sets;
    std::size_t at = 5;
    for (const int count_mask : {0x1F, 0xFF}) {  // SPS list, then PPS list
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

int nal_length_size(std::string_view codec, std::span<const std::uint8_t> extradata) {
    int length_bytes = 0;
    if (codec == "h264") {
        if (extradata.size() < 5 || extradata[0] != 1) {
            return 0;
        }
        length_bytes = (extradata[4] & 3) + 1;
    } else if (codec == "hevc") {
        if (extradata.size() < 23 || extradata[0] != 1) {
            return 0;
        }
        length_bytes = (extradata[21] & 3) + 1;
    } else if (codec == "vvc") {
        if (extradata.size() < 5 || is_annex_b(extradata)) {
            return 0;
        }
        length_bytes = ((extradata[0] >> 1) & 3) + 1;
    } else {
        return 0;
    }
    return length_bytes == 3 ? 0 : length_bytes;
}

bool length_prefixed_to_annex_b(std::span<const std::uint8_t> packet, int length_bytes, std::vector<std::uint8_t>& out,
                                std::size_t max_output_size) {
    if (length_bytes <= 0 || length_bytes == 3 || length_bytes > 4) {
        return false;
    }
    const std::size_t prefix = static_cast<std::size_t>(length_bytes);
    std::size_t at = 0;
    while (at < packet.size()) {
        if (packet.size() - at < prefix) {
            return false;
        }
        std::size_t length = 0;
        for (std::size_t byte = 0; byte < prefix; ++byte) {
            length = (length << 8) | packet[at + byte];
        }
        at += prefix;
        if (length == 0 || length > packet.size() - at) {
            return false;
        }
        if (max_output_size < 4 || length > max_output_size || out.size() > max_output_size - length ||
            out.size() + length > max_output_size - 4) {
            return false;
        }
        out.insert(out.end(), {0, 0, 0, 1});
        out.insert(out.end(), packet.data() + at, packet.data() + at + length);
        at += length;
    }
    return true;
}

}  // namespace vml
