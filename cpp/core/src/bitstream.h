// Reading the bytes of a video's stream: H.264's, HEVC's and VVC's NAL units after their start codes (Annex B), SEI
// messages, and the numbers of their headers and AV1's and AV2's. Private to vml_core. A damaged or cut stream ends a
// reading early; nothing here reads past the bytes it is given.
//
// Not here: NAL units after length fields (RawKeyframes::add_packet, native_decoder.cpp), and the OBUs of AV1
// (film_grain_detect.cpp) and AV2 (av2_stream.cpp), whose sizes stand in different places.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "vml/h264.h"
#include "vml/hevc.h"
#include "vml/vvc.h"

namespace vml::bitstream {

using Bytes = std::span<const std::uint8_t>;

inline Bytes bytes_of(std::string_view text) {
    return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

enum class NalCodec { h264, hevc, vvc };

// The codec by FFmpeg's name for it; nothing for one whose stream has no NAL units.
inline std::optional<NalCodec> nal_codec(std::string_view name) {
    return name == "h264"   ? std::optional(NalCodec::h264)
           : name == "hevc" ? std::optional(NalCodec::hevc)
           : name == "vvc"  ? std::optional(NalCodec::vvc)
                            : std::nullopt;
}

// Whether a unit of this type holds a slice of a picture.
constexpr bool is_slice(NalCodec codec, int type) {
    return codec == NalCodec::h264   ? type == h264_unit::slice || type == h264_unit::idr_slice
           : codec == NalCodec::hevc ? type <= hevc_unit::last_picture
                                     : type <= vvc_unit::last_picture;
}

// Where a search for a start code ended: at one, or, with none found, where to go on once more bytes follow.
struct StartCode {
    std::size_t at = 0;
    bool found = false;
};

// The next start code (00 00 01) from `at` on that has `after` more bytes behind it.
inline StartCode find_start_code(Bytes bytes, std::size_t at, std::size_t after) {
    const std::size_t needed = 3 + after;
    // A byte in three is looked at where none is near: a third byte above 1 rules out a start code at any of the
    // three places that would need it to be 00 or 01; a nonzero second byte, at the first two.
    while (at + needed <= bytes.size()) {
        if (bytes[at + 2] > 1) {
            at += 3;
        } else if (bytes[at + 1] != 0) {
            at += 2;
        } else if (bytes[at] != 0 || bytes[at + 2] != 1) {
            at += 1;
        } else {
            return {at, true};
        }
    }
    return {at, false};
}

// One NAL unit of a packet.
struct NalUnit {
    std::size_t at = 0;  // its header's first byte, after its start code
    int type = 0;
    int layer = 0;  // always 0 in H.264
};

// Whether the unit at `at` has two bytes left before the zeros that end it. A start code right after another, or after
// one byte, leaves no unit: read as a header, the next start code's zeros would be a slice (VVC's type 0).
inline bool holds_two_bytes(Bytes packet, std::size_t at) {
    const std::size_t zeros = at + (packet[at] != 0 ? 1 : 0);
    std::size_t next = zeros;
    while (next < packet.size() && packet[next] == 0) {
        ++next;
    }
    const bool starts_the_next = next < packet.size() && packet[next] == 1 && next - zeros >= 2;
    return next < packet.size() && !starts_the_next;
}

// Calls `visit(unit)` for each NAL unit of two bytes or more in `packet`, in order, until it returns false. Where a
// unit ends is not looked for (unit_bytes does), so stopping at a picture's first slice leaves the rest of a large
// packet unread.
template <typename Visit>
void for_each_nal_unit(Bytes packet, NalCodec codec, Visit&& visit) {
    for (StartCode code = find_start_code(packet, 0, 2); code.found; code = find_start_code(packet, code.at + 3, 2)) {
        const std::size_t at = code.at + 3;
        if (!holds_two_bytes(packet, at)) {
            continue;
        }
        const std::uint8_t first = packet[at];
        const std::uint8_t second = packet[at + 1];
        NalUnit unit{at, h264_unit::type_of(first), 0};
        if (codec == NalCodec::hevc) {
            unit = {at, hevc_unit::type_of(first), hevc_unit::layer_of(first, second)};
        } else if (codec == NalCodec::vvc) {
            unit = {at, vvc_unit::type_of(second), vvc_unit::layer_of(first)};
        }
        if (!visit(unit)) {
            return;
        }
    }
}

// `unit`'s bytes, its header included, without the zeros before the next start code or the packet's end.
inline Bytes unit_bytes(Bytes packet, const NalUnit& unit) {
    const StartCode next = find_start_code(packet, unit.at, 0);
    std::size_t end = next.found ? next.at : packet.size();
    while (end > unit.at && packet[end - 1] == 0) {
        --end;
    }
    return packet.subspan(unit.at, end - unit.at);
}

// The type of a packet's picture: its first slice on the base layer.
inline std::optional<int> base_layer_picture(Bytes packet, NalCodec codec) {
    std::optional<int> picture;
    for_each_nal_unit(packet, codec, [&](const NalUnit& unit) {
        if (is_slice(codec, unit.type) && unit.layer == 0) {
            picture = unit.type;
        }
        return !picture.has_value();
    });
    return picture;
}

// A NAL unit's payload without its emulation prevention bytes (the 3 in each 00 00 03).
inline std::vector<std::uint8_t> without_emulation_prevention(Bytes payload) {
    std::vector<std::uint8_t> rbsp;
    rbsp.reserve(payload.size());
    int zeros = 0;
    for (const std::uint8_t byte : payload) {
        if (zeros >= 2 && byte == 3) {
            zeros = 0;
            continue;
        }
        rbsp.push_back(byte);
        zeros = byte == 0 ? zeros + 1 : 0;
    }
    return rbsp;
}

// Calls `visit(type, payload)` for each message of an SEI NAL unit (`rbsp`: its payload without emulation prevention
// bytes) until it returns false. A message whose size runs past the end ends the reading: the rest cannot be trusted.
template <typename Visit>
void for_each_sei_message(Bytes rbsp, Visit&& visit) {
    std::size_t at = 0;
    // A value coded as 255s and a last byte (payloadType, payloadSize); nothing where it is cut short.
    const auto coded = [&]() -> std::optional<std::size_t> {
        std::size_t value = 0;
        while (at < rbsp.size() && rbsp[at] == 0xFF) {
            value += 255;
            ++at;
        }
        return at < rbsp.size() ? std::optional(value + rbsp[at++]) : std::nullopt;
    };
    // Messages until only rbsp_trailing_bits (0x80) are left.
    while (at < rbsp.size() && !(at + 1 == rbsp.size() && rbsp[at] == 0x80)) {
        const std::optional<std::size_t> type = coded();
        const std::optional<std::size_t> size = type ? coded() : std::nullopt;
        if (!size || *size > rbsp.size() - at || !visit(*type, rbsp.subspan(at, *size))) {
            return;
        }
        at += *size;
    }
}

// The bits of a header, most significant first. Reading past its end sets `overrun` and gives zeros.
class BitReader {
public:
    explicit BitReader(Bytes bytes) : bytes_(bytes) {}

    std::uint32_t read(unsigned count) {
        std::uint32_t value = 0;
        for (unsigned i = 0; i < count; ++i) {
            const std::size_t byte = position_ / 8;
            if (byte >= bytes_.size()) {
                overrun = true;
                return 0;
            }
            value = (value << 1) | ((bytes_[byte] >> (7 - position_ % 8)) & 1U);
            ++position_;
        }
        return value;
    }
    void skip(unsigned count) { position_ += count; }
    // Whether every bit left is a zero.
    bool rest_is_zero() {
        while (position_ < bytes_.size() * 8) {
            if (read(1) != 0) {
                return false;
            }
        }
        return !overrun;
    }
    // AV1's uvlc(): leading zeros, a one, then that many bits (none from 32
    // zeros on).
    void skip_uvlc() {
        unsigned zeros = 0;
        while (!overrun && read(1) == 0) {
            ++zeros;
        }
        if (zeros < 32) {
            skip(zeros);
        }
    }
    // H.264's ue(v), the same code: 2^zeros - 1 plus the bits after the one
    // (32 zeros or more, which no valid stream has, read as an overrun).
    std::uint32_t read_ue() {
        unsigned zeros = 0;
        while (!overrun && read(1) == 0) {
            ++zeros;
        }
        if (zeros >= 32) {
            overrun = true;
            return 0;
        }
        return (std::uint32_t{1} << zeros) - 1 + read(zeros);
    }
    bool overrun = false;

private:
    Bytes bytes_;
    std::size_t position_ = 0;
};

// A LEB128 number at the start of `bytes` (at most 8 of them, as AV1 and AV2 allow): its value and its length, or
// nothing where it runs past the end or is too long.
inline std::optional<std::pair<std::uint64_t, std::size_t>> leb128(Bytes bytes) {
    std::uint64_t value = 0;
    for (std::size_t i = 0; i < bytes.size() && i < 8; i++) {
        value |= static_cast<std::uint64_t>(bytes[i] & 0x7f) << (7 * i);
        if (!(bytes[i] & 0x80)) {
            return std::pair{value, i + 1};
        }
    }
    return std::nullopt;
}

}  // namespace vml::bitstream
