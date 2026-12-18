// Bounds-checked Annex B NAL unit, SEI message, Exp-Golomb, and LEB128 readers
// for H.264, HEVC, VVC, AV1, and AV2. Private to vml_core.
// (Length-prefixed NALs live in native_decoder.cpp; AV1/AV2 OBU framing lives
// in film_grain_detect.cpp and av2_stream.cpp.)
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

// Maps FFmpeg codec name to NalCodec, or nullopt for non-NAL codecs.
inline std::optional<NalCodec> nal_codec(std::string_view name) {
    return name == "h264"   ? std::optional(NalCodec::h264)
           : name == "hevc" ? std::optional(NalCodec::hevc)
           : name == "vvc"  ? std::optional(NalCodec::vvc)
                            : std::nullopt;
}

// True if `type` is a VCL picture slice NAL unit for `codec`.
constexpr bool is_slice(NalCodec codec, int type) {
    return codec == NalCodec::h264   ? type == h264_unit::slice || type == h264_unit::idr_slice
           : codec == NalCodec::hevc ? type <= hevc_unit::last_picture
                                     : type <= vvc_unit::last_picture;
}

// Result of searching for an Annex B start code (`at` = position found or resume offset).
struct StartCode {
    std::size_t at = 0;
    bool found = false;
};

// Finds the next 3-byte Annex B start code (00 00 01) at or after `at` with at
// least `after` trailing bytes available.
inline StartCode find_start_code(Bytes bytes, std::size_t at, std::size_t after) {
    const std::size_t needed = 3 + after;
    // Boyer-Moore-style 3-byte stride: byte[at+2] > 1 skips 3, byte[at+1] != 0 skips 2.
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

// Parsed Annex B NAL unit location and header fields.
struct NalUnit {
    std::size_t at = 0;  // offset of first header byte (immediately after 00 00 01)
    int type = 0;
    int layer = 0;       // always 0 for H.264
};

// True if at least 2 non-padding header bytes exist at `at` before the next start
// code (prevents reading trailing zero bytes as a VVC type-0 slice header).
inline bool holds_two_bytes(Bytes packet, std::size_t at) {
    const std::size_t zeros = at + (packet[at] != 0 ? 1 : 0);
    std::size_t next = zeros;
    while (next < packet.size() && packet[next] == 0) {
        ++next;
    }
    const bool starts_the_next = next < packet.size() && packet[next] == 1 && next - zeros >= 2;
    return next < packet.size() && !starts_the_next;
}

// Iterates Annex B NAL units (>=2 bytes) in `packet` until `visit(unit)` returns
// false. Does not scan for unit ends unless unit_bytes() is called.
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

// Returns `unit`'s full bytes (header + payload), trimming trailing zeros before the next start code or EOF.
inline Bytes unit_bytes(Bytes packet, const NalUnit& unit) {
    const StartCode next = find_start_code(packet, unit.at, 0);
    std::size_t end = next.found ? next.at : packet.size();
    while (end > unit.at && packet[end - 1] == 0) {
        --end;
    }
    return packet.subspan(unit.at, end - unit.at);
}

// Returns the NAL type of the first base-layer (layer 0) picture slice in `packet`, or nullopt.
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

// Removes emulation-prevention bytes (0x03 after 0x00 0x00) to produce RBSP bytes.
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

// Iterates SEI messages in an RBSP payload until `visit(type, payload)` returns
// false or a truncated message is encountered.
template <typename Visit>
void for_each_sei_message(Bytes rbsp, Visit&& visit) {
    std::size_t at = 0;
    // Reads ff_byte-summed SEI payloadType / payloadSize, or nullopt on truncation.
    const auto coded = [&]() -> std::optional<std::size_t> {
        std::size_t value = 0;
        while (at < rbsp.size() && rbsp[at] == 0xFF) {
            value += 255;
            ++at;
        }
        return at < rbsp.size() ? std::optional(value + rbsp[at++]) : std::nullopt;
    };
    // Stop at rbsp_trailing_bits (0x80).
    while (at < rbsp.size() && !(at + 1 == rbsp.size() && rbsp[at] == 0x80)) {
        const std::optional<std::size_t> type = coded();
        const std::optional<std::size_t> size = type ? coded() : std::nullopt;
        if (!size || *size > rbsp.size() - at || !visit(*type, rbsp.subspan(at, *size))) {
            return;
        }
        at += *size;
    }
}

// MSB-first bit reader; reading past EOF sets `overrun` and returns 0.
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
    // True if all remaining bits in the buffer are zero.
    bool rest_is_zero() {
        while (position_ < bytes_.size() * 8) {
            if (read(1) != 0) {
                return false;
            }
        }
        return !overrun;
    }
    // Skips an AV1 uvlc() value (leading zeros, 1 bit, then `zeros` value bits).
    void skip_uvlc() {
        unsigned zeros = 0;
        while (!overrun && read(1) == 0) {
            ++zeros;
        }
        if (zeros < 32) {
            skip(zeros);
        }
    }
    // Reads an unsigned Exp-Golomb ue(v) value (flags overrun for >=32 leading zeros).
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

// Decodes an unsigned LEB128 integer (up to 8 bytes per AV1/AV2), returning
// (value, bytes_consumed) or nullopt on truncation/overflow.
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
