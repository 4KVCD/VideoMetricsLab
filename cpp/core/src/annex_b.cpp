// H.264's NAL units read from an Annex B packet (annex_b.h): its
// recovery points, whether a picture opens cleanly, what kind of keyframe a
// packet holds, and the parameter sets of a configuration.

#include "vml/annex_b.h"

#include <algorithm>
#include <cstdint>
#include <cstring>

#include "packet_reader.h"

namespace vml {

using namespace frames_parts;

namespace {

// An H.264 NAL unit's payload (after its header byte) with its emulation prevention bytes taken out.
std::vector<std::uint8_t> rbsp_of(const std::uint8_t* data, std::size_t size) {
    std::vector<std::uint8_t> out;
    out.reserve(size);
    int zeros = 0;
    for (std::size_t i = 0; i < size; ++i) {
        if (zeros >= 2 && data[i] == 3) {
            zeros = 0;  // 00 00 03: the 03 is not the stream's
            continue;
        }
        zeros = data[i] == 0 ? zeros + 1 : 0;
        out.push_back(data[i]);
    }
    return out;
}

// Reads an RBSP's bits: fixed-width and Exp-Golomb. Past the end, reads fail (ok() false).
class BitReader {
public:
    explicit BitReader(const std::vector<std::uint8_t>& bytes) : bytes_(bytes) {}
    std::uint32_t bit() {
        if (at_ >= bytes_.size() * 8) {
            failed_ = true;
            return 0;
        }
        const std::uint32_t value = (bytes_[at_ / 8] >> (7 - at_ % 8)) & 1U;
        ++at_;
        return value;
    }
    std::uint32_t ue() {
        int zeros = 0;
        while (bit() == 0) {
            if (failed_ || ++zeros > 31) {
                failed_ = true;
                return 0;
            }
        }
        std::uint32_t value = 0;
        for (int i = 0; i < zeros; ++i) {
            value = (value << 1) | bit();
        }
        return (1U << zeros) - 1 + value;
    }
    bool ok() const { return !failed_; }

private:
    const std::vector<std::uint8_t>& bytes_;
    std::size_t at_ = 0;
    bool failed_ = false;
};

// The NAL units of an Annex B packet: each one's start (its header byte) and size.
std::vector<std::pair<std::size_t, std::size_t>> nal_units(const std::vector<std::uint8_t>& packet) {
    std::vector<std::size_t> starts;
    for (std::size_t at = 0; at + 3 <= packet.size(); ++at) {
        if (packet[at] == 0 && packet[at + 1] == 0 && packet[at + 2] == 1) {
            starts.push_back(at + 3);
            at += 2;
        }
    }
    std::vector<std::pair<std::size_t, std::size_t>> units;
    for (std::size_t i = 0; i < starts.size(); ++i) {
        std::size_t end = i + 1 < starts.size() ? starts[i + 1] - 3 : packet.size();
        while (end > starts[i] && packet[end - 1] == 0) {
            --end;  // the next start code's leading zero (00 00 00 01), or trailing zeros
        }
        if (end > starts[i]) {
            units.emplace_back(starts[i], end - starts[i]);
        }
    }
    return units;
}

}  // namespace

bool h264_exact_recovery_point(const std::vector<std::uint8_t>& packet) {
    constexpr int sei = 6, recovery_point = 6, h264_slice = 1, h264_idr = 5;
    for (const auto& [start, size] : nal_units(packet)) {
        const int type = packet[start] & 0x1f;
        if (type == h264_slice || type == h264_idr) {
            return false;  // only an SEI before the picture's first slice is its own
        }
        if (type != sei) {
            continue;
        }
        const std::vector<std::uint8_t> rbsp = rbsp_of(packet.data() + start + 1, size - 1);
        std::size_t at = 0;
        while (at < rbsp.size() && rbsp[at] != 0x80) {  // 0x80: the RBSP's trailing bits
            int payload_type = 0;
            while (at < rbsp.size() && rbsp[at] == 0xff) {
                payload_type += 255;
                ++at;
            }
            if (at >= rbsp.size()) {
                break;
            }
            payload_type += rbsp[at++];
            std::size_t payload_size = 0;
            while (at < rbsp.size() && rbsp[at] == 0xff) {
                payload_size += 255;
                ++at;
            }
            if (at >= rbsp.size()) {
                break;
            }
            payload_size += rbsp[at++];
            if (payload_size > rbsp.size() - at) {
                break;
            }
            if (payload_type == recovery_point) {
                const std::vector<std::uint8_t> payload(rbsp.begin() + static_cast<std::ptrdiff_t>(at),
                                                        rbsp.begin() + static_cast<std::ptrdiff_t>(at + payload_size));
                BitReader bits(payload);
                const std::uint32_t frames = bits.ue();
                const std::uint32_t exact = bits.bit();
                const std::uint32_t broken = bits.bit();
                return bits.ok() && frames == 0 && exact == 1 && broken == 0;
            }
            at += payload_size;
        }
    }
    return false;
}

std::string keyframe_kind(std::string_view codec, const std::vector<std::uint8_t>& packet) {
    if (codec != "h264" && codec != "hevc" && codec != "vvc") {
        return "keyframe";
    }
    for (const auto& [start, size] : nal_units(packet)) {
        if (codec == "h264") {
            const int type = packet[start] & 0x1f;
            if (type == 5) {
                return "idr";
            }
            if (type == 1) {  // the picture's first slice, not IDR
                return h264_opens_cleanly(packet) ? "recovery_point" : "other";
            }
        } else if (codec == "hevc") {
            const int type = (packet[start] >> 1) & 0x3f;
            if (type < 32) {  // the picture's first slice (VCL NAL unit)
                return type >= 16 && type <= 18   ? "bla"
                       : type == 19 || type == 20 ? "idr"
                       : type == 21               ? "cra"
                                                  : "other";
            }
        } else if (size >= 2) {  // VVC: the type is in the header's second byte
            const int type = packet[start + 1] >> 3;
            if (type < 12) {  // a slice (VCL NAL unit)
                return type == 7 || type == 8 ? "idr" : type == 9 ? "cra" : type == 10 ? "gdr" : "other";
            }
        }
    }
    return "other";
}

bool h264_opens_cleanly(const std::vector<std::uint8_t>& packet) {
    constexpr int h264_slice = 1, h264_idr = 5;
    for (const auto& [start, size] : nal_units(packet)) {
        const int type = packet[start] & 0x1f;
        if (type == h264_idr) {
            return true;
        }
        if (type == h264_slice) {
            // Its first slice's type (7.3.3: first_mb_in_slice, then slice_type): I (2, 7) or SI (4, 9).
            const std::vector<std::uint8_t> rbsp =
                rbsp_of(packet.data() + start + 1, std::min<std::size_t>(size - 1, 16));
            BitReader bits(rbsp);
            bits.ue();
            const std::uint32_t slice_type = bits.ue();
            const bool intra = bits.ok() && (slice_type % 5 == 2 || slice_type % 5 == 4);
            return intra && h264_exact_recovery_point(packet);
        }
    }
    return false;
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
