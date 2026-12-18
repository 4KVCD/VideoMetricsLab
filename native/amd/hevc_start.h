// Rewrites an HEVC stream's leading CRA picture to BLA_W_LP before feeding it to AMF.
//
// Seeking to a `--frames` range or opening a cut file can start on a CRA picture whose low POC bits fall in
// the upper half (128..255 of 256). Per H.265 8.3.1, the decoder sets high POC bits to 0 on the first picture,
// and on Radeon 780M (driver 32.0.32029.2010) AMF can then output pictures out of display order at the next
// POC wrap (e.g. 257 before 256), triggering a missing-frame error in `PictureChecks`.
//
// Per H.265 8.1.3, a stream's first CRA picture has the same `NoRaslOutputFlag` semantics as a BLA_W_LP
// picture; rewriting only the NAL unit type in slice headers fixes AMF's reordering without changing decoded frames.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace hevc_start {

constexpr int kLastPictureType = 31;  // NAL unit types 0..31 are VCL slice segments.
constexpr int kBlaWithLeading = 16;   // BLA_W_LP: allows leading pictures just like CRA.
constexpr int kCra = 21;

// Returns a pointer to the first NAL unit header at or after `from` in an Annex B packet, or nullptr.
inline uint8_t *next_unit(uint8_t *from, const uint8_t *end) {
    while (end - from > 3) {
        uint8_t *one = static_cast<uint8_t *>(memchr(from + 2, 1, static_cast<size_t>(end - from - 3)));
        if (!one) return nullptr;
        if (one[-1] == 0 && one[-2] == 0) return one + 1;
        from = one - 1;
    }
    return nullptr;
}

// Rewrites CRA slice headers in `packet` to BLA_W_LP. Returns true if the packet contained any VCL slice.
inline bool mark_cra_as_bla(uint8_t *packet, size_t size) {
    const uint8_t *end = packet + size;
    bool picture = false;
    for (uint8_t *unit = next_unit(packet, end); unit; unit = next_unit(unit, end)) {
        const int type = *unit >> 1 & 0x3f;
        if (type > kLastPictureType) continue;
        if (type != kCra) return true;  // All slices of a picture share one NAL type, so no need to scan further.
        *unit = static_cast<uint8_t>((*unit & 0x81) | kBlaWithLeading << 1);
        picture = true;
    }
    return picture;
}

// Tracks stream start for AMF so only the first picture is rewritten (rewriting a later CRA would drop its RASL frames).
struct StreamStart {
    bool picture_given = false;

    void mark(uint8_t *packet, size_t size) {
        if (!picture_given) picture_given = mark_cra_as_bla(packet, size);
    }
};

}  // namespace hevc_start
