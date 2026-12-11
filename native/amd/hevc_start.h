// The first picture AMF's HEVC decoder is given, marked as the start of the stream.
//
// A stream can start at a CRA picture: a seek to a --frames range lands on one, and a cut film can begin with one. A
// picture's slices carry only the low bits of its place in display order (its picture order count; often 8 bits). At
// the first picture of a stream, a decoder takes the high bits as 0 (H.265, 8.3.1). After a first picture that is a CRA
// picture with its low bits in the upper half (128 to 255 of 256), AMF's decoder can give pictures out of display order
// where the low bits next pass 0: 257 before 256 (Radeon 780M, driver 32.0.32029.2010). The app then finds a picture
// missing (PictureChecks). After a BLA picture AMF gives them in order.
//
// A BLA picture is a CRA picture at which a stream was joined, and H.265 has a decoder treat a stream's first CRA
// picture as it does a BLA picture (NoRaslOutputFlag, 8.1.3). Only the type in the slices' NAL unit headers differs:
// the same pictures are decoded.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace hevc_start {

constexpr int kLastPictureType = 31;  // NAL units of types 0 to 31 are slices
constexpr int kBlaWithLeading = 16;   // BLA_W_LP: leading pictures of either kind may follow, as after a CRA picture
constexpr int kCra = 21;

// The first NAL unit's header at or after `from` in the Annex B packet, or null.
inline uint8_t *next_unit(uint8_t *from, const uint8_t *end) {
    while (end - from > 3) {
        uint8_t *one = static_cast<uint8_t *>(memchr(from + 2, 1, static_cast<size_t>(end - from - 3)));
        if (!one) return nullptr;
        if (one[-1] == 0 && one[-2] == 0) return one + 1;
        from = one - 1;
    }
    return nullptr;
}

// Marks the packet's picture as a BLA picture if it is a CRA picture. False if the packet has no picture.
inline bool mark_cra_as_bla(uint8_t *packet, size_t size) {
    const uint8_t *end = packet + size;
    bool picture = false;
    for (uint8_t *unit = next_unit(packet, end); unit; unit = next_unit(unit, end)) {
        const int type = *unit >> 1 & 0x3f;
        if (type > kLastPictureType) continue;
        if (type != kCra) return true;  // a picture's slices are all of one type: the rest is not read
        *unit = static_cast<uint8_t>((*unit & 0x81) | kBlaWithLeading << 1);
        picture = true;
    }
    return picture;
}

// What AMF has been given of a stream: only the first picture is its start. A CRA picture marked later on would lose
// the leading pictures after it.
struct StreamStart {
    bool picture_given = false;

    void mark(uint8_t *packet, size_t size) {
        if (!picture_given) picture_given = mark_cra_as_bla(packet, size);
    }
};

}  // namespace hevc_start
