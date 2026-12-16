// Intel's part of software/planar_pictures.h: the crops of the packed 4:2:2 and
// 4:4:4 pictures its decoder gives (YUY2, Y210, AYUV, Y410).

#pragma once

#include <cstddef>
#include <cstdint>

#include "gpu_frames.h"
#include "software/planar_pictures.h"

namespace {

// The crop `p` asks for of a packed picture of ChromaFormat `chroma`, whose first Y, U and V are at `plane`, rows
// `pitch` bytes apart: 4:2:2 as YUY2 or Y210 (Y U Y V), or 8-bit 4:4:4 as AYUV (V U Y A). 16-bit samples lie
// `shift` bits up.
CroppedPicture crop_packed(const Params &p, const uint8_t *const plane[3], size_t pitch, int chroma,
                           int shift) {
    const ptrdiff_t row = static_cast<ptrdiff_t>(pitch);
    const int sample = p.bit_depth > 8 ? 2 : 1;
    CroppedPicture crop{{}, {row, row, row}, chroma, {}, {shift, shift, shift}};
    for (int c = 0; c < 3; c++) {
        // A pixel's 4 samples in 4:4:4; in 4:2:2 a pair's, two of them Y
        crop.step[c] = (chroma == CHROMA_444 || c ? 4 : 2) * sample;
        const ptrdiff_t x = c ? chroma_columns(p.crop_x, chroma) : p.crop_x;
        crop.plane[c] = plane[c] + p.crop_y * row + x * crop.step[c];
    }
    return crop;
}

// The crop `p` asks for of a Y410 picture at `first` (10-bit 4:4:4, a pixel's U, Y and V in 32 bits, from the lowest),
// unpacked into `dst`: the luma, then with `chroma` U and V, packed, samples shifted left by `up`.
void unpack_y410(const Params &p, const uint8_t *first, size_t pitch, bool chroma, int up,
                 uint16_t *dst) {
    const size_t w = p.crop_w, h = p.crop_h;
    for (size_t row = 0; row < h; row++) {
        const uint32_t *src = reinterpret_cast<const uint32_t *>(first + (p.crop_y + row) * pitch) + p.crop_x;
        uint16_t *y = dst + row * w, *u = y + w * h, *v = u + w * h;
        for (size_t i = 0; i < w; i++) y[i] = static_cast<uint16_t>((src[i] >> 10 & 1023) << up);
        if (!chroma) continue;
        for (size_t i = 0; i < w; i++) u[i] = static_cast<uint16_t>((src[i] & 1023) << up);
        for (size_t i = 0; i < w; i++) v[i] = static_cast<uint16_t>((src[i] >> 20 & 1023) << up);
    }
}

// unpack_y410's U and V alone, each packed at its own place.
void unpack_y410_chroma(const Params &p, const uint8_t *first, size_t pitch, int up, uint16_t *u, uint16_t *v) {
    const size_t w = p.crop_w, h = p.crop_h;
    for (size_t row = 0; row < h; row++, u += w, v += w) {
        const uint32_t *src = reinterpret_cast<const uint32_t *>(first + (p.crop_y + row) * pitch) + p.crop_x;
        for (size_t i = 0; i < w; i++) u[i] = static_cast<uint16_t>((src[i] & 1023) << up);
        for (size_t i = 0; i < w; i++) v[i] = static_cast<uint16_t>((src[i] >> 20 & 1023) << up);
    }
}

// The picture unpack_y410 made at `planes` with `up` 0.
CroppedPicture unpacked_picture(const Params &p, const uint16_t *planes, bool chroma) {
    const uint8_t *y = reinterpret_cast<const uint8_t *>(planes);
    const ptrdiff_t row = static_cast<ptrdiff_t>(p.crop_w) * 2, plane = chroma ? row * p.crop_h : 0;
    return {{y, y + plane, y + 2 * plane}, {row, row, row}, CHROMA_444, {2, 2, 2}, {}};
}

}  // namespace
