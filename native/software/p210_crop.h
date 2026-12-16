// VideoToolbox's part of planar_pictures.h: the crop of a P210 picture.

#pragma once

#include <cstddef>
#include <cstdint>

#include "gpu_frames.h"
#include "software/planar_pictures.h"

namespace {

// The crop `p` asks for of a P210 picture: 4:2:2, the luma at `y`, U and V
// interleaved at `uv`, rows `pitch` bytes apart, 10-bit samples in the top bits.
CroppedPicture crop_p210(const Params &p, const uint8_t *y, const uint8_t *uv, size_t pitch) {
    const ptrdiff_t row = static_cast<ptrdiff_t>(pitch);
    const uint8_t *u = uv + p.crop_y * row + p.crop_x / 2 * 4;
    return {{y + p.crop_y * row + p.crop_x * 2, u, u + 2}, {row, row, row}, CHROMA_422, {2, 4, 4}, {6, 6, 6}};
}

}  // namespace
