// VideoToolbox's part of planar_pictures.h: the crop of a 4:2:2 or 4:4:4
// picture of two planes.

#pragma once

#include <cstddef>
#include <cstdint>

#include "gpu_frames.h"
#include "software/planar_pictures.h"

namespace {

// The crop `p` asks for of a picture of ChromaFormat `chroma`, 4:2:2 (NV16,
// P210) or 4:4:4 (NV24, P410): the luma at `y`, its rows `pitch` bytes apart,
// U and V interleaved at `uv`, `uv_pitch` apart; 10-bit samples in the top
// bits of 16.
CroppedPicture crop_biplanar(const Params &p, const uint8_t *y, size_t pitch, const uint8_t *uv, size_t uv_pitch,
                             int chroma) {
    const int sample = p.bit_depth > 8 ? 2 : 1, shift = p.bit_depth > 8 ? 6 : 0;
    const ptrdiff_t row = static_cast<ptrdiff_t>(pitch), uv_row = static_cast<ptrdiff_t>(uv_pitch);
    const uint8_t *luma = y + p.crop_y * row + p.crop_x * sample;
    const uint8_t *u = uv + p.crop_y * uv_row + chroma_columns(p.crop_x, chroma) * 2 * sample;
    return {{luma, u, u + sample},
            {row, uv_row, uv_row},
            chroma,
            {sample, 2 * sample, 2 * sample},
            {shift, shift, shift}};
}

}  // namespace
