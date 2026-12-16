// The software decoder's part of planar_pictures.h: the crop of a picture
// whose three planes lie apart, and a resolution test's scaling in two steps.

#pragma once

#include <cstddef>
#include <cstdint>

#include "gpu_frames.h"
#include "software/planar_pictures.h"

namespace {

// The crop `p` asks for of the picture at `plane`, of ChromaFormat `chroma`.
CroppedPicture crop_picture(const Params &p, uint8_t *const plane[3], const ptrdiff_t pitch[3], int chroma) {
    const int sample = p.bit_depth > 8 ? 2 : 1;
    CroppedPicture crop{{}, {pitch[0], pitch[1], pitch[2]}, chroma, {sample, sample, sample}, {}};
    for (int c = 0; c < 3; c++) {
        const ptrdiff_t x = c ? chroma_columns(p.crop_x, chroma) : p.crop_x;
        const ptrdiff_t y = c ? chroma_rows(p.crop_y, chroma) : p.crop_y;
        crop.plane[c] = plane[c] + y * pitch[c] + x * sample;
    }
    return crop;
}

// A resolution test's first scaling (two_steps): the crop to via_w x via_h,
// 8-bit samples widened on the way where asked, 10-bit ones left in the low
// bits (shift 6), as FFmpeg's yuv420p or yuv420p10le picture between its two
// scale filters and nvdec_frames' d->via.
Params first_step(const Params &p) {
    Params step = p;
    step.out_w = p.via_w;
    step.out_h = p.via_h;
    step.via_w = step.via_h = 0;
    step.shift = p.bit_depth > 8 ? 6 : 0;
    return step;
}

// The second step's Params: the picture between the steps, whole, to the
// output (only its filters are made from these: prepare_scaler).
Params second_step(const Params &p) {
    Params step = p;
    step.crop_x = step.crop_y = 0;
    step.crop_w = p.via_w;
    step.crop_h = p.via_h;
    step.via_w = step.via_h = 0;
    return step;
}

// The second step: the picture between the steps (`via`, planes packed,
// samples in the low bits, 16-bit where wide_out) scaled to the output, as
// nvdec_frames' scale_picture's second step. Not widened again; the output's
// 10-bit samples aligned as p.shift asks. `chroma`: the ChromaFormat before
// and after.
void scale_via(const Params &p, PlaneScaler &s, const uint8_t *via, int chroma, uint8_t *dst) {
    const bool wide = wide_out(p);
    const size_t bps = wide ? 2 : 1;
    const int out_shift = p.bit_depth > 8 && p.shift == 0 ? 6 : 0;
    const int vw = p.via_w, vh = p.via_h, vcw = chroma_columns(vw, chroma), vch = chroma_rows(vh, chroma);
    const int ow = out_width(p), oh = out_height(p), ocw = chroma_columns(ow, chroma), och = chroma_rows(oh, chroma);
    const uint8_t *via_u = via + static_cast<size_t>(vw) * vh * bps;
    const uint8_t *via_v = via_u + static_cast<size_t>(vcw) * vch * bps;
    uint8_t *u = dst + static_cast<size_t>(ow) * oh * bps, *v = u + static_cast<size_t>(ocw) * och * bps;
    in_bands(s, oh, och, [&](ScaleScratch &scratch, int first, int last, int chroma_first, int chroma_last) {
        scale_rows(via, vw * bps, bps, wide, 0, WIDEN_NONE, vw, vh, s.luma_h, s.luma_v, plane_rounding(p, oh, false),
                   dst, ow, first, last, out_shift, scratch);
        if (p.luma_only) return;
        const PlaneRounding rounding = chroma_rounding(p, oh, chroma);
        scale_rows(via_u, vcw * bps, bps, wide, 0, WIDEN_NONE, vcw, vch, s.chroma_h, s.chroma_v, rounding, u, ocw,
                   chroma_first, chroma_last, out_shift, scratch);
        scale_rows(via_v, vcw * bps, bps, wide, 0, WIDEN_NONE, vcw, vch, s.chroma_h, s.chroma_v, rounding, v, ocw,
                   chroma_first, chroma_last, out_shift, scratch);
    });
}

}  // namespace
