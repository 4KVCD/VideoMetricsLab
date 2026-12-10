// Planar 4:2:0 pictures, as FFmpeg's decoders, dav1d and splot give them,
// cropped into the app's layout: copied, or scaled in one step or two.
//
// Included by software_frames.cpp only, as the other headers of this folder.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "gpu_frames.h"

namespace {

// Copies the crop of a decoded planar 4:2:0 picture (8-bit, or 10-bit
// samples in the low bits of 16: yuv420p10le, as FFmpeg's decoders and
// dav1d give them) into `dst`, planes packed, as convert_frame does for
// the GPU decoders' NV12/P010: samples moved, never computed, but for 8-bit
// pictures widened to 10 (Params::widen), made as FFmpeg makes them: v << 2,
// the luma's top two bits repeated below when the video is full range.
void convert_planar(const Params &p, uint8_t *const plane[3], const ptrdiff_t pitch[3], uint8_t *dst) {
    const size_t w = p.crop_w, h = p.crop_h, cw = (p.crop_w + 1) / 2, ch = (p.crop_h + 1) / 2;
    const size_t cx = p.crop_x / 2, cy = p.crop_y / 2;
    if (p.bit_depth == 8 && p.widen) {
        uint16_t *wide = reinterpret_cast<uint16_t *>(dst);
        const bool repeat = p.widen == 2;
        for (size_t row = 0; row < h; row++) {
            const uint8_t *src = plane[0] + (p.crop_y + row) * pitch[0] + p.crop_x;
            uint16_t *o = wide + row * w;
            if (repeat) {
                for (size_t i = 0; i < w; i++) o[i] = static_cast<uint16_t>((src[i] << 2) | (src[i] >> 6));
            } else {
                for (size_t i = 0; i < w; i++) o[i] = static_cast<uint16_t>(src[i] << 2);
            }
        }
        if (p.luma_only) return;
        for (int c = 1; c <= 2; c++) {
            uint16_t *out = wide + w * h + (c - 1) * cw * ch;
            for (size_t row = 0; row < ch; row++) {
                const uint8_t *src = plane[c] + (cy + row) * pitch[c] + cx;
                uint16_t *o = out + row * cw;
                for (size_t i = 0; i < cw; i++) o[i] = static_cast<uint16_t>(src[i] << 2);
            }
        }
        return;
    }
    if (p.bit_depth == 8) {
        for (size_t row = 0; row < h; row++) memcpy(dst + row * w, plane[0] + (p.crop_y + row) * pitch[0] + p.crop_x, w);
        if (p.luma_only) return;
        for (int c = 1; c <= 2; c++) {
            uint8_t *out = dst + w * h + (c - 1) * cw * ch;
            for (size_t row = 0; row < ch; row++) memcpy(out + row * cw, plane[c] + (cy + row) * pitch[c] + cx, cw);
        }
        return;
    }
    // 10-bit: kept in the low bits (shift 6, yuv420p10le) or moved to the
    // top ones (shift 0, P016's layout, which Vship reads as 16-bit).
    const int up = p.shift ? 0 : 6;
    uint16_t *out = reinterpret_cast<uint16_t *>(dst);
    bool streamed = false;
    auto copy_plane = [&](const uint8_t *base, ptrdiff_t stride, size_t x, size_t y, size_t width, size_t height,
                          uint16_t *target) {
        for (size_t row = 0; row < height; row++) {
            const uint16_t *src = reinterpret_cast<const uint16_t *>(base + (y + row) * stride) + x;
            uint16_t *o = target + row * width;
            if (up == 0) {
                memcpy(o, src, width * 2);
            } else {
                streamed |= shift_row(src, o, width, 0, up);
            }
        }
    };
    copy_plane(plane[0], pitch[0], p.crop_x, p.crop_y, w, h, out);
    if (!p.luma_only) {
        copy_plane(plane[1], pitch[1], cx, cy, cw, ch, out + w * h);
        copy_plane(plane[2], pitch[2], cx, cy, cw, ch, out + w * h + cw * ch);
    }
    if (streamed) stream_fence();
}

// convert_planar, scaled to the output size on the way, as scale_frame
// scales the GPU decoders' pictures.
void scale_planar(const Params &p, PlaneScaler &s, uint8_t *const plane[3], const ptrdiff_t pitch[3], uint8_t *dst) {
    const bool wide = p.bit_depth > 8, out_wide = wide_out(p);
    const size_t bps = wide ? 2 : 1, out_bps = out_wide ? 2 : 1;
    const int out_shift = wide && p.shift == 0 ? 6 : 0;
    const int ow = out_width(p), oh = out_height(p), ocw = (ow + 1) / 2, och = (oh + 1) / 2;
    const int cw = (p.crop_w + 1) / 2, ch = (p.crop_h + 1) / 2;
    uint8_t *u = dst + static_cast<size_t>(ow) * oh * out_bps, *v = u + static_cast<size_t>(ocw) * och * out_bps;
    in_bands(s, oh, och, [&](ScaleScratch &scratch, int first, int last, int chroma_first, int chroma_last) {
        scale_rows(plane[0] + p.crop_y * pitch[0] + p.crop_x * bps, pitch[0], bps, wide, 0, plane_widen(p, false),
                   p.crop_w, p.crop_h, s.luma_h, s.luma_v, plane_rounding(p, oh, false), dst, ow, first, last,
                   out_shift, scratch);
        if (p.luma_only) return;
        for (int c = 1; c <= 2; c++) {
            scale_rows(plane[c] + (p.crop_y / 2) * pitch[c] + (p.crop_x / 2) * bps, pitch[c], bps, wide, 0,
                       plane_widen(p, true), cw, ch, s.chroma_h, s.chroma_v, plane_rounding(p, oh, true),
                       c == 1 ? u : v, ocw, chroma_first, chroma_last, out_shift, scratch);
        }
    });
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
// 10-bit samples aligned as p.shift asks.
void scale_via(const Params &p, PlaneScaler &s, const uint8_t *via, uint8_t *dst) {
    const bool wide = wide_out(p);
    const size_t bps = wide ? 2 : 1;
    const int out_shift = p.bit_depth > 8 && p.shift == 0 ? 6 : 0;
    const int vw = p.via_w, vh = p.via_h, vcw = (vw + 1) / 2, vch = (vh + 1) / 2;
    const int ow = out_width(p), oh = out_height(p), ocw = (ow + 1) / 2, och = (oh + 1) / 2;
    const uint8_t *via_u = via + static_cast<size_t>(vw) * vh * bps;
    const uint8_t *via_v = via_u + static_cast<size_t>(vcw) * vch * bps;
    uint8_t *u = dst + static_cast<size_t>(ow) * oh * bps, *v = u + static_cast<size_t>(ocw) * och * bps;
    in_bands(s, oh, och, [&](ScaleScratch &scratch, int first, int last, int chroma_first, int chroma_last) {
        scale_rows(via, vw * bps, bps, wide, 0, WIDEN_NONE, vw, vh, s.luma_h, s.luma_v, plane_rounding(p, oh, false),
                   dst, ow, first, last, out_shift, scratch);
        if (p.luma_only) return;
        const PlaneRounding rounding = plane_rounding(p, oh, true);
        scale_rows(via_u, vcw * bps, bps, wide, 0, WIDEN_NONE, vcw, vch, s.chroma_h, s.chroma_v, rounding, u, ocw,
                   chroma_first, chroma_last, out_shift, scratch);
        scale_rows(via_v, vcw * bps, bps, wide, 0, WIDEN_NONE, vcw, vch, s.chroma_h, s.chroma_v, rounding, v, ocw,
                   chroma_first, chroma_last, out_shift, scratch);
    });
}

}  // namespace
