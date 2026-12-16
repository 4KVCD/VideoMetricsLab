// Planar pictures, as FFmpeg's decoders, dav1d and splot give them (4:2:0,
// 4:2:2 and 4:4:4), and VideoToolbox's 4:2:2 (P210), cropped into the app's
// layout: copied, or scaled in one step or two.
//
// Included by software_frames.cpp only, as the other headers of this folder,
// and by its unit test (planar_pictures_test.cpp).

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "gpu_frames.h"

namespace {

// The crop of a decoded picture where it is: each plane's first sample in
// the crop, the bytes from one row to the next, its ChromaFormat, the bytes
// from one sample to the next, and the bits below a 10-bit sample in its 16.
// No chroma planes (null) for a 4:2:2 or 4:4:4 video of which only the luma
// is asked. `chroma_widened`: the 4:2:0 chroma made of an 8-bit picture that is
// handed back as 10-bit (Params::widen) has its 16-bit samples already.
struct CroppedPicture {
    const uint8_t *plane[3];
    ptrdiff_t pitch[3];
    int chroma;
    int step[3];
    int shift[3];
    bool chroma_widened = false;
};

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

// The crop `p` asks for of a P210 picture: 4:2:2, the luma at `y`, U and V
// interleaved at `uv`, rows `pitch` bytes apart, 10-bit samples in the top bits.
[[maybe_unused]] CroppedPicture crop_p210(const Params &p, const uint8_t *y, const uint8_t *uv, size_t pitch) {
    const ptrdiff_t row = static_cast<ptrdiff_t>(pitch);
    const uint8_t *u = uv + p.crop_y * row + p.crop_x / 2 * 4;
    return {{y + p.crop_y * row + p.crop_x * 2, u, u + 2}, {row, row, row}, CHROMA_422, {2, 4, 4}, {6, 6, 6}};
}

// Makes the 4:2:0 chroma of a 4:2:2 or 4:4:4 picture as FFmpeg's format
// filter makes it in front of everything but the crop: each chroma plane's
// rows halved, and 4:4:4's columns, with `halver`'s chroma filters (swscale's
// bicubic), into `made`, U then V, packed. Where 8-bit pictures are handed
// back as 10-bit, the filter makes both at once: so are these (swscale's sums
// of an 8-bit sample v are those of the 10-bit sample v << 2).
void make_420_chroma(const Params &p, PlaneScaler &halver, const CroppedPicture &picture,
                     std::vector<uint8_t> &made) {
    const int width = chroma_columns(p.crop_w, picture.chroma), rows = chroma_rows(p.crop_h, picture.chroma);
    const int made_width = chroma_columns(p.crop_w, CHROMA_420), made_rows = chroma_rows(p.crop_h, CHROMA_420);
    const size_t plane_bytes = static_cast<size_t>(made_width) * made_rows * (wide_out(p) ? 2 : 1);
    made.resize(2 * plane_bytes);
    in_bands(halver, 0, made_rows, [&](ScaleScratch &scratch, int, int, int first, int last) {
        for (int c = 1; c <= 2; c++) {
            scale_rows(picture.plane[c], picture.pitch[c], picture.step[c], p.bit_depth > 8, picture.shift[c],
                       plane_widen(p, true), width, rows, halver.chroma_h, halver.chroma_v,
                       plane_rounding(p, p.crop_h, true), made.data() + (c - 1) * plane_bytes, made_width, first, last,
                       0, scratch);
        }
    });
}

// `picture` with the 4:2:0 chroma `made` of it (make_420_chroma), or with no
// chroma (null) where only its luma is read.
CroppedPicture with_420_chroma(const Params &p, CroppedPicture picture, const std::vector<uint8_t> *made) {
    const int sample = wide_out(p) ? 2 : 1;
    picture.plane[1] = made ? made->data() : nullptr;
    picture.plane[2] = made ? made->data() + made->size() / 2 : nullptr;
    picture.pitch[1] = picture.pitch[2] =
        made ? static_cast<ptrdiff_t>(chroma_columns(p.crop_w, CHROMA_420)) * sample : 0;
    picture.step[1] = picture.step[2] = sample;
    picture.shift[1] = picture.shift[2] = 0;
    picture.chroma = CHROMA_420;
    picture.chroma_widened = made && p.widen != 0;
    return picture;
}

// make_420_chroma's filters and bands, for pictures of ChromaFormat `chroma`.
void prepare_halver(const Params &p, PlaneScaler &halver, int chroma) {
    halver.chroma_h = plane_filter(chroma_columns(p.crop_w, chroma), chroma_columns(p.crop_w, CHROMA_420),
                                   SCALER_BICUBIC, false);
    halver.chroma_v =
        plane_filter(chroma_rows(p.crop_h, chroma), chroma_rows(p.crop_h, CHROMA_420), SCALER_BICUBIC, true);
    prepare_bands(halver);
}

// Copies a cropped picture (planar, 8-bit or 10-bit samples in the low bits
// of 16: yuv420p10le, as FFmpeg's decoders and dav1d give them; or P210) into
// `dst`, planes packed, its chroma format kept, as convert_frame does for the
// GPU decoders' NV12/P010: samples moved, never computed, but for 8-bit
// pictures widened to 10 (Params::widen), made as FFmpeg makes them: v << 2,
// the luma's top two bits repeated below when the video is full range.
void convert_planar(const Params &p, const CroppedPicture &picture, uint8_t *dst) {
    const size_t w = p.crop_w, h = p.crop_h;
    const size_t cw = chroma_columns(p.crop_w, picture.chroma), ch = chroma_rows(p.crop_h, picture.chroma);
    const auto &plane = picture.plane;
    const auto &pitch = picture.pitch;
    if (p.bit_depth == 8 && p.widen) {
        uint16_t *wide = reinterpret_cast<uint16_t *>(dst);
        const bool repeat = p.widen == 2;
        for (size_t row = 0; row < h; row++) {
            const uint8_t *src = plane[0] + row * pitch[0];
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
                const uint8_t *src = plane[c] + row * pitch[c];
                uint16_t *o = out + row * cw;
                if (picture.chroma_widened) {
                    memcpy(o, src, cw * 2);
                } else {
                    for (size_t i = 0; i < cw; i++) o[i] = static_cast<uint16_t>(src[i] << 2);
                }
            }
        }
        return;
    }
    if (p.bit_depth == 8) {
        for (size_t row = 0; row < h; row++) memcpy(dst + row * w, plane[0] + row * pitch[0], w);
        if (p.luma_only) return;
        for (int c = 1; c <= 2; c++) {
            uint8_t *out = dst + w * h + (c - 1) * cw * ch;
            for (size_t row = 0; row < ch; row++) memcpy(out + row * cw, plane[c] + row * pitch[c], cw);
        }
        return;
    }
    // 10-bit: kept in the low bits (shift 6, yuv420p10le) or moved to the
    // top ones (shift 0, P016's layout, which Vship reads as 16-bit).
    const int up = p.shift ? 0 : 6;
    uint16_t *out = reinterpret_cast<uint16_t *>(dst);
    bool streamed = false;
    auto copy_plane = [&](int c, size_t width, size_t height, uint16_t *target) {
        const int down = picture.shift[c];
        for (size_t row = 0; row < height; row++) {
            const uint16_t *src = reinterpret_cast<const uint16_t *>(plane[c] + row * pitch[c]);
            uint16_t *o = target + row * width;
            if (picture.step[c] == 4) {  // one of two interleaved planes
                for (size_t i = 0; i < width; i++) o[i] = static_cast<uint16_t>((src[2 * i] >> down) << up);
            } else if (up == down) {
                memcpy(o, src, width * 2);
            } else {
                streamed |= shift_row(src, o, width, down, up);
            }
        }
    };
    copy_plane(0, w, h, out);
    if (!p.luma_only) {
        copy_plane(1, cw, ch, out + w * h);
        copy_plane(2, cw, ch, out + w * h + cw * ch);
    }
    if (streamed) stream_fence();
}

// plane_rounding of the chroma planes of a picture of ChromaFormat `chroma`: 4:2:2's and 4:4:4's are made row by
// row with the luma's.
PlaneRounding chroma_rounding(const Params &p, int luma_rows, int chroma) {
    return plane_rounding(p, luma_rows, chroma == CHROMA_420);
}

// convert_planar, scaled to the output size on the way, as scale_frame
// scales the GPU decoders' pictures.
void scale_planar(const Params &p, PlaneScaler &s, const CroppedPicture &picture, uint8_t *dst) {
    const bool wide = p.bit_depth > 8, out_wide = wide_out(p);
    const size_t out_bps = out_wide ? 2 : 1;
    const int out_shift = wide && p.shift == 0 ? 6 : 0;
    const auto &plane = picture.plane;
    const auto &pitch = picture.pitch;
    const int chroma = picture.chroma;
    const int ow = out_width(p), oh = out_height(p), ocw = chroma_columns(ow, chroma), och = chroma_rows(oh, chroma);
    const int cw = chroma_columns(p.crop_w, chroma), ch = chroma_rows(p.crop_h, chroma);
    const bool wide_chroma = wide || picture.chroma_widened;
    const int widen_chroma = picture.chroma_widened ? WIDEN_NONE : plane_widen(p, true);
    uint8_t *u = dst + static_cast<size_t>(ow) * oh * out_bps, *v = u + static_cast<size_t>(ocw) * och * out_bps;
    in_bands(s, oh, och, [&](ScaleScratch &scratch, int first, int last, int chroma_first, int chroma_last) {
        scale_rows(plane[0], pitch[0], picture.step[0], wide, picture.shift[0], plane_widen(p, false), p.crop_w,
                   p.crop_h, s.luma_h, s.luma_v, plane_rounding(p, oh, false), dst, ow, first, last, out_shift,
                   scratch);
        if (p.luma_only) return;
        for (int c = 1; c <= 2; c++) {
            scale_rows(plane[c], pitch[c], picture.step[c], wide_chroma, picture.shift[c], widen_chroma, cw, ch,
                       s.chroma_h, s.chroma_v, chroma_rounding(p, oh, chroma), c == 1 ? u : v, ocw, chroma_first,
                       chroma_last, out_shift, scratch);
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
