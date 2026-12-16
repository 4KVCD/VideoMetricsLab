// Planar pictures, as FFmpeg's decoders, dav1d and splot give them (4:2:0,
// 4:2:2 and 4:4:4), VideoToolbox's of two planes and Intel's packed 4:2:2 and
// 4:4:4, cropped into the app's layout: copied, or scaled.
//
// What every library that includes it uses; what one alone does: planar_crop.h
// (the software decoder), biplanar_crop.h (VideoToolbox) and
// ../packed_pictures.h (Intel's). planar_pictures_test.cpp tests all four.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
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

// Calls `rows` with `step`, the samples from one to the next of its plane (1, 2 or 4), as a constant: the compiler
// then makes each step a vector loop of its own.
template <typename Rows>
void with_step(int step, const Rows &rows) {
    if (step == 1) return rows(std::integral_constant<size_t, 1>{});
    if (step == 2) return rows(std::integral_constant<size_t, 2>{});
    rows(std::integral_constant<size_t, 4>{});
}

// Copies a cropped picture (planar, 8-bit or 10-bit samples in the low bits
// of 16: yuv420p10le, as FFmpeg's decoders and dav1d give them; P210; or
// packed) into `dst`, planes packed, its chroma format kept, as convert_frame
// does for the GPU decoders' NV12/P010: samples moved, never computed, but for 8-bit
// pictures widened to 10 (Params::widen), made as FFmpeg makes them: v << 2,
// the luma's top two bits repeated below when the video is full range.
void convert_planar(const Params &p, const CroppedPicture &picture, uint8_t *dst) {
    const size_t w = p.crop_w, h = p.crop_h;
    const size_t cw = chroma_columns(p.crop_w, picture.chroma), ch = chroma_rows(p.crop_h, picture.chroma);
    const auto &plane = picture.plane;
    const auto &pitch = picture.pitch;
    if (p.bit_depth == 8 && p.widen) {
        uint16_t *wide = reinterpret_cast<uint16_t *>(dst);
        // `repeat`: the top two bits below too, not the shift alone
        const auto widen_plane = [&](int c, size_t width, size_t height, uint16_t *target, bool repeat) {
            with_step(picture.step[c], [&](auto step) {
                for (size_t row = 0; row < height; row++) {
                    const uint8_t *src = plane[c] + row * pitch[c];
                    uint16_t *o = target + row * width;
                    if (repeat) {
                        for (size_t i = 0; i < width; i++)
                            o[i] = static_cast<uint16_t>((src[i * step] << 2) | (src[i * step] >> 6));
                    } else {
                        for (size_t i = 0; i < width; i++) o[i] = static_cast<uint16_t>(src[i * step] << 2);
                    }
                }
            });
        };
        widen_plane(0, w, h, wide, p.widen == 2);
        if (p.luma_only) return;
        for (int c = 1; c <= 2; c++) {
            uint16_t *out = wide + w * h + (c - 1) * cw * ch;
            if (picture.chroma_widened) {
                for (size_t row = 0; row < ch; row++) memcpy(out + row * cw, plane[c] + row * pitch[c], cw * 2);
            } else {
                widen_plane(c, cw, ch, out, false);
            }
        }
        return;
    }
    if (p.bit_depth == 8) {
        const auto copy_samples = [&](int c, size_t width, size_t height, uint8_t *target) {
            with_step(picture.step[c], [&](auto step) {
                for (size_t row = 0; row < height; row++) {
                    const uint8_t *src = plane[c] + row * pitch[c];
                    uint8_t *o = target + row * width;
                    if (step == 1) {
                        memcpy(o, src, width);
                    } else {
                        for (size_t i = 0; i < width; i++) o[i] = src[i * step];
                    }
                }
            });
        };
        copy_samples(0, w, h, dst);
        if (p.luma_only) return;
        copy_samples(1, cw, ch, dst + w * h);
        copy_samples(2, cw, ch, dst + w * h + cw * ch);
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
            if (picture.step[c] > 2) {  // among other planes' samples
                with_step(picture.step[c] / 2, [&](auto step) {
                    for (size_t i = 0; i < width; i++) o[i] = static_cast<uint16_t>((src[i * step] >> down) << up);
                });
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

// U and V of `picture` alone, as convert_planar makes them, each packed at its own place.
void convert_chroma(const Params &p, const CroppedPicture &picture, uint8_t *u, uint8_t *v) {
    Params plane = p;  // each is converted as the luma of a picture of its size
    plane.crop_w = chroma_columns(p.crop_w, picture.chroma);
    plane.crop_h = chroma_rows(p.crop_h, picture.chroma);
    plane.luma_only = 1;
    plane.widen = p.widen ? 1 : 0;  // shifted: the luma alone has its top bits repeated
    for (const int c : {1, 2}) {
        const CroppedPicture as_luma{
            {picture.plane[c]}, {picture.pitch[c]}, picture.chroma, {picture.step[c]}, {picture.shift[c]}};
        convert_planar(plane, as_luma, c == 1 ? u : v);
    }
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

}  // namespace
