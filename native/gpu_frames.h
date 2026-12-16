// What the frame decoder libraries of the app share (nvdec_frames.dll for
// NVIDIA, vpl_frames.dll for Intel, amf_frames.dll and mf_frames.dll for AMD,
// vvdecvk_frames.dll for VVC on the GPU, software_frames.dll for what FFmpeg
// decodes in software). Each exports the C API of decoder_abi.h, so that the
// app (cpp/core/src/gpu_frames.cpp) drives any of them the same way:
//
//   nvf_open(params) -> decoder, nvf_push(packet, pts) ... nvf_finish(),
//   nvf_pop() -> (slot, pts) in display order, nvf_download(slot, host) or
//   nvf_copy_luma(slot, device memory), nvf_release(slot), nvf_abort(),
//   nvf_close(), nvf_error(), nvf_supports().
//
// And the CPU conversion the Intel and AMD libraries hand a picture over
// with: their decoders give NV12/P010 in system memory, and the picture
// Vship is given is planar.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#endif

#include "decoder_abi.h"
#include "scale/scale_bands.h"
#include "scale/scale_filter.h"

// (A unit test that includes a library's code defines it without the export.)
#if defined(NVF_API)
#elif defined(_WIN32)
#define NVF_API extern "C" __declspec(dllexport)
#else
#define NVF_API extern "C" __attribute__((visibility("default")))
#endif

NVF_API int nvf_params_version() { return NVF_PARAMS_VERSION; }

// `text` into the caller's buffer `out` of `size` bytes (nvf_open's and
// nvf_error's), cut to fit; nothing where there is no buffer.
inline void copy_text(char *out, int size, const std::string &text) {
    if (out && size > 0) snprintf(out, size, "%s", text.c_str());
}

inline int out_width(const Params &p) { return p.out_w > 0 ? p.out_w : p.crop_w; }
inline int out_height(const Params &p) { return p.out_h > 0 ? p.out_h : p.crop_h; }
// Scaled in two steps, through via_w x via_h.
inline bool two_steps(const Params &p) { return p.via_w > 0; }
inline bool is_scaled(const Params &p) {
    return two_steps(p) || out_width(p) != p.crop_w || out_height(p) != p.crop_h;
}
// 16-bit samples handed back: 10-bit pictures, or widened 8-bit ones.
inline bool wide_out(const Params &p) { return p.bit_depth > 8 || p.widen; }

// A video's format and how its decoding goes: nvf_info's, of the library that still has it (vvdec-vulkan's;
// nothing calls it), and NVIDIA's own note of the first sequence's format.
struct Info {
    int coded_width, coded_height;
    int display_left, display_top, display_right, display_bottom;
    int bit_depth, chroma_format, progressive;
    int decode_surfaces;
    long long decoded, displayed, frame_bytes;
    int scaled_on_gpu;   // the pictures are being scaled on the GPU
};

// `two_steps_allowed`: the library scales in two steps (NVIDIA's, and
// software_frames' for the software decoder and VideoToolbox).
inline bool params_valid(const Params &p, bool two_steps_allowed = false) {
    return (p.bit_depth == 8 || p.bit_depth == 10) && !(p.crop_x & 1) && !(p.crop_y & 1) && p.crop_w > 0
           && p.crop_h > 0 && p.pool >= 1 && (p.shift == 0 || p.shift == 6) && !(p.bit_depth == 8 && p.shift)
           && p.out_w >= 0 && p.out_h >= 0 && p.scaler >= 0 && p.scaler <= 3 && p.widen >= 0 && p.widen <= 2
           && !(p.widen && p.bit_depth != 8) && p.film_grain >= -1 && p.film_grain <= 1 && p.via_w >= 0
           && p.via_h >= 0 && (p.via_w > 0) == (p.via_h > 0) && (two_steps_allowed || !two_steps(p));
}

// What nvf_open refuses in `p`, or nullptr.
inline const char *params_problem(const Params &p, bool two_steps_allowed = false) {
    if (!params_valid(p, two_steps_allowed)) return "invalid decoder parameters";
    if (p.crop_x + p.crop_w > p.width || p.crop_y + p.crop_h > p.height) return "the crop is outside the picture";
    return nullptr;
}

// The rows of a chroma plane beside `rows` of luma, and its columns beside `columns`, `chroma` a ChromaFormat.
inline int chroma_rows(int rows, int chroma) { return chroma == CHROMA_420 ? (rows + 1) / 2 : rows; }
inline int chroma_columns(int columns, int chroma) { return chroma == CHROMA_444 ? columns : (columns + 1) / 2; }

// The bytes of one picture handed back: the (scaled) crop's luma, then U and V (4:2:0, but for the pictures of
// another ChromaFormat that nvf_open_stream's decoders keep so: `chroma`).
inline size_t frame_bytes(const Params &p, int chroma = CHROMA_420) {
    size_t sample = wide_out(p) ? 2 : 1;
    size_t w = out_width(p), h = out_height(p);
    size_t luma = w * h * sample;
    if (p.luma_only) return luma;
    const size_t cw = chroma_columns(out_width(p), chroma), ch = chroma_rows(out_height(p), chroma);
    return luma + 2 * cw * ch * sample;
}

// One row of 16-bit samples shifted from the decoder's alignment to the one
// handed back, 8 at a time. Into a row 16-byte aligned (libvmaf's pictures
// are) by streaming stores, which do not read the destination into the cache
// first: a 4K picture (16 MB) is out of the cache before it is scored, and
// on an iGPU the CPU's reads compete with the decoder's for the same memory.
// True when it streamed: the caller fences once it is done (stream_fence).
// Elsewhere than on x86 (the Mac's software_frames) plainly, which the
// compiler vectorises, and never streamed.
#if defined(__SSE2__) || defined(_M_X64)
inline bool shift_row(const uint16_t *src, uint16_t *dst, size_t w, int down, int up) {
    const bool stream = (reinterpret_cast<uintptr_t>(dst) & 15) == 0;
    const __m128i right = _mm_cvtsi32_si128(down), left = _mm_cvtsi32_si128(up);
    size_t i = 0;
    for (; i + 8 <= w; i += 8) {
        __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + i));
        v = _mm_sll_epi16(_mm_srl_epi16(v, right), left);
        if (stream)
            _mm_stream_si128(reinterpret_cast<__m128i *>(dst + i), v);
        else
            _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i), v);
    }
    for (; i < w; i++) dst[i] = static_cast<uint16_t>((src[i] >> down) << up);
    return stream;
}

// The streamed rows are written before another thread reads them.
inline void stream_fence() { _mm_sfence(); }
#else
inline bool shift_row(const uint16_t *src, uint16_t *dst, size_t w, int down, int up) {
    for (size_t i = 0; i < w; i++) dst[i] = static_cast<uint16_t>((src[i] >> down) << up);
    return false;
}

inline void stream_fence() {}
#endif

// Copies the crop of a decoded NV12/P010 picture (the luma plane at `y`, U
// and V interleaved at `uv`, rows `pitch` bytes apart) into `dst`, planes
// packed. 10-bit samples sit in the top bits of 16 when `msb`, else in the
// low ones; they are handed back in the top bits (shift 0, P016's layout,
// which Vship reads as 16-bit) or the low ones (shift 6, yuv420p10le). The
// samples are moved, never computed, except for 8-bit pictures widened to
// 10 (Params::widen), which are made as FFmpeg makes them and NVIDIA's decoder
// here does (its widen8 kernel): v << 2, in the low bits of 16, the luma's
// top two bits repeated below when the video is full range.
inline void convert_frame(const Params &p, const uint8_t *y, const uint8_t *uv, size_t pitch, bool msb,
                          uint8_t *dst) {
    const size_t w = p.crop_w, h = p.crop_h, cw = (p.crop_w + 1) / 2, ch = (p.crop_h + 1) / 2;
    if (p.bit_depth == 8 && p.widen) {
        uint16_t *wide = reinterpret_cast<uint16_t *>(dst);
        const bool repeat = p.widen == 2;
        for (size_t row = 0; row < h; row++) {
            const uint8_t *src = y + (p.crop_y + row) * pitch + p.crop_x;
            uint16_t *o = wide + row * w;
            if (repeat) {
                for (size_t i = 0; i < w; i++) o[i] = static_cast<uint16_t>((src[i] << 2) | (src[i] >> 6));
            } else {
                for (size_t i = 0; i < w; i++) o[i] = static_cast<uint16_t>(src[i] << 2);
            }
        }
        if (p.luma_only) return;
        uint16_t *u = wide + w * h, *v = u + cw * ch;
        for (size_t row = 0; row < ch; row++) {
            const uint8_t *src = uv + (p.crop_y / 2 + row) * pitch + p.crop_x;
            uint16_t *ur = u + row * cw, *vr = v + row * cw;
            for (size_t i = 0; i < cw; i++) {
                ur[i] = static_cast<uint16_t>(src[2 * i] << 2);
                vr[i] = static_cast<uint16_t>(src[2 * i + 1] << 2);
            }
        }
        return;
    }
    if (p.bit_depth == 8) {
        for (size_t row = 0; row < h; row++)
            memcpy(dst + row * w, y + (p.crop_y + row) * pitch + p.crop_x, w);
        if (p.luma_only) return;
        uint8_t *u = dst + w * h, *v = u + cw * ch;
        for (size_t row = 0; row < ch; row++) {
            const uint8_t *src = uv + (p.crop_y / 2 + row) * pitch + p.crop_x;
            uint8_t *ur = u + row * cw, *vr = v + row * cw;
            for (size_t i = 0; i < cw; i++) {
                ur[i] = src[2 * i];
                vr[i] = src[2 * i + 1];
            }
        }
        return;
    }
    // 16-bit samples: from the decoder's alignment to the one handed back.
    const int down = msb ? 6 : 0, up = p.shift ? 0 : 6;
    uint16_t *out = reinterpret_cast<uint16_t *>(dst);
    bool streamed = false;
    for (size_t row = 0; row < h; row++) {
        const uint16_t *src = reinterpret_cast<const uint16_t *>(y + (p.crop_y + row) * pitch) + p.crop_x;
        uint16_t *o = out + row * w;
        if (down == 6 && up == 6) {
            memcpy(o, src, w * 2);
        } else {
            streamed |= shift_row(src, o, w, down, up);
        }
    }
    if (streamed) stream_fence();
    if (p.luma_only) return;
    uint16_t *u = out + w * h, *v = u + cw * ch;
    for (size_t row = 0; row < ch; row++) {
        const uint16_t *src = reinterpret_cast<const uint16_t *>(uv + (p.crop_y / 2 + row) * pitch) + p.crop_x;
        uint16_t *ur = u + row * cw, *vr = v + row * cw;
        for (size_t i = 0; i < cw; i++) {
            ur[i] = static_cast<uint16_t>((src[2 * i] >> down) << up);
            vr[i] = static_cast<uint16_t>((src[2 * i + 1] >> down) << up);
        }
    }
}

// Scaling on the CPU, for Intel's and AMD's decoders: what their GPU scaling
// (d3d11_scale.h) is checked against, and what scales where the GPU cannot.
// The filters of scale_filter.h, made once, and the bands of rows a
// picture is scaled in side by side (scale_bands.h), each with its scratch.
struct PlaneScaler {
    Filter luma_h, luma_v, chroma_h, chroma_v;
    std::vector<ScaleScratch> scratch;     // a band's each
    std::unique_ptr<BandWorkers> workers;  // the bands' threads, with more than one
};

// The bands a scaled picture is cut into: a quarter of the CPU's threads, up
// to 4, as the decoder decodes on the rest (2 on a typical 8-thread PC).
inline int scale_bands() {
    return std::clamp(static_cast<int>(std::thread::hardware_concurrency()) / 4, 1, 4);
}

// The bands `s` scales a picture in, and their threads.
inline void prepare_bands(PlaneScaler &s) {
    const int bands = scale_bands();
    s.scratch.resize(bands);
    if (bands > 1) s.workers = std::make_unique<BandWorkers>(bands);
}

// The scaler of pictures whose chroma is `chroma` (a ChromaFormat), before and after. False where a filter
// cannot be made here (so large a downscale that swscale makes it in two steps): FFmpeg must scale the video.
inline bool prepare_scaler(const Params &p, PlaneScaler &s, int chroma = CHROMA_420) {
    const int ow = out_width(p), oh = out_height(p);
    s.luma_h = plane_filter(p.crop_w, ow, p.scaler, false);
    s.luma_v = plane_filter(p.crop_h, oh, p.scaler, true);
    s.chroma_h = plane_filter(chroma_columns(p.crop_w, chroma), chroma_columns(ow, chroma), p.scaler, false);
    s.chroma_v = plane_filter(chroma_rows(p.crop_h, chroma), chroma_rows(oh, chroma), p.scaler, true);
    if (!(s.luma_h.taps && s.luma_v.taps && s.chroma_h.taps && s.chroma_v.taps)) return false;
    prepare_bands(s);
    return true;
}

// scale(scratch, first, last, chroma_first, chroma_last) for each band of a
// picture's `rows` luma and `chroma_rows` chroma rows, side by side.
template <typename Scale>
void in_bands(PlaneScaler &s, int rows, int chroma_rows, const Scale &scale) {
    const int bands = static_cast<int>(s.scratch.size());
    const std::function<void(int)> band = [&](int b) {
        scale(s.scratch[b], band_start(rows, bands, b), band_start(rows, bands, b + 1),
              band_start(chroma_rows, bands, b), band_start(chroma_rows, bands, b + 1));
    };
    if (s.workers) {
        s.workers->run(band);
    } else {
        band(0);
    }
}

// How a plane's 8-bit samples are widened before they are scaled, as
// FFmpeg's format filter widens them in front of its scale filter: shifted,
// full-range luma (widen 2) with its top bits repeated.
inline int plane_widen(const Params &p, bool chroma) {
    return !p.widen ? WIDEN_NONE : p.widen == 2 && !chroma ? WIDEN_REPEAT : WIDEN_SHIFT;
}

// How a plane's column pass is rounded (PlaneRounding), as the FFmpeg the
// app runs rounds it (Params::rounding).
inline PlaneRounding plane_rounding(const Params &p, int luma_rows, bool chroma) {
    return plane_rounding(p.rounding, luma_rows, chroma);
}

// The rows of a plane scaled with x86's SSE/AVX rounding, for the GPUs'
// scalers, which round as FFmpeg's x86 builds or its C code do.
inline int simd_rows(const Params &p, int luma_rows, bool chroma) {
    return p.rounding == ROUNDING_X86 ? simd_rows(luma_rows, chroma) : 0;
}

// convert_frame, scaled to the output size on the way, as NVIDIA's decoder
// here scales.
inline void scale_frame(const Params &p, PlaneScaler &s, const uint8_t *y, const uint8_t *uv, size_t pitch, bool msb,
                        uint8_t *dst) {
    const bool wide = p.bit_depth > 8, out_wide = wide_out(p);
    const size_t bps = wide ? 2 : 1, out_bps = out_wide ? 2 : 1;
    const int in_shift = wide && msb ? 6 : 0, out_shift = wide && p.shift == 0 ? 6 : 0;
    const int ow = out_width(p), oh = out_height(p), ocw = (ow + 1) / 2, och = (oh + 1) / 2;
    const int cw = (p.crop_w + 1) / 2, ch = (p.crop_h + 1) / 2;
    const uint8_t *luma = y + p.crop_y * pitch + p.crop_x * bps;
    const uint8_t *chroma = uv + (p.crop_y / 2) * pitch + p.crop_x * bps;
    uint8_t *u = dst + static_cast<size_t>(ow) * oh * out_bps, *v = u + static_cast<size_t>(ocw) * och * out_bps;
    const int widen = plane_widen(p, true);
    const PlaneRounding rounding = plane_rounding(p, oh, true);
    in_bands(s, oh, och, [&](ScaleScratch &scratch, int first, int last, int chroma_first, int chroma_last) {
        scale_rows(luma, pitch, bps, wide, in_shift, plane_widen(p, false), p.crop_w, p.crop_h, s.luma_h, s.luma_v,
                   plane_rounding(p, oh, false), dst, ow, first, last, out_shift, scratch);
        if (p.luma_only) return;
        scale_rows(chroma, pitch, 2 * bps, wide, in_shift, widen, cw, ch, s.chroma_h, s.chroma_v, rounding, u, ocw,
                   chroma_first, chroma_last, out_shift, scratch);
        scale_rows(chroma + bps, pitch, 2 * bps, wide, in_shift, widen, cw, ch, s.chroma_h, s.chroma_v, rounding, v,
                   ocw, chroma_first, chroma_last, out_shift, scratch);
    });
}
