// Common utilities shared by all native frame-decoder DLLs (`nvdec_frames`, `vpl_frames`, `amf_frames`,
// `mf_frames`, `vvdecvk_frames`, `software_frames`), which all implement the C ABI in `decoder_abi.h`:
//
//   nvf_open(params) -> decoder, nvf_push(packet, pts) ... nvf_finish(),
//   nvf_pop() -> (slot, pts) in display order, nvf_download(slot, host) or
//   nvf_copy_luma(slot, device_ptr), nvf_release(slot), nvf_abort(),
//   nvf_close(), nvf_error(), nvf_supports().
//
// Also provides CPU NV12/P010-to-planar conversion and band-parallel CPU scaling helpers.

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

// Unit tests that include a decoder source directly predefine `NVF_API` without dllexport.
#if defined(NVF_API)
#elif defined(_WIN32)
#define NVF_API extern "C" __declspec(dllexport)
#else
#define NVF_API extern "C" __attribute__((visibility("default")))
#endif

NVF_API int nvf_params_version() { return NVF_PARAMS_VERSION; }

// Copies `text` into `out` (truncated to `size` bytes, null-terminated); no-op if `out` is null or `size <= 0`.
inline void copy_text(char *out, int size, const std::string &text) {
    if (out && size > 0) snprintf(out, size, "%s", text.c_str());
}

inline int out_width(const Params &p) { return p.out_w > 0 ? p.out_w : p.crop_w; }
inline int out_height(const Params &p) { return p.out_h > 0 ? p.out_h : p.crop_h; }
// Returns true when two-step scaling (`crop -> via_w x via_h -> out_w x out_h`) is configured.
inline bool two_steps(const Params &p) { return p.via_w > 0; }
inline bool is_scaled(const Params &p) {
    return two_steps(p) || out_width(p) != p.crop_w || out_height(p) != p.crop_h;
}
// Returns true when output samples are 16-bit (10-bit input or widened 8-bit input).
inline bool wide_out(const Params &p) { return p.bit_depth > 8 || p.widen; }

// Decoded stream metadata snapshot (used by `nvdec_frames` and `vvdecvk_frames`).
struct Info {
    int coded_width, coded_height;
    int display_left, display_top, display_right, display_bottom;
    int bit_depth, chroma_format, progressive;
    int decode_surfaces;
    long long decoded, displayed, frame_bytes;
    int scaled_on_gpu;  // Non-zero when scaling runs on the GPU.
};

// Validates `Params` fields (`two_steps_allowed` enables `via_w`/`via_h` for NVIDIA and `software_frames`).
inline bool params_valid(const Params &p, bool two_steps_allowed = false) {
    return (p.bit_depth == 8 || p.bit_depth == 10) && !(p.crop_x & 1) && !(p.crop_y & 1) && p.crop_w > 0
           && p.crop_h > 0 && p.pool >= 1 && (p.shift == 0 || p.shift == 6) && !(p.bit_depth == 8 && p.shift)
           && p.out_w >= 0 && p.out_h >= 0 && p.scaler >= 0 && p.scaler <= 3 && p.widen >= 0 && p.widen <= 2
           && !(p.widen && p.bit_depth != 8) && p.film_grain >= -1 && p.film_grain <= 1 && p.via_w >= 0
           && p.via_h >= 0 && (p.via_w > 0) == (p.via_h > 0) && (two_steps_allowed || !two_steps(p));
}

// Returns a validation error message for `p`, or nullptr if valid.
inline const char *params_problem(const Params &p, bool two_steps_allowed = false) {
    if (!params_valid(p, two_steps_allowed)) return "invalid decoder parameters";
    if (p.crop_x + p.crop_w > p.width || p.crop_y + p.crop_h > p.height) return "the crop is outside the picture";
    return nullptr;
}

// Returns chroma plane height or width for `ChromaFormat` `chroma`.
inline int chroma_rows(int rows, int chroma) { return chroma == CHROMA_420 ? (rows + 1) / 2 : rows; }
inline int chroma_columns(int columns, int chroma) { return chroma == CHROMA_444 ? columns : (columns + 1) / 2; }

// Returns the tightly packed byte size of one output frame (Y, plus U and V unless `luma_only`).
inline size_t frame_bytes(const Params &p, int chroma = CHROMA_420) {
    size_t sample = wide_out(p) ? 2 : 1;
    size_t w = out_width(p), h = out_height(p);
    size_t luma = w * h * sample;
    if (p.luma_only) return luma;
    const size_t cw = chroma_columns(out_width(p), chroma), ch = chroma_rows(out_height(p), chroma);
    return luma + 2 * cw * ch * sample;
}

// Shifts one row of `w` 16-bit samples (`(src[i] >> down) << up`) using SSE2 on x86.
// Uses non-temporal streaming stores when `dst` is 16-byte aligned to avoid cache pollution and
// memory-bandwidth contention on iGPUs; returns true if streaming stores were used (caller must call `stream_fence()`).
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

// Ensures prior non-temporal streaming stores are globally visible before another thread reads them.
inline void stream_fence() { _mm_sfence(); }
#else
inline bool shift_row(const uint16_t *src, uint16_t *dst, size_t w, int down, int up) {
    for (size_t i = 0; i < w; i++) dst[i] = static_cast<uint16_t>((src[i] >> down) << up);
    return false;
}

inline void stream_fence() {}
#endif

// Copies and deinterleaves a cropped NV12/P010 frame (`y`, interleaved `uv`, stride `pitch`) into tightly
// packed planar `dst`. Handles 10-bit alignment (`msb` input -> `p.shift` output: 0 = P016 high bits,
// 6 = yuv420p10le low bits) and 8-bit -> 10-bit widening (`p.widen`).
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
    // Align 10-bit samples from decoder layout (`msb`) to requested output layout (`p.shift`).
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

// Precomputed swscale filters, per-band scratch buffers, and worker pool for CPU scaling
// (also used as the reference check and fallback for Intel/AMD D3D11 GPU scaling in `d3d11_scale.h`).
struct PlaneScaler {
    Filter luma_h, luma_v, chroma_h, chroma_v;
    std::vector<ScaleScratch> scratch;     // One scratch buffer per band.
    std::unique_ptr<BandWorkers> workers;  // Persistent band worker pool when `scratch.size() > 1`.
};

// Picks CPU scaling band count: `clamp(hw_threads / 4, 1, 4)` so decoders retain the remaining cores.
inline int scale_bands() {
    return std::clamp(static_cast<int>(std::thread::hardware_concurrency()) / 4, 1, 4);
}

// Allocates band scratch buffers and worker threads for `s`.
inline void prepare_bands(PlaneScaler &s) {
    const int bands = scale_bands();
    s.scratch.resize(bands);
    if (bands > 1) s.workers = std::make_unique<BandWorkers>(bands);
}

// Precomputes horizontal/vertical luma and chroma filters for `p` and `chroma`.
// Returns false if the downscale ratio exceeds single-pass swscale limits (leaving scaling to FFmpeg).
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

// Runs `scale(scratch, luma_first, luma_last, chroma_first, chroma_last)` across all row bands in parallel.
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

// Returns the `Widen` mode for a plane (`WIDEN_REPEAT` applies only to full-range luma).
inline int plane_widen(const Params &p, bool chroma) {
    return !p.widen ? WIDEN_NONE : p.widen == 2 && !chroma ? WIDEN_REPEAT : WIDEN_SHIFT;
}

// Returns `PlaneRounding` matching `p.rounding` for a plane of an `oh = luma_rows` output frame.
inline PlaneRounding plane_rounding(const Params &p, int luma_rows, bool chroma) {
    PlaneRounding rounding = plane_rounding(p.rounding, luma_rows, chroma);
    if (p.bit_depth == 12) rounding.wide_depth = 12;
    return rounding;
}

// Returns the x86 SIMD row cutoff for GPU scalers (0 when C rounding is requested).
inline int simd_rows(const Params &p, int luma_rows, bool chroma) {
    return p.rounding == ROUNDING_X86 ? simd_rows(luma_rows, chroma) : 0;
}

// Scales and deinterleaves a cropped NV12/P010 frame into tightly packed planar `dst` on the CPU.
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
