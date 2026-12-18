// Bit-exact libswscale-compatible resampling filters shared across all GPU/CPU decoders.
// NVIDIA runs them in CUDA (`nvdec_frames.cpp`), Intel/AMD in a D3D11 compute shader (`d3d11_scale.h`,
// verified against `scale_plane` below with CPU fallback), and software/VideoToolbox on CPU.
//
// Reproduces FFmpeg 9's libswscale integer arithmetic (LGPL 2.1+; `initFilter`, `hScale`, `yuv2planeX`)
// for 4:2:0-to-4:2:0 scaling across x86 SIMD (SSE2-AVX2), C, and arm64 NEON rounding modes (`PlaneRounding`).
// Verified bit-identical against FFmpeg 9.0.1 (x86) across 15 sizes (including odd sizes and up to 6x scaling)
// and Homebrew FFmpeg 9.0.2 (arm64) for 8- and 10-bit across all four scalers. Chroma is centered regardless
// of stream chroma siting, matching FFmpeg's scale filter.
//
// Two-pass separable filter: horizontal pass (14-bit weights -> 15-bit intermediate), then vertical pass (12-bit weights).

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>
#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

enum Scaler { SCALER_BILINEAR = 0, SCALER_BICUBIC = 1, SCALER_LANCZOS = 2, SCALER_SPLINE = 3 };

// 8-bit to 10-bit widening performed before scaling, matching FFmpeg's `format` filter:
// left-shift by 2, or bit-replication (`(v << 2) | (v >> 6)`) for full-range luma.
enum Widen { WIDEN_NONE = 0, WIDEN_SHIFT = 1, WIDEN_REPEAT = 2 };

// 1D resampling filter for one axis of a plane: output `i` is the dot product of `taps` input samples
// starting at `starts[i]`. `taps == 0` indicates an extreme downscale (>255 taps) that swscale cascades.
struct Filter {
    int taps = 0;
    bool keeps_size = false;       // True when src == dst (fast identity path in `row_pass`).
    std::vector<int32_t> starts;   // First input sample index per output sample.
    std::vector<int16_t> weights;  // Fixed-point weights (`dst * taps` entries).
};

// Evaluates swscale's piecewise natural cubic spline (`getSplineCoeff`) at `distance`.
inline double spline_coefficient(double a, double b, double c, double d, double distance) {
    if (distance <= 1.0) return ((d * distance + c) * distance + b) * distance + a;
    return spline_coefficient(0.0, b + 2.0 * c + 3.0 * d, c + 3.0 * d, -b - 3.0 * c - 6.0 * d, distance - 1.0);
}

// Computes swscale's unnormalized tap weight at fixed-point distance `d` (1 << 30 per sample, scaled by
// downscale ratio) in units of `one`: bilinear tent, bicubic (B=0, C=0.6), 3-lobe Lanczos, or natural cubic spline.
inline int64_t raw_weight(int scaler, int64_t d, int64_t one) {
    const double distance = static_cast<double>(d) * (1.0 / (1 << 30));
    switch (scaler) {
    case SCALER_BILINEAR: {
        const int64_t weight = (1 << 30) - d;
        return weight < 0 ? 0 : weight * (one >> 30);
    }
    case SCALER_LANCZOS: {
        const double pi = 3.14159265358979323846, lobes = 3.0;
        if (distance > lobes) return 0;
        return static_cast<int64_t>(
            (d ? std::sin(distance * pi) * std::sin(distance * pi / lobes) / (distance * distance * pi * pi / lobes)
               : 1.0) *
            static_cast<double>(one));
    }
    case SCALER_SPLINE: {
        const double p = -2.196152422706632;  // swscale spline parameter.
        return static_cast<int64_t>(spline_coefficient(1.0, 0.0, p, -p - 1.0, distance) * static_cast<double>(one));
    }
    default: {
        const int64_t b = 0, c = static_cast<int64_t>(0.6 * (1 << 24));
        if (d >= 1LL << 31) return 0;
        const int64_t dd = (d * d) >> 30, ddd = (dd * d) >> 30;
        int64_t weight;
        if (d < 1LL << 30)
            weight = (12 * (1 << 24) - 9 * b - 6 * c) * ddd + (-18 * (1 << 24) + 12 * b + 6 * c) * dd +
                     (6 * (1 << 24) - 2 * b) * (1 << 30);
        else
            weight = (-b - 6 * c) * ddd + (6 * b + 30 * c) * dd + (-12 * b - 48 * c) * d + (8 * b + 24 * c) * (1 << 30);
        return weight / ((1LL << 54) / one);
    }
    }
}

// Builds a centered 1D swscale filter from `src` to `dst` samples (matching `initFilter` on x86):
// horizontal uses 14-bit weights (taps padded to multiple of 4), vertical uses 12-bit weights (multiple of 2, or 1).
inline Filter plane_filter(int src, int dst, int scaler, bool vertical) {
    Filter out;
    if (src < 1 || dst < 1) return out;
    out.keeps_size = src == dst;
    const int one = vertical ? 1 << 12 : 1 << 14;
    int align = vertical ? 2 : 4;
    const int64_t step = ((static_cast<int64_t>(src) << 16) + (dst >> 1)) / dst;
    int log2_ratio = 0;
    for (unsigned ratio = static_cast<unsigned>(src / dst); ratio >>= 1;) log2_ratio++;
    const int64_t fone = 1LL << (54 - std::min(log2_ratio, 8));
    const int position = 128;  // Sample center in 1/256-sample units.

    std::vector<int32_t> starts(dst);
    std::vector<int64_t> weights;
    int taps;
    if (std::llabs(step - 0x10000) < 10) {  // Same size: single identity tap.
        taps = 1;
        weights.assign(dst, fone);
        for (int i = 0; i < dst; i++) starts[i] = i;
    } else {
        const int size_factor = scaler == SCALER_BICUBIC ? 4 : scaler == SCALER_BILINEAR ? 2 : scaler == SCALER_SPLINE ? 20 : 6;
        taps = step <= 1 << 16 ? 1 + size_factor : 1 + (size_factor * src + dst - 1) / dst;
        taps = std::max(std::min(taps, src - 2), 1);
        weights.assign(static_cast<size_t>(dst) * taps, 0);
        int64_t centre = ((position * step) >> 7) - ((position * 0x10000LL) >> 7);
        for (int i = 0; i < dst; i++) {
            int first = static_cast<int>((centre - (taps - 2) * (1LL << 16)) / (1 << 17));
            starts[i] = first;
            for (int j = 0; j < taps; j++, first++) {
                int64_t d = std::llabs(static_cast<int64_t>(first) * (1 << 17) - centre) << 13;
                if (step > 1 << 16) d = d * dst / src;
                weights[static_cast<size_t>(i) * taps + j] = raw_weight(scaler, d, fone);
            }
            centre += 2 * step;
        }
    }

    // Trim negligible leading/trailing weights below `SWS_MAX_REDUCE_CUTOFF` to minimize tap count.
    const double cut_off = 0.002 * static_cast<double>(fone);  // swscale SWS_MAX_REDUCE_CUTOFF.
    int needed = 0;
    for (int i = dst - 1; i >= 0; i--) {
        int64_t *row = weights.data() + static_cast<size_t>(i) * taps;
        int64_t sum = 0;
        for (int j = 0; j < taps; j++) {
            sum += std::llabs(row[0]);
            if (static_cast<double>(sum) > cut_off || (i < dst - 1 && starts[i] >= starts[i + 1])) break;
            std::copy(row + 1, row + taps, row);
            row[taps - 1] = 0;
            starts[i]++;
        }
        int kept = taps;
        sum = 0;
        for (int j = taps - 1; j > 0; j--) {
            sum += std::llabs(row[j]);
            if (static_cast<double>(sum) > cut_off) break;
            kept--;
        }
        needed = std::max(needed, kept);
    }
    if (needed == 1 && align == 2) align = 1;
    const int size = (needed + align - 1) & ~(align - 1);
    if (size >= 256) return out;  // Exceeds swscale MAX_FILTER_SIZE (would cascade in two stages).
    std::vector<int64_t> sized(static_cast<size_t>(dst) * size, 0);
    for (int i = 0; i < dst; i++)
        for (int j = 0; j < size && j < taps; j++)
            sized[static_cast<size_t>(i) * size + j] = weights[static_cast<size_t>(i) * taps + j];

    // Fold out-of-bounds tap weights onto the first or last valid edge sample.
    for (int i = 0; i < dst; i++) {
        int64_t *row = sized.data() + static_cast<size_t>(i) * size;
        if (starts[i] < 0) {
            for (int j = 1; j < size; j++) {
                const int left = std::max(j + starts[i], 0);
                row[left] += row[j];
                row[j] = 0;
            }
            starts[i] = 0;
        }
        if (starts[i] + size > src) {
            const int shift = starts[i] + std::min(size - src, 0);
            int64_t outside = 0;
            for (int j = size - 1; j >= 0; j--) {
                if (starts[i] + j >= src) {
                    outside += row[j];
                    row[j] = 0;
                }
            }
            for (int j = size - 1; j >= 0; j--) row[j] = j < shift ? 0 : row[j - shift];
            starts[i] -= shift;
            row[src - 1 - starts[i]] += outside;
        }
    }

    // Normalize weights to sum to `one` using error-diffusion rounding.
    out.taps = size;
    out.starts = std::move(starts);
    out.weights.assign(static_cast<size_t>(dst) * size, 0);
    for (int i = 0; i < dst; i++) {
        const int64_t *row = sized.data() + static_cast<size_t>(i) * size;
        int64_t sum = 0, error = 0;
        for (int j = 0; j < size; j++) sum += row[j];
        sum = (sum + one / 2) / one;
        if (!sum) sum = 1;
        for (int j = 0; j < size; j++) {
            const int64_t v = row[j] + error;
            const int64_t rounded = (v >= 0 ? v + (sum >> 1) : v - (sum >> 1)) / sum;
            out.weights[static_cast<size_t>(i) * size + j] = static_cast<int16_t>(rounded);
            error = v - rounded * sum;
        }
    }
    return out;
}

// Returns the number of output rows handled by swscale's SIMD vertical pass (all except the last 2 luma rows
// and their corresponding chroma rows, per `swscale.c`: `dstY >= dst_h - 2`).
inline int simd_rows(int luma_rows, bool chroma) { return chroma ? (luma_rows - 1) / 2 : luma_rows - 2; }

// Selects the exact vertical-pass rounding quirk of a given FFmpeg build:
// - x86 SIMD (`simd_rows > 0`, `!arm64`): 8-bit accumulates high 16-bit products in int16.
// - arm64 NEON (`simd_rows > 0`, `arm64`): 10-bit tail (`width % 8`) in `ff_yuv2planeX_10_neon` reads int16 as uint16.
// - C (`simd_rows == 0`): standard 32-bit accumulation throughout.
struct PlaneRounding {
    int simd_rows = 0;
    bool arm64 = false;
};

// FFmpeg vertical-pass rounding variant, probed at runtime by `decode_plan.cpp`'s scale check.
enum Rounding { ROUNDING_X86 = 0, ROUNDING_C = 1, ROUNDING_ARM64 = 2 };

// Returns `PlaneRounding` for a plane given the overall scaled `luma_rows` and FFmpeg `rounding` mode.
inline PlaneRounding plane_rounding(int rounding, int luma_rows, bool chroma) {
    return {rounding == ROUNDING_C ? 0 : simd_rows(luma_rows, chroma), rounding == ROUNDING_ARM64};
}

// Reusable working buffers for CPU scaling across frames.
struct ScaleScratch {
    std::vector<int16_t> rows;          // Horizontal-pass intermediates (`ow` samples per needed input row).
    std::vector<int16_t> line;          // Padded single input row (`read_line`).
    std::vector<int32_t> sums;          // 32-bit vertical-pass accumulators for one output row.
    std::vector<int16_t> short_sums;    // 16-bit vertical-pass accumulators matching x86 8-bit SIMD.
    std::vector<const int16_t *> taps;  // Pointers to the `fv.taps` intermediate rows for one output row.
};

// Unpacks one input row (8-bit with optional `widen`, or 16-bit right-shifted by `in_shift`, stride `step`)
// into signed 16-bit `line`, clamping the rightmost sample across `pad` trailing entries for edge taps.
inline void read_line(const uint8_t *row, size_t step, bool in_wide, int in_shift, int widen, int w, int pad,
                      int16_t *line) {
    if (in_wide) {
        for (int x = 0; x < w; x++) {
            line[x] = static_cast<int16_t>(*reinterpret_cast<const uint16_t *>(row + x * step) >> in_shift);
        }
    } else if (widen == WIDEN_NONE) {
        for (int x = 0; x < w; x++) line[x] = row[x * step];
    } else {
        const int top_bits = widen == WIDEN_REPEAT ? 6 : 8;  // Shift by 8 yields 0 (no top-bit repeat).
        for (int x = 0; x < w; x++) line[x] = static_cast<int16_t>((row[x * step] << 2) | (row[x * step] >> top_bits));
    }
    std::fill(line + w, line + w + pad, line[w - 1]);
}

#if defined(__SSE2__) || defined(_M_X64)
#define SCALE_FILTER_SSE2 1

// Accumulates `taps` (multiple of 4) sample*weight products into 4 int32 partial sums via `pmaddwd`.
inline __m128i tap_sums(const int16_t *sample, const int16_t *weight, int taps) {
    __m128i sums = _mm_setzero_si128();
    int k = 0;
    for (; k + 8 <= taps; k += 8) {
        const __m128i s = _mm_loadu_si128(reinterpret_cast<const __m128i *>(sample + k));
        const __m128i w = _mm_loadu_si128(reinterpret_cast<const __m128i *>(weight + k));
        sums = _mm_add_epi32(sums, _mm_madd_epi16(s, w));
    }
    if (k < taps) {
        const __m128i s = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(sample + k));
        const __m128i w = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(weight + k));
        sums = _mm_add_epi32(sums, _mm_madd_epi16(s, w));
    }
    return sums;
}

// Computes 4 horizontal-pass output samples in parallel (matching swscale's SSE2 `hScale`),
// horizontally reducing the 4 partial sums, shifting, and saturating to int16.
// Integer addition is associative and filter outputs never dip below -32768, so results match scalar exactly.
inline void row_pass_4(const int16_t *line, const int32_t *starts, const int16_t *weight, int taps, int shift,
                       int16_t *out) {
    const __m128i a = tap_sums(line + starts[0], weight, taps);
    const __m128i b = tap_sums(line + starts[1], weight + taps, taps);
    const __m128i c = tap_sums(line + starts[2], weight + 2 * taps, taps);
    const __m128i d = tap_sums(line + starts[3], weight + 3 * taps, taps);
    // Pairwise transpose-add: [a0+a2, b0+b2, a1+a3, b1+b3] and [c0+c2, d0+d2, c1+c3, d1+d3].
    const __m128i ab = _mm_add_epi32(_mm_unpacklo_epi32(a, b), _mm_unpackhi_epi32(a, b));
    const __m128i cd = _mm_add_epi32(_mm_unpacklo_epi32(c, d), _mm_unpackhi_epi32(c, d));
    // Final horizontal reduction into [sum(a), sum(b), sum(c), sum(d)].
    const __m128i total = _mm_add_epi32(_mm_unpacklo_epi64(ab, cd), _mm_unpackhi_epi64(ab, cd));
    const __m128i shifted = _mm_sra_epi32(total, _mm_cvtsi32_si128(shift));
    _mm_storel_epi64(reinterpret_cast<__m128i *>(out), _mm_packs_epi32(shifted, shifted));
}
#elif defined(__aarch64__)
#define SCALE_FILTER_NEON 1

// NEON counterpart to `tap_sums`: accumulates `taps` (multiple of 4) sample*weight products into 4 int32 lanes via `vmlal`.
inline int32x4_t tap_sums(const int16_t *sample, const int16_t *weight, int taps) {
    int32x4_t sums = vdupq_n_s32(0);
    int k = 0;
    for (; k + 8 <= taps; k += 8) {
        const int16x8_t s = vld1q_s16(sample + k);
        const int16x8_t w = vld1q_s16(weight + k);
        sums = vmlal_s16(sums, vget_low_s16(s), vget_low_s16(w));
        sums = vmlal_high_s16(sums, s, w);
    }
    if (k < taps) {
        sums = vmlal_s16(sums, vld1_s16(sample + k), vld1_s16(weight + k));
    }
    return sums;
}

// NEON counterpart to `row_pass_4`, producing bit-identical output via pairwise adds (`vpaddq_s32`) and saturating narrow.
inline void row_pass_4(const int16_t *line, const int32_t *starts, const int16_t *weight, int taps, int shift,
                       int16_t *out) {
    const int32x4_t a = tap_sums(line + starts[0], weight, taps);
    const int32x4_t b = tap_sums(line + starts[1], weight + taps, taps);
    const int32x4_t c = tap_sums(line + starts[2], weight + 2 * taps, taps);
    const int32x4_t d = tap_sums(line + starts[3], weight + 3 * taps, taps);
    // Pairwise reduce [a0+a1, a2+a3, b0+b1, b2+b3] and [c.., d..] into [sum(a), sum(b), sum(c), sum(d)].
    const int32x4_t total = vpaddq_s32(vpaddq_s32(a, b), vpaddq_s32(c, d));
    vst1_s16(out, vqmovn_s32(vshlq_s32(total, vdupq_n_s32(-shift))));
}
#endif

// Horizontal filter pass over one input row into swscale's 15-bit intermediate format.
// `Taps` > 0 specializes common tap counts for better codegen; `Taps == 0` uses `fh.taps`.
template <int Taps>
inline void row_pass(const int16_t *line, const Filter &fh, int ow, bool ten_bit, int16_t *out) {
    const int taps = Taps ? Taps : fh.taps;
    const int shift = ten_bit ? 9 : 7;
    if (fh.keeps_size) {  // Identity filter (single weight 1 << 14): shift directly.
        for (int i = 0; i < ow; i++) out[i] = static_cast<int16_t>(line[i] << (14 - shift));
        return;
    }
    const int16_t *weight = fh.weights.data();
    int x = 0;
#if defined(SCALE_FILTER_SSE2) || defined(SCALE_FILTER_NEON)
    for (; x + 4 <= ow; x += 4, weight += 4 * taps) row_pass_4(line, fh.starts.data() + x, weight, taps, shift, out + x);
#endif
    for (; x < ow; x++, weight += taps) {
        const int16_t *sample = line + fh.starts[x];
        int32_t sum = 0;
        for (int k = 0; k < taps; k++) sum += sample[k] * weight[k];
        out[x] = static_cast<int16_t>(std::min(sum >> shift, 32767));
    }
}

// Stores clamped output sample `value` shifted left by `out_shift` as 16-bit (`ten_bit`) or 8-bit.
inline void put_sample(uint8_t *out, int x, int value, bool ten_bit, int out_shift) {
    const unsigned sample = static_cast<unsigned>(value) << out_shift;
    if (ten_bit) {
        reinterpret_cast<uint16_t *>(out)[x] = static_cast<uint16_t>(sample);
    } else {
        out[x] = static_cast<uint8_t>(sample);
    }
}

// Vertical filter pass for one output row, reproducing swscale's exact rounding for C, x86 8-bit SIMD (`simd`),
// and arm64 10-bit NEON tail (`neon_tail`). Outer loop over taps keeps inner row loops auto-vectorizable.
inline void column_pass(const int16_t *const *rows, const int16_t *weight, int taps, int ow, bool ten_bit, bool simd,
                        bool neon_tail, int out_shift, uint8_t *out, ScaleScratch &scratch) {
    if (taps == 1) {
        const int16_t *row = rows[0];
        for (int x = 0; x < ow; x++) {
            const int value = ten_bit ? std::clamp((row[x] + 16) >> 5, 0, 1023) : std::clamp((row[x] + 64) >> 7, 0, 255);
            put_sample(out, x, value, ten_bit, out_shift);
        }
        return;
    }
    if (simd && !ten_bit) {
        int16_t *sums = scratch.short_sums.data();
        std::fill(sums, sums + ow, static_cast<int16_t>((((taps - 1) << 3) + 64) >> 4));
        for (int k = 0; k < taps; k++) {
            const int16_t *row = rows[k];
            const int w = weight[k];
            for (int x = 0; x < ow; x++) sums[x] = static_cast<int16_t>(sums[x] + ((w * row[x]) >> 16));
        }
        for (int x = 0; x < ow; x++) put_sample(out, x, std::clamp(sums[x] >> 3, 0, 255), false, out_shift);
        return;
    }
    int32_t *sums = scratch.sums.data();
    std::fill(sums, sums + ow, ten_bit ? 1 << 16 : 64 << 12);
    for (int k = 0; k < taps; k++) {
        const int16_t *row = rows[k];
        const int w = weight[k];
        for (int x = 0; x < ow; x++) sums[x] += row[x] * w;
    }
    if (ten_bit) {
        const int tail = neon_tail ? ow - ow % 8 : ow;
        for (int x = 0; x < tail; x++) put_sample(out, x, std::clamp(sums[x] >> 17, 0, 1023), true, out_shift);
        for (int x = tail; x < ow; x++) {  // 64-bit accumulator required because uint16 intermediate * weight can overflow int32.
            int64_t sum = 1 << 16;
            for (int k = 0; k < taps; k++) sum += static_cast<int64_t>(static_cast<uint16_t>(rows[k][x])) * weight[k];
            put_sample(out, x, static_cast<int>(std::clamp<int64_t>(sum >> 17, 0, 1023)), true, out_shift);
        }
    } else {
        for (int x = 0; x < ow; x++) put_sample(out, x, std::clamp(sums[x] >> 19, 0, 255), false, out_shift);
    }
}

// Scales output rows `[first, last)` of one plane on the CPU into packed `out`, reading only the
// needed input rows so independent horizontal bands can run in parallel with per-band `scratch`.
inline void scale_rows(const uint8_t *in, size_t pitch, size_t step, bool in_wide, int in_shift, int widen, int w,
                       int h, const Filter &fh, const Filter &fv, PlaneRounding rounding, uint8_t *out, int ow,
                       int first, int last, int out_shift, ScaleScratch &scratch) {
    if (first >= last) return;
    const bool ten_bit = in_wide || widen != WIDEN_NONE;
    const auto input_row = [&fv, h](int y, int k) { return std::min(fv.starts[y] + k, h - 1); };
    int top = h, bottom = 0;  // Input row range `[top, bottom)` needed for output rows `[first, last)`.
    for (int y = first; y < last; y++) {
        top = std::min(top, input_row(y, 0));
        bottom = std::max(bottom, input_row(y, fv.taps - 1) + 1);
    }
    scratch.rows.resize(static_cast<size_t>(ow) * (bottom - top));
    scratch.line.resize(static_cast<size_t>(w) + fh.taps);
    scratch.sums.resize(ow);
    scratch.short_sums.resize(ow);
    scratch.taps.resize(fv.taps);
    for (int y = top; y < bottom; y++) {
        read_line(in + y * pitch, step, in_wide, in_shift, widen, w, fh.taps, scratch.line.data());
        int16_t *row = scratch.rows.data() + static_cast<size_t>(y - top) * ow;
        switch (fh.taps) {  // Specialize common 4-tap and 8-tap cases (upscaling and 2x downscaling).
        case 4: row_pass<4>(scratch.line.data(), fh, ow, ten_bit, row); break;
        case 8: row_pass<8>(scratch.line.data(), fh, ow, ten_bit, row); break;
        default: row_pass<0>(scratch.line.data(), fh, ow, ten_bit, row); break;
        }
    }
    const size_t out_pitch = static_cast<size_t>(ow) * (ten_bit ? 2 : 1);
    for (int y = first; y < last; y++) {
        for (int k = 0; k < fv.taps; k++) {
            scratch.taps[k] = scratch.rows.data() + static_cast<size_t>(input_row(y, k) - top) * ow;
        }
        const bool simd = y < rounding.simd_rows;
        column_pass(scratch.taps.data(), fv.weights.data() + static_cast<size_t>(y) * fv.taps, fv.taps, ow, ten_bit,
                    simd && !rounding.arm64, simd && rounding.arm64, out_shift, out + y * out_pitch, scratch);
    }
}

// Convenience wrapper scaling all `oh` rows of a plane.
inline void scale_plane(const uint8_t *in, size_t pitch, size_t step, bool in_wide, int in_shift, int widen, int w,
                        int h, const Filter &fh, const Filter &fv, PlaneRounding rounding, uint8_t *out, int ow,
                        int oh, int out_shift, ScaleScratch &scratch) {
    scale_rows(in, pitch, step, in_wide, in_shift, widen, w, h, fh, fv, rounding, out, ow, 0, oh, out_shift, scratch);
}
