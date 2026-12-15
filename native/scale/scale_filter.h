// The filters the GPU frame decoders scale pictures with, the same for every
// GPU maker. NVIDIA's applies them on the GPU (nvdec_frames.cpp), and so do
// Intel's and AMD's (d3d11_scale.h, a shader that gives scale_plane's picture
// below, which they check it against and fall back to).
//
// A picture scaled here is FFmpeg's scale filter's to the sample: this is
// FFmpeg 9's libswscale arithmetic (LGPL 2.1 or later; initFilter, the
// hScale and yuv2planeX functions) for a 4:2:0 picture scaled to the same
// format, as its x86 builds run it, which give the same pictures with any of
// SSE2 to AVX2, or as its C code or its arm64 builds run it (PlaneRounding
// says how the three differ). Checked against ffmpeg.exe 9.0.1 (gyan.dev)
// on 15 sizes (odd ones, width or height alone, up and down to 6x), and
// against Homebrew's arm64 ffmpeg 9.0.2 on the scale check's sizes; 8 and 10
// bits, all four scalers: identical. Its scale filter scales chroma centred
// whatever the video's chroma siting (checked on a left-sited HEVC picture),
// as here.
//
// Each output sample is two passes, as swscale makes them: along the row
// into a 15-bit intermediate, then down the column. The filters are
// swscale's integer weights: 14-bit along the rows, 12-bit down the columns.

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

// How 8-bit samples are made 10-bit before they are scaled, as FFmpeg's
// format filter makes them in front of its scale filter: v << 2, or with the
// top bits repeated (full-range luma).
enum Widen { WIDEN_NONE = 0, WIDEN_SHIFT = 1, WIDEN_REPEAT = 2 };

// One direction of one plane: output sample i is the weighted sum of `taps`
// input samples from starts[i] on. taps 0: swscale would scale this in two
// steps (a very large downscale), which is not done here.
struct Filter {
    int taps = 0;
    bool keeps_size = false;       // as many samples out as in: each output sample is the input's (row_pass)
    std::vector<int32_t> starts;   // per output sample
    std::vector<int16_t> weights;  // per output sample, `taps` each
};

// swscale's getSplineCoeff: a cubic per unit interval, continued smoothly.
inline double spline_coefficient(double a, double b, double c, double d, double distance) {
    if (distance <= 1.0) return ((d * distance + c) * distance + b) * distance + a;
    return spline_coefficient(0.0, b + 2.0 * c + 3.0 * d, c + 3.0 * d, -b - 3.0 * c - 6.0 * d, distance - 1.0);
}

// swscale's raw weight of a tap `d` from the output sample's centre (1 << 30
// per input sample, already widened by the ratio where scaling down), in
// units of `one` (fone): Mitchell-Netravali with B = 0, C = 0.6 (swscale's
// bicubic), a tent, Lanczos with 3 lobes, or swscale's natural cubic spline.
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
        const double p = -2.196152422706632;  // swscale's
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

// The filter from `src` samples to `dst`, as swscale's initFilter makes it
// for a scale filter with no extra source or destination filter on x86:
// along the rows (`vertical` false) with 14-bit weights and taps a multiple
// of 4, down the columns with 12-bit weights and taps a multiple of 2 (or a
// single tap). Every plane is sited centred, as the scale filter sites them.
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
    const int position = 128;  // the centre, in 1/256 of a sample

    std::vector<int32_t> starts(dst);
    std::vector<int64_t> weights;
    int taps;
    if (std::llabs(step - 0x10000) < 10) {  // the same size: one tap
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

    // Near-zero weights dropped from the left of each output sample's, and
    // the fewest taps that keep every sample's significant ones.
    const double cut_off = 0.002 * static_cast<double>(fone);  // swscale's SWS_MAX_REDUCE_CUTOFF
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
    if (size >= 256) return out;  // swscale's MAX_FILTER_SIZE: it would cascade
    std::vector<int64_t> sized(static_cast<size_t>(dst) * size, 0);
    for (int i = 0; i < dst; i++)
        for (int j = 0; j < size && j < taps; j++)
            sized[static_cast<size_t>(i) * size + j] = weights[static_cast<size_t>(i) * taps + j];

    // At the edges, the weights of samples outside the picture move onto
    // its first or last sample.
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

    // Normalised to `one`, each weight rounded with the error carried on.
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

// The output rows of a plane that swscale's SIMD column pass makes (SSE/AVX
// or NEON): all but those it leaves to its C code, the picture's last two
// luma rows and the chroma rows made with them (swscale.c: dstY >= dst_h -
// 2). `luma_rows` is the scaled picture's height.
inline int simd_rows(int luma_rows, bool chroma) { return chroma ? (luma_rows - 1) / 2 : luma_rows - 2; }

// How a build of FFmpeg rounds a plane's column pass: as its C code does,
// but in the rows its SIMD code makes (the first `simd_rows`, simd_rows
// above), which round otherwise on x86 at 8 bits (each tap's product's top
// 16 bits, summed in 16 bits) and on arm64 (`arm64`) at 10 bits: each row's
// last width % 8 samples, which its NEON code (ff_yuv2planeX_10_neon) leaves
// to a scalar loop that reads the row pass's 16-bit samples as unsigned (a
// negative one counts 65536 more). No rows: its C code's.
struct PlaneRounding {
    int simd_rows = 0;
    bool arm64 = false;
};

// How the FFmpeg the app runs rounds the pictures it scales: as its x86
// builds, its C code or its arm64 builds do (decode_plan.cpp's scale check
// finds which).
enum Rounding { ROUNDING_X86 = 0, ROUNDING_C = 1, ROUNDING_ARM64 = 2 };

// A plane's column-pass rounding (`rounding` a Rounding) where the
// picture's luma is scaled to `luma_rows` rows.
inline PlaneRounding plane_rounding(int rounding, int luma_rows, bool chroma) {
    return {rounding == ROUNDING_C ? 0 : simd_rows(luma_rows, chroma), rounding == ROUNDING_ARM64};
}

// The CPU scaler's working memory, kept between pictures.
struct ScaleScratch {
    std::vector<int16_t> rows;          // the row pass's output: `ow` samples for each input row
    std::vector<int16_t> line;          // one input row's samples, padded (read_line)
    std::vector<int32_t> sums;          // the column pass's sums along one output row
    std::vector<int16_t> short_sums;    // the same, in swscale's SSE/AVX code's 16 bits
    std::vector<const int16_t *> taps;  // the row pass's rows one output row reads
};

// One input row's samples as the row pass reads them: 8-bit ones widened as
// `widen` says, 16-bit ones shifted right by `in_shift` (at most 10 bits
// either way, so they fit 16 bits signed), each `step` bytes apart. The last
// is repeated `pad` times past the row's end, where a filter's taps past the
// picture's edge read it (swscale's reads clamped to the edge).
inline void read_line(const uint8_t *row, size_t step, bool in_wide, int in_shift, int widen, int w, int pad,
                      int16_t *line) {
    if (in_wide) {
        for (int x = 0; x < w; x++) {
            line[x] = static_cast<int16_t>(*reinterpret_cast<const uint16_t *>(row + x * step) >> in_shift);
        }
    } else if (widen == WIDEN_NONE) {
        for (int x = 0; x < w; x++) line[x] = row[x * step];
    } else {
        const int top_bits = widen == WIDEN_REPEAT ? 6 : 8;  // 8: none of the top bits repeated
        for (int x = 0; x < w; x++) line[x] = static_cast<int16_t>((row[x * step] << 2) | (row[x * step] >> top_bits));
    }
    std::fill(line + w, line + w + pad, line[w - 1]);
}

#if defined(__SSE2__) || defined(_M_X64)
#define SCALE_FILTER_SSE2 1

// The products of `taps` (a multiple of 4) samples and weights, summed into
// four 32-bit partial sums: pmaddwd multiplies 16-bit pairs and adds each
// pair, eight samples at a time, then four.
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

// row_pass for four output samples side by side, as swscale's SSE2 hScale
// makes them: each one's partial sums (tap_sums) added up across the four
// registers at once, shifted, and narrowed to 16 bits. The sums are exact
// 32-bit integer sums, so their order does not change them: the samples are
// the scalar loop's. Narrowing saturates where the scalar loop takes
// min(sum, 32767); below -32768 it would differ, but no filter reaches it
// (its negative weights add up to well under a quarter of its sum).
inline void row_pass_4(const int16_t *line, const int32_t *starts, const int16_t *weight, int taps, int shift,
                       int16_t *out) {
    const __m128i a = tap_sums(line + starts[0], weight, taps);
    const __m128i b = tap_sums(line + starts[1], weight + taps, taps);
    const __m128i c = tap_sums(line + starts[2], weight + 2 * taps, taps);
    const __m128i d = tap_sums(line + starts[3], weight + 3 * taps, taps);
    // a0+a2 b0+b2 a1+a3 b1+b3, and the same for c and d
    const __m128i ab = _mm_add_epi32(_mm_unpacklo_epi32(a, b), _mm_unpackhi_epi32(a, b));
    const __m128i cd = _mm_add_epi32(_mm_unpacklo_epi32(c, d), _mm_unpackhi_epi32(c, d));
    // a b c d: each output's four partial sums added
    const __m128i total = _mm_add_epi32(_mm_unpacklo_epi64(ab, cd), _mm_unpackhi_epi64(ab, cd));
    const __m128i shifted = _mm_sra_epi32(total, _mm_cvtsi32_si128(shift));
    _mm_storel_epi64(reinterpret_cast<__m128i *>(out), _mm_packs_epi32(shifted, shifted));
}
#elif defined(__aarch64__)
#define SCALE_FILTER_NEON 1

// The products of `taps` (a multiple of 4) samples and weights, summed into
// four 32-bit partial sums: smlal multiplies four pairs of 16-bit values into
// 32-bit products and adds each to its own lane (lane j: taps j, j + 4, ...),
// eight samples at a time (smlal for the low half, smlal2 for the high), then
// four.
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

// row_pass_4 for NEON: the same output samples as the SSE2 one above (and so
// the scalar loop's). Pairwise adds (addp) take the place of its unpacks to
// put each output's four partial sums together; the shift is arithmetic and
// the narrowing saturates, as there.
inline void row_pass_4(const int16_t *line, const int32_t *starts, const int16_t *weight, int taps, int shift,
                       int16_t *out) {
    const int32x4_t a = tap_sums(line + starts[0], weight, taps);
    const int32x4_t b = tap_sums(line + starts[1], weight + taps, taps);
    const int32x4_t c = tap_sums(line + starts[2], weight + 2 * taps, taps);
    const int32x4_t d = tap_sums(line + starts[3], weight + 3 * taps, taps);
    // a0+a1 a2+a3 b0+b1 b2+b3 and the same for c and d, then a b c d
    const int32x4_t total = vpaddq_s32(vpaddq_s32(a, b), vpaddq_s32(c, d));
    vst1_s16(out, vqmovn_s32(vshlq_s32(total, vdupq_n_s32(-shift))));
}
#endif

// The row pass over one row: each output sample the weighted sum of `Taps`
// samples of `line` from its start (Taps 0: fh.taps, not known when
// compiling), in swscale's 15-bit intermediate. Its products of 16-bit
// samples and weights are summed in 32 bits, as swscale's hScale functions
// sum them; a known tap count lets the compiler make each sum a few
// multiply-adds of pairs (SSE2's pmaddwd, NEON's smlal).
template <int Taps>
inline void row_pass(const int16_t *line, const Filter &fh, int ow, bool ten_bit, int16_t *out) {
    const int taps = Taps ? Taps : fh.taps;
    const int shift = ten_bit ? 9 : 7;
    if (fh.keeps_size) {  // each sample weighted 1 << 14 alone: no sum to make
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

// Writes `value` (0 to 1023, or 255 for 8-bit) shifted left by `out_shift`
// as output sample x: 16 bits for a 10-bit scale, 8 otherwise.
inline void put_sample(uint8_t *out, int x, int value, bool ten_bit, int out_shift) {
    const unsigned sample = static_cast<unsigned>(value) << out_shift;
    if (ten_bit) {
        reinterpret_cast<uint16_t *>(out)[x] = static_cast<uint16_t>(sample);
    } else {
        out[x] = static_cast<uint8_t>(sample);
    }
}

// The column pass for one output row, from `taps` rows of the row pass
// (`rows[k]` the k-th) weighted by `weight`, as swscale writes it: 8-bit
// through its SSE/AVX code (`simd`: each product's top 16 bits, summed in 16
// bits, with its rounding) or its C code, or 10-bit, the last ow % 8 samples
// as arm64's scalar loop sums them where `neon_tail` (PlaneRounding). The
// sums are made along the row, one tap at a time, which compilers vectorise;
// the 16-bit sums wrap as swscale's do, which the order of the taps does not
// change.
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
        for (int x = tail; x < ow; x++) {  // 64-bit sums, which unsigned samples need
            int64_t sum = 1 << 16;
            for (int k = 0; k < taps; k++) sum += static_cast<int64_t>(static_cast<uint16_t>(rows[k][x])) * weight[k];
            put_sample(out, x, static_cast<int>(std::clamp<int64_t>(sum >> 17, 0, 1023)), true, out_shift);
        }
    } else {
        for (int x = 0; x < ow; x++) put_sample(out, x, std::clamp(sums[x] >> 19, 0, 255), false, out_shift);
    }
}

// Scales one plane on the CPU: `in` samples (8-bit, or 16-bit shifted right
// by `in_shift`), `step` bytes apart in rows `pitch` bytes apart, `w` x `h`,
// 8-bit ones widened first as `widen` says, to `out` (`ow` x `oh`, packed),
// shifted left by `out_shift`; 8- or 16-bit samples as the scale is (10-bit
// for 16-bit or widened input), its column pass rounded as `rounding` says. Only
// output rows `first` to `last` (not included) are made, from the input rows
// they read: bands of a plane may be scaled side by side, each with its own
// `scratch`, into pictures identical to the whole plane's.
inline void scale_rows(const uint8_t *in, size_t pitch, size_t step, bool in_wide, int in_shift, int widen, int w,
                       int h, const Filter &fh, const Filter &fv, PlaneRounding rounding, uint8_t *out, int ow,
                       int first, int last, int out_shift, ScaleScratch &scratch) {
    if (first >= last) return;
    const bool ten_bit = in_wide || widen != WIDEN_NONE;
    const auto input_row = [&fv, h](int y, int k) { return std::min(fv.starts[y] + k, h - 1); };
    int top = h, bottom = 0;  // the input rows read, `bottom` past the last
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
        switch (fh.taps) {  // the counts scaling up and to half the size take (bicubic, Lanczos)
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

// scale_rows for every row of the plane (`oh` of them).
inline void scale_plane(const uint8_t *in, size_t pitch, size_t step, bool in_wide, int in_shift, int widen, int w,
                        int h, const Filter &fh, const Filter &fv, PlaneRounding rounding, uint8_t *out, int ow,
                        int oh, int out_shift, ScaleScratch &scratch) {
    scale_rows(in, pitch, step, in_wide, in_shift, widen, w, h, fh, fv, rounding, out, ow, 0, oh, out_shift, scratch);
}
