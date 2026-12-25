// Butteraugli's kernels for CPUs with AVX-512 F, DQ, BW, CD and VL (butteraugli_kernels.h).
#include <immintrin.h>

#include "butteraugli_kernel_parts.h"
#include "butteraugli_kernels.h"

namespace vml::butteraugli {
namespace {

VML_FORCE_INLINE __m512 set(float value) { return _mm512_set1_ps(value); }

// x limited to [-limit, limit].
VML_FORCE_INLINE __m512 clamp(__m512 x, float limit) {
    return _mm512_min_ps(_mm512_max_ps(x, set(-limit)), set(limit));
}

// ---- The conversion to XYB ----

// libjxl's FastLog2f: the exponent plus a rational polynomial of the mantissa.
VML_FORCE_INLINE __m512 log2(__m512 x) {
    const __m512i bits = _mm512_castps_si512(x);
    const __m512i exponent = _mm512_srai_epi32(_mm512_sub_epi32(bits, _mm512_set1_epi32(kTwoThirdsBits)), 23);
    const __m512 mantissa = _mm512_castsi512_ps(_mm512_sub_epi32(bits, _mm512_slli_epi32(exponent, 23)));
    const __m512 m = _mm512_sub_ps(mantissa, set(1.0f));
    const __m512 p = _mm512_fmadd_ps(_mm512_fmadd_ps(set(kLog2P[2]), m, set(kLog2P[1])), m, set(kLog2P[0]));
    const __m512 q = _mm512_fmadd_ps(_mm512_fmadd_ps(set(kLog2Q[2]), m, set(kLog2Q[1])), m, set(kLog2Q[0]));
    return _mm512_add_ps(_mm512_div_ps(p, q), _mm512_cvtepi32_ps(exponent));
}

// libjxl's Gamma, for x > 0.
VML_FORCE_INLINE __m512 gamma(__m512 x) {
    return _mm512_fmadd_ps(set(kGammaScale), log2(_mm512_add_ps(x, set(kGammaBias))), set(kGammaOffset));
}

// OpsinAbsorbance's output `c`.
VML_FORCE_INLINE __m512 absorbance(int c, __m512 r, __m512 g, __m512 b) {
    const __m512 with_blue = _mm512_fmadd_ps(set(kAbsorbance[c][2]), b, set(kAbsorbanceBias[c]));
    const __m512 with_green = _mm512_fmadd_ps(set(kAbsorbance[c][1]), g, with_blue);
    return _mm512_fmadd_ps(set(kAbsorbance[c][0]), r, with_green);
}

void opsin(const float* const rgb[3], const float* const blurred[3], float intensity_target, std::size_t width,
           float* const xyb[3]) {
    const __m512 target = set(intensity_target);
    for (std::size_t x = 0; x < width; x += 16) {
        const auto nits = [&](const float* row) { return _mm512_mul_ps(_mm512_load_ps(row + x), target); };
        const __m512 r = nits(rgb[0]), g = nits(rgb[1]), b = nits(rgb[2]);
        const __m512 blurred_r = nits(blurred[0]), blurred_g = nits(blurred[1]), blurred_b = nits(blurred[2]);
        // The gamma function's slope at the blurred value, on the value itself.
        const auto adapted = [&](int c) {
            const __m512 least = set(kAbsorbanceBias[c]);
            const __m512 around = _mm512_max_ps(absorbance(c, blurred_r, blurred_g, blurred_b), least);
            const __m512 sensitivity = _mm512_max_ps(_mm512_div_ps(gamma(around), around), set(kMinSensitivity));
            return _mm512_max_ps(_mm512_mul_ps(absorbance(c, r, g, b), sensitivity), least);
        };
        const __m512 mixed0 = adapted(0);
        const __m512 mixed1 = adapted(1);
        _mm512_store_ps(xyb[0] + x, _mm512_sub_ps(mixed0, mixed1));
        _mm512_store_ps(xyb[1] + x, _mm512_add_ps(mixed0, mixed1));
        _mm512_store_ps(xyb[2] + x, adapted(2));
    }
}

// ---- The Gaussian blurs ----

// The pairs of taps kPair % 4, ..., kPair - 4, kPair, added in this order.
template <int kRadius, int kPair>
VML_FORCE_INLINE __m512 pairs_to(const float* first, std::ptrdiff_t step, const float* weights) {
    const __m512 taps =
        _mm512_add_ps(_mm512_loadu_ps(first + kPair * step), _mm512_loadu_ps(first + (2 * kRadius - kPair) * step));
    const __m512 pair = _mm512_mul_ps(taps, set(weights[kPair]));
    if constexpr (kPair < 4) {
        return pair;
    } else {
        return _mm512_add_ps(pairs_to<kRadius, kPair - 4>(first, step, weights), pair);
    }
}

template <int kRadius>
VML_FORCE_INLINE __m512 blur_vector(const float* first, std::ptrdiff_t step, const float* weights) {
    const __m512 middle = _mm512_loadu_ps(first + kRadius * step);
    __m512 sum = _mm512_mul_ps(middle, set(weights[kRadius]));
    sum = _mm512_add_ps(sum, pairs_to<kRadius, last_pair(kRadius, 0)>(first, step, weights));
    sum = _mm512_add_ps(sum, pairs_to<kRadius, last_pair(kRadius, 1)>(first, step, weights));
    sum = _mm512_add_ps(sum, pairs_to<kRadius, last_pair(kRadius, 2)>(first, step, weights));
    if constexpr (kRadius > 3) {
        sum = _mm512_add_ps(sum, pairs_to<kRadius, last_pair(kRadius, 3)>(first, step, weights));
    }
    return sum;
}

template <int kRadius>
VML_FORCE_INLINE void blur_pixels(const float* first, std::ptrdiff_t step, const float* weights, std::size_t width,
                                  float* out) {
    if (width < 16) {
        for (std::size_t x = 0; x < width; ++x)
            out[x] = blur_pixel<kRadius>(first + x, step, weights);
        return;
    }
    std::size_t x = 0;
    for (; x + 16 <= width; x += 16)
        _mm512_storeu_ps(out + x, blur_vector<kRadius>(first + x, step, weights));
    if (x == width)
        return;
    x = width - 16;  // the last pixels with some of those before them once more
    _mm512_storeu_ps(out + x, blur_vector<kRadius>(first + x, step, weights));
}

template <int kRadius>
void blur(const float* first, std::ptrdiff_t step, const float* weights, std::size_t width, float* out) {
    if (step == 1) {  // compiled for it, with simpler addresses
        blur_pixels<kRadius>(first, 1, weights, width, out);
    } else {
        blur_pixels<kRadius>(first, step, weights, width, out);
    }
}

// The four sums of pairs of one row (butteraugli_kernel_parts.h's last_pair).
struct PairSums {
    __m512 sum0, sum1, sum2, sum3;

    template <int kPair>
    VML_FORCE_INLINE void add(__m512 pair) {
        __m512& sum = kPair % 4 == 0 ? sum0 : kPair % 4 == 1 ? sum1 : kPair % 4 == 2 ? sum2 : sum3;
        sum = kPair < 4 ? pair : _mm512_add_ps(sum, pair);
    }
    template <int kRadius>
    VML_FORCE_INLINE __m512 with_middle(__m512 middle) const {
        const __m512 sum = _mm512_add_ps(_mm512_add_ps(_mm512_add_ps(middle, sum0), sum1), sum2);
        return kRadius > 3 ? _mm512_add_ps(sum, sum3) : sum;
    }
};

// Pairs kPair and on of two rows. `before` is the first row's tap kPair and `after` the second row's on the other side;
// at the end they are the two rows' middle taps.
template <int kRadius, int kPair>
VML_FORCE_INLINE void add_pairs_from(const float* first, std::ptrdiff_t step, const float* weights, __m512& before,
                                     __m512& after, PairSums& row0, PairSums& row1) {
    if constexpr (kPair < kRadius) {
        const __m512 next_before = _mm512_load_ps(first + (kPair + 1) * step);
        const __m512 next_after = _mm512_load_ps(first + (2 * kRadius - kPair) * step);
        const __m512 weight = set(weights[kPair]);
        row0.add<kPair>(_mm512_mul_ps(_mm512_add_ps(before, next_after), weight));
        row1.add<kPair>(_mm512_mul_ps(_mm512_add_ps(next_before, after), weight));
        before = next_before;
        after = next_after;
        add_pairs_from<kRadius, kPair + 1>(first, step, weights, before, after, row0, row1);
    }
}

template <int kRadius>
void blur_two_rows(const float* first, std::ptrdiff_t step, const float* weights, std::size_t width, float* out0,
                   float* out1) {
    for (std::size_t x = 0; x < width; x += 16) {
        __m512 before = _mm512_load_ps(first + x);
        __m512 after = _mm512_load_ps(first + x + (2 * kRadius + 1) * step);
        PairSums row0, row1;
        row0.sum3 = row1.sum3 = _mm512_setzero_ps();  // not used by a radius of 3
        add_pairs_from<kRadius, 0>(first + x, step, weights, before, after, row0, row1);
        const __m512 weight = set(weights[kRadius]);
        _mm512_store_ps(out0 + x, row0.with_middle<kRadius>(_mm512_mul_ps(before, weight)));
        _mm512_store_ps(out1 + x, row1.with_middle<kRadius>(_mm512_mul_ps(after, weight)));
    }
}

void weighted_rows(const float* const* rows, const float* weights, std::size_t count, float scale, std::size_t width,
                   float* out) {
    for (std::size_t x = 0; x < width; x += 16) {
        __m512 sum = _mm512_setzero_ps();
        for (std::size_t i = 0; i < count; ++i) {
            sum = _mm512_add_ps(sum, _mm512_mul_ps(_mm512_load_ps(rows[i] + x), set(weights[i])));
        }
        _mm512_store_ps(out + x, _mm512_mul_ps(sum, set(scale)));
    }
}

// ---- The split into frequency bands ----

// libjxl's RemoveRangeAroundZero: 0 within the range, and what lies beyond it.
VML_FORCE_INLINE __m512 remove_range(__m512 x, float range) { return _mm512_sub_ps(x, clamp(x, range)); }

// libjxl's AmplifyRangeAroundZero: twice the value within the range, and `range` more beyond it.
VML_FORCE_INLINE __m512 amplify_range(__m512 x, float range) { return _mm512_add_ps(x, clamp(x, range)); }

// libjxl's MaximumClamp: what lies beyond the limit counts less.
VML_FORCE_INLINE __m512 compress_above(__m512 x, float limit) {
    const __m512 within = clamp(x, limit);
    return _mm512_fmadd_ps(_mm512_sub_ps(x, within), set(kPastClamp), within);
}

void split_low(const float* const xyb[3], float* const lf[3], float* const mf[3], std::size_t width) {
    for (std::size_t x = 0; x < width; x += 16) {
        const __m512 lf_x = _mm512_load_ps(lf[0] + x);
        const __m512 lf_y = _mm512_load_ps(lf[1] + x);
        const __m512 lf_b = _mm512_load_ps(lf[2] + x);
        _mm512_store_ps(mf[0] + x, _mm512_sub_ps(_mm512_load_ps(xyb[0] + x), lf_x));
        _mm512_store_ps(mf[1] + x, _mm512_sub_ps(_mm512_load_ps(xyb[1] + x), lf_y));
        _mm512_store_ps(mf[2] + x, _mm512_sub_ps(_mm512_load_ps(xyb[2] + x), lf_b));
        // XybLowFreqToVals
        _mm512_store_ps(lf[0] + x, _mm512_mul_ps(lf_x, set(kLfXScale)));
        _mm512_store_ps(lf[1] + x, _mm512_mul_ps(lf_y, set(kLfYScale)));
        _mm512_store_ps(lf[2] + x, _mm512_mul_ps(_mm512_fmadd_ps(set(kLfYToB), lf_y, lf_b), set(kLfBScale)));
    }
}

void split_medium(const float* const raw[2], const float* const blurred[2], float* const mf[2], float* const hf[2],
                  std::size_t width) {
    for (std::size_t x = 0; x < width; x += 16) {
        const __m512 blurred_x = _mm512_load_ps(blurred[0] + x);
        const __m512 blurred_y = _mm512_load_ps(blurred[1] + x);
        const __m512 hf_x = _mm512_sub_ps(_mm512_load_ps(raw[0] + x), blurred_x);
        const __m512 hf_y = _mm512_sub_ps(_mm512_load_ps(raw[1] + x), blurred_y);
        _mm512_store_ps(mf[0] + x, remove_range(blurred_x, kRemoveMfRange));
        _mm512_store_ps(mf[1] + x, amplify_range(blurred_y, kAddMfRange));
        // SuppressXByY
        const __m512 suppress = set(kSuppress);
        const __m512 ratio = _mm512_div_ps(suppress, _mm512_fmadd_ps(hf_y, hf_y, suppress));
        const __m512 scaler = _mm512_fmadd_ps(ratio, set(kSuppressRest), set(kSuppressLeast));
        _mm512_store_ps(hf[0] + x, _mm512_mul_ps(scaler, hf_x));
        _mm512_store_ps(hf[1] + x, hf_y);
    }
}

void split_high(const float* const raw[2], const float* const blurred[2], float* const hf[2], float* const uhf[2],
                float* masking, std::size_t width) {
    const __m512 bias = set(kMaskingBias);
    const __m512 sqrt_bias = _mm512_sqrt_ps(bias);
    for (std::size_t x = 0; x < width; x += 16) {
        const __m512 blurred_x = _mm512_load_ps(blurred[0] + x);
        const __m512 hf_x = remove_range(blurred_x, kRemoveHfRange);
        const __m512 uhf_x = remove_range(_mm512_sub_ps(_mm512_load_ps(raw[0] + x), blurred_x), kRemoveUhfRange);
        const __m512 clamped_y = compress_above(_mm512_load_ps(blurred[1] + x), kMaxClampHf);
        const __m512 rest_y = _mm512_sub_ps(_mm512_load_ps(raw[1] + x), clamped_y);
        const __m512 uhf_y = _mm512_mul_ps(compress_above(rest_y, kMaxClampUhf), set(kUhfYScale));
        const __m512 hf_y = amplify_range(_mm512_mul_ps(clamped_y, set(kHfYScale)), kAddHfRange);
        _mm512_store_ps(hf[0] + x, hf_x);
        _mm512_store_ps(hf[1] + x, hf_y);
        _mm512_store_ps(uhf[0] + x, uhf_x);
        _mm512_store_ps(uhf[1] + x, uhf_y);

        const __m512 masking_x = _mm512_mul_ps(_mm512_add_ps(uhf_x, hf_x), set(kMaskingX));
        const __m512 masking_y = _mm512_fmadd_ps(uhf_y, set(kMaskingY), _mm512_mul_ps(hf_y, set(kMaskingY)));
        const __m512 squares = _mm512_fmadd_ps(masking_x, masking_x, _mm512_mul_ps(masking_y, masking_y));
        const __m512 biased = _mm512_fmadd_ps(set(kMaskingScale), _mm512_sqrt_ps(squares), bias);
        _mm512_store_ps(masking + x, _mm512_sub_ps(_mm512_sqrt_ps(biased), sqrt_bias));
    }
}

// ---- The comparison ----

// The second part of MaltaDiffMapT's difference, made in doubles: with r0's sign turned positive, what r1 lacks to
// kMaltaTooSmall * r0 or has above kMaltaTooBig * r0.
VML_FORCE_INLINE __m512d add_half_open(__m512d primary, __m512d scale, __m512d r0, __m512d r1) {
    const __m512d sign_bit = _mm512_set1_pd(-0.0);
    const __m512d sign = _mm512_and_pd(r0, sign_bit);
    const __m512d size0 = _mm512_andnot_pd(sign_bit, r0);
    const __m512d turned1 = _mm512_xor_pd(r1, sign);
    const __m512d nearest = _mm512_min_pd(_mm512_max_pd(turned1, _mm512_mul_pd(_mm512_set1_pd(kMaltaTooSmall), size0)),
                                          _mm512_mul_pd(_mm512_set1_pd(kMaltaTooBig), size0));
    return _mm512_add_pd(primary, _mm512_xor_pd(_mm512_mul_pd(scale, _mm512_sub_pd(nearest, turned1)), sign));
}

VML_FORCE_INLINE __m512d low_doubles(__m512 v) { return _mm512_cvtps_pd(_mm512_castps512_ps256(v)); }
VML_FORCE_INLINE __m512d high_doubles(__m512 v) { return _mm512_cvtps_pd(_mm512_extractf32x8_ps(v, 1)); }

void malta_differences(const float* row0, const float* row1, float norm1, float weight_0gt1, float weight_0lt1,
                       std::size_t width, float* out) {
    const __m512 sign_bit = set(-0.0f);
    for (std::size_t x = 0; x < width; x += 16) {
        const __m512 r0 = _mm512_load_ps(row0 + x);
        const __m512 r1 = _mm512_load_ps(row1 + x);
        const __m512 sizes = _mm512_add_ps(_mm512_andnot_ps(sign_bit, r0), _mm512_andnot_ps(sign_bit, r1));
        const __m512 denominator = _mm512_add_ps(set(norm1), _mm512_mul_ps(set(0.5f), sizes));
        const __m512 primary = _mm512_mul_ps(_mm512_div_ps(set(weight_0gt1), denominator), _mm512_sub_ps(r0, r1));
        const __m512 scale = _mm512_div_ps(set(weight_0lt1), denominator);
        const __m512d low = add_half_open(low_doubles(primary), low_doubles(scale), low_doubles(r0), low_doubles(r1));
        const __m512d high =
            add_half_open(high_doubles(primary), high_doubles(scale), high_doubles(r0), high_doubles(r1));
        _mm512_store_ps(out + x,
                        _mm512_insertf32x8(_mm512_castps256_ps512(_mm512_cvtpd_ps(low)), _mm512_cvtpd_ps(high), 1));
    }
}

// The pixels around one vector of differences, the one at column `x` of the middle row. The rows' addresses are worked
// out once and the offsets are template arguments: some compilers otherwise compute every pixel's address anew.
struct Around {
    const float* rows[2 * kMaltaReach + 1];
    std::size_t x = 0;

    Around(const float* middle, std::ptrdiff_t stride) {
        for (int y = -kMaltaReach; y <= kMaltaReach; ++y)
            rows[y + kMaltaReach] = middle + y * stride;
    }
    template <int kY, int kX>
    VML_FORCE_INLINE __m512 load() const {
        return _mm512_loadu_ps(rows[kY + kMaltaReach] + x + kX);
    }
    // A pixel of a line, and the one across from it.
    template <Offset kOffset>
    VML_FORCE_INLINE __m512 at() const {
        return load<kOffset.y, kOffset.x>();
    }
    template <Offset kOffset>
    VML_FORCE_INLINE __m512 across() const {
        return load<-kOffset.y, -kOffset.x>();
    }
};

// The sums of lines of nine, seven and five pixels, grouped as libjxl's Sum.
template <int kLine>
VML_FORCE_INLINE __m512 long_line(const Around& around) {
    constexpr Offset a = kLongLines[kLine][0], b = kLongLines[kLine][1], c = kLongLines[kLine][2],
                     d = kLongLines[kLine][3];
    const __m512 before =
        _mm512_add_ps(_mm512_add_ps(around.at<a>(), around.at<b>()), _mm512_add_ps(around.at<c>(), around.at<d>()));
    const __m512 after = _mm512_add_ps(_mm512_add_ps(around.load<0, 0>(), around.across<d>()),
                                       _mm512_add_ps(around.across<c>(), around.across<b>()));
    return _mm512_add_ps(_mm512_add_ps(before, after), around.across<a>());
}
template <int kLine>
VML_FORCE_INLINE __m512 short_line(const Around& around) {
    constexpr Offset a = kShortLines[kLine][0], b = kShortLines[kLine][1], c = kShortLines[kLine][2];
    const __m512 after = _mm512_add_ps(_mm512_add_ps(around.load<0, 0>(), around.across<c>()),
                                       _mm512_add_ps(around.across<b>(), around.across<a>()));
    return _mm512_add_ps(_mm512_add_ps(around.at<a>(), around.at<b>()), _mm512_add_ps(around.at<c>(), after));
}
template <int kLine>
VML_FORCE_INLINE __m512 lf_line(const Around& around) {
    constexpr Offset a = kLfLines[kLine][0], b = kLfLines[kLine][1];
    const __m512 after = _mm512_add_ps(around.across<b>(), around.across<a>());
    return _mm512_add_ps(_mm512_add_ps(around.at<a>(), around.at<b>()), _mm512_add_ps(around.load<0, 0>(), after));
}

VML_FORCE_INLINE __m512 add_square(__m512 sum, __m512 v) { return _mm512_fmadd_ps(v, v, sum); }

void add_malta(const float* differences, std::ptrdiff_t stride, std::size_t width, float* sums) {
    Around around(differences, stride);
    for (std::size_t x = 0; x < width; x += 16) {
        around.x = x;
        const __m512 long0 = long_line<0>(around);
        __m512 sum = _mm512_mul_ps(long0, long0);
        sum = add_square(sum, long_line<1>(around));
        sum = add_square(sum, short_line<0>(around));
        sum = add_square(sum, short_line<1>(around));
        const __m512 long2 = long_line<2>(around);
        const __m512 long3 = long_line<3>(around);
        const __m512 long4 = long_line<4>(around);
        const __m512 long5 = long_line<5>(around);
        sum = add_square(add_square(add_square(add_square(sum, long2), long3), long4), long5);
        sum = add_square(sum, short_line<2>(around));
        sum = add_square(sum, short_line<3>(around));
        sum = add_square(sum, short_line<4>(around));
        sum = add_square(sum, short_line<5>(around));
        sum = add_square(add_square(add_square(add_square(sum, long5), long4), long3), long2);
        _mm512_store_ps(sums + x, _mm512_add_ps(_mm512_load_ps(sums + x), sum));
    }
}

// The squares of LF lines 0 to kLine, added in this order.
template <int kLine>
VML_FORCE_INLINE __m512 lf_lines_to(const Around& around) {
    if constexpr (kLine == 0) {
        const __m512 line = lf_line<0>(around);
        return _mm512_mul_ps(line, line);
    } else {
        // First: 16 lines at once would not fit the registers.
        const __m512 before = lf_lines_to<kLine - 1>(around);
        return add_square(before, lf_line<kLine>(around));
    }
}

void add_malta_lf(const float* differences, std::ptrdiff_t stride, std::size_t width, float* sums) {
    Around around(differences, stride);
    for (std::size_t x = 0; x < width; x += 16) {
        around.x = x;
        const __m512 sum = lf_lines_to<kLfLineCount - 1>(around);
        _mm512_store_ps(sums + x, _mm512_add_ps(_mm512_load_ps(sums + x), sum));
    }
}

VML_FORCE_INLINE __m512 difference(const float* row0, const float* row1) {
    return _mm512_sub_ps(_mm512_load_ps(row0), _mm512_load_ps(row1));
}

void add_squared_difference(const float* row0, const float* row1, float weight, std::size_t width, float* sums) {
    for (std::size_t x = 0; x < width; x += 16) {
        const __m512 diff = difference(row0 + x, row1 + x);
        _mm512_store_ps(sums + x, _mm512_fmadd_ps(_mm512_mul_ps(diff, diff), set(weight), _mm512_load_ps(sums + x)));
    }
}

void set_squared_difference(const float* row0, const float* row1, float weight, std::size_t width, float* sums) {
    for (std::size_t x = 0; x < width; x += 16) {
        const __m512 diff = difference(row0 + x, row1 + x);
        _mm512_store_ps(sums + x, _mm512_mul_ps(_mm512_mul_ps(diff, diff), set(weight)));
    }
}

void add_asymmetric_difference(const float* row0, const float* row1, float weight_0gt1, float weight_0lt1,
                               std::size_t width, float* sums) {
    const __m512 sign_bit = set(-0.0f);
    for (std::size_t x = 0; x < width; x += 16) {
        const __m512 value0 = _mm512_load_ps(row0 + x);
        const __m512 value1 = _mm512_load_ps(row1 + x);
        const __m512 diff = _mm512_sub_ps(value0, value1);
        const __m512 primary = _mm512_fmadd_ps(_mm512_mul_ps(diff, diff), set(weight_0gt1), _mm512_load_ps(sums + x));
        // As in add_half_open: how far value1 lies outside [kAsymmetricTooSmall * value0, value0]. Only its square
        // counts, not its sign.
        const __m512 size0 = _mm512_andnot_ps(sign_bit, value0);
        const __m512 turned1 = _mm512_xor_ps(value1, _mm512_and_ps(value0, sign_bit));
        const __m512 nearest =
            _mm512_min_ps(_mm512_max_ps(turned1, _mm512_mul_ps(set(kAsymmetricTooSmall), size0)), size0);
        const __m512 outside = _mm512_sub_ps(nearest, turned1);
        _mm512_store_ps(sums + x, _mm512_fmadd_ps(set(weight_0lt1), _mm512_mul_ps(outside, outside), primary));
    }
}

void add_masking_difference(const float* blurred0, const float* blurred1, std::size_t width, float* sums) {
    for (std::size_t x = 0; x < width; x += 16) {
        const __m512 diff = difference(blurred0 + x, blurred1 + x);
        const __m512 scaled = _mm512_mul_ps(set(kMaskingDifferenceScale), diff);
        _mm512_store_ps(sums + x, _mm512_fmadd_ps(scaled, diff, _mm512_load_ps(sums + x)));
    }
}

void fuzzy_erosion(const float* above, const float* row, const float* below, std::size_t width, float* out) {
    for (std::size_t x = 0; x < width; x += 16) {
        // The three smallest values so far, in rising order (for values >= 0).
        __m512 least0 = _mm512_loadu_ps(row + x);
        __m512 least1 = _mm512_add_ps(least0, least0);
        __m512 least2 = least1;
        const auto keep_least = [&](const float* at) {
            const __m512 v = _mm512_loadu_ps(at + x);
            const __m512 not0 = _mm512_max_ps(least0, v);
            const __m512 not1 = _mm512_max_ps(least1, not0);
            least0 = _mm512_min_ps(least0, v);
            least1 = _mm512_min_ps(least1, not0);
            least2 = _mm512_min_ps(least2, not1);
        };
        keep_least(row - kErosionStep);
        keep_least(row + kErosionStep);
        keep_least(above - kErosionStep);
        keep_least(above);
        keep_least(above + kErosionStep);
        keep_least(below - kErosionStep);
        keep_least(below);
        keep_least(below + kErosionStep);
        const __m512 with1 = _mm512_mul_ps(set(kErosionWeights[1]), least1);
        const __m512 with0 = _mm512_fmadd_ps(set(kErosionWeights[0]), least0, with1);
        _mm512_storeu_ps(out + x, _mm512_fmadd_ps(set(kErosionWeights[2]), least2, with0));
    }
}

// libjxl's MaskY or MaskDcY.
VML_FORCE_INLINE __m256 mask_of(const Mask& mask, __m512d delta) {
    const __m512d divisor = _mm512_fmadd_pd(_mm512_set1_pd(mask.scaler), delta, _mm512_set1_pd(mask.offset));
    const __m512d c = _mm512_div_pd(_mm512_set1_pd(mask.multiplier), divisor);
    const __m512d root = _mm512_mul_pd(_mm512_set1_pd(kGlobalScale), _mm512_add_pd(_mm512_set1_pd(1.0), c));
    return _mm512_cvtpd_ps(_mm512_mul_pd(root, root));
}

// The 8 pixels at x.
VML_FORCE_INLINE void combine_at(std::size_t x, const float* mask, const float* const dc[3], const float* const ac[3],
                                 float x_multiplier, float* out) {
    const __m512d delta = _mm512_cvtps_pd(_mm256_loadu_ps(mask + x));
    // libjxl's MaskColor
    const auto masked = [&](const float* const rows[3], __m256 by) {
        const __m256 color0 = _mm256_mul_ps(_mm256_loadu_ps(rows[0] + x), _mm256_set1_ps(x_multiplier));
        const __m256 with0 = _mm256_fmadd_ps(color0, by, _mm256_mul_ps(_mm256_loadu_ps(rows[1] + x), by));
        return _mm256_fmadd_ps(_mm256_loadu_ps(rows[2] + x), by, with0);
    };
    const __m256 sum = _mm256_add_ps(masked(dc, mask_of(kMaskDcY, delta)), masked(ac, mask_of(kMaskY, delta)));
    _mm256_storeu_ps(out + x, _mm256_sqrt_ps(sum));
}

void combine(const float* mask, const float* const dc[3], const float* const ac[3], float x_multiplier,
             std::size_t width, float* out) {
    std::size_t x = 0;
    for (; x + 8 <= width; x += 8)
        combine_at(x, mask, dc, ac, x_multiplier, out);
    if (x < width)
        combine_at(width - 8, mask, dc, ac, x_multiplier, out);  // some pixels are made twice
}

}  // namespace

const Kernels avx512_kernels = {
    blur_5x5_avx2,
    opsin,
    {blur<16>, blur_two_rows<16>},
    {blur<7>, blur_two_rows<7>},
    {blur<6>, blur_two_rows<6>},
    {blur<3>, blur_two_rows<3>},
    weighted_rows,
    split_low,
    split_medium,
    split_high,
    malta_differences,
    add_malta,
    add_malta_lf,
    add_squared_difference,
    set_squared_difference,
    add_asymmetric_difference,
    add_masking_difference,
    fuzzy_erosion,
    combine,
    sum_of_cubes_avx2,
};

}  // namespace vml::butteraugli
