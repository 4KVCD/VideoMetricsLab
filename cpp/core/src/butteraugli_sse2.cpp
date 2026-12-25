// Butteraugli's kernels for every x86-64 CPU (butteraugli_kernels.h). SSE2 has no fused multiply-add: these round
// twice.
#include <emmintrin.h>

#include "butteraugli_kernel_parts.h"
#include "butteraugli_kernels.h"

namespace vml::butteraugli {
namespace {

VML_FORCE_INLINE __m128 set(float value) { return _mm_set1_ps(value); }

VML_FORCE_INLINE __m128 multiply_add(__m128 a, __m128 b, __m128 c) { return _mm_add_ps(_mm_mul_ps(a, b), c); }

// x limited to [-limit, limit].
VML_FORCE_INLINE __m128 clamp(__m128 x, float limit) { return _mm_min_ps(_mm_max_ps(x, set(-limit)), set(limit)); }

// ---- The 5x5 blur and the conversion to XYB ----

// Five taps around each pixel of a row, as libjxl's HorzConvolve.
VML_FORCE_INLINE __m128 blur_5(const float* at, __m128 weight0, __m128 weight1, __m128 weight2) {
    const __m128 sides1 = _mm_add_ps(_mm_loadu_ps(at - 1), _mm_loadu_ps(at + 1));
    const __m128 sides2 = _mm_add_ps(_mm_loadu_ps(at - 2), _mm_loadu_ps(at + 2));
    const __m128 middle = _mm_mul_ps(_mm_loadu_ps(at), weight0);
    return multiply_add(sides2, weight2, multiply_add(sides1, weight1, middle));
}

// libjxl's FastLog2f: the exponent plus a rational polynomial of the mantissa.
VML_FORCE_INLINE __m128 log2(__m128 x) {
    const __m128i bits = _mm_castps_si128(x);
    const __m128i exponent = _mm_srai_epi32(_mm_sub_epi32(bits, _mm_set1_epi32(kTwoThirdsBits)), 23);
    const __m128 mantissa = _mm_castsi128_ps(_mm_sub_epi32(bits, _mm_slli_epi32(exponent, 23)));
    const __m128 m = _mm_sub_ps(mantissa, set(1.0f));
    const __m128 p = multiply_add(multiply_add(set(kLog2P[2]), m, set(kLog2P[1])), m, set(kLog2P[0]));
    const __m128 q = multiply_add(multiply_add(set(kLog2Q[2]), m, set(kLog2Q[1])), m, set(kLog2Q[0]));
    return _mm_add_ps(_mm_div_ps(p, q), _mm_cvtepi32_ps(exponent));
}

// libjxl's Gamma, for x > 0.
VML_FORCE_INLINE __m128 gamma(__m128 x) {
    return multiply_add(set(kGammaScale), log2(_mm_add_ps(x, set(kGammaBias))), set(kGammaOffset));
}

// OpsinAbsorbance's output `c`.
VML_FORCE_INLINE __m128 absorbance(int c, __m128 r, __m128 g, __m128 b) {
    const __m128 with_blue = multiply_add(set(kAbsorbance[c][2]), b, set(kAbsorbanceBias[c]));
    const __m128 with_green = multiply_add(set(kAbsorbance[c][1]), g, with_blue);
    return multiply_add(set(kAbsorbance[c][0]), r, with_green);
}

void opsin(const float* const rgb[3], const float* const blurred[3], float intensity_target, std::size_t width,
           float* const xyb[3]) {
    const __m128 target = set(intensity_target);
    for (std::size_t x = 0; x < width; x += 4) {
        const auto nits = [&](const float* row) { return _mm_mul_ps(_mm_load_ps(row + x), target); };
        const __m128 r = nits(rgb[0]), g = nits(rgb[1]), b = nits(rgb[2]);
        const __m128 blurred_r = nits(blurred[0]), blurred_g = nits(blurred[1]), blurred_b = nits(blurred[2]);
        // The gamma function's slope at the blurred value, on the value itself.
        const auto adapted = [&](int c) {
            const __m128 least = set(kAbsorbanceBias[c]);
            const __m128 around = _mm_max_ps(absorbance(c, blurred_r, blurred_g, blurred_b), least);
            const __m128 sensitivity = _mm_max_ps(_mm_div_ps(gamma(around), around), set(kMinSensitivity));
            return _mm_max_ps(_mm_mul_ps(absorbance(c, r, g, b), sensitivity), least);
        };
        const __m128 mixed0 = adapted(0);
        const __m128 mixed1 = adapted(1);
        _mm_store_ps(xyb[0] + x, _mm_sub_ps(mixed0, mixed1));
        _mm_store_ps(xyb[1] + x, _mm_add_ps(mixed0, mixed1));
        _mm_store_ps(xyb[2] + x, adapted(2));
    }
}

// ---- The Gaussian blurs ----

// The pairs of taps kPair % 4, ..., kPair - 4, kPair, added in this order.
template <int kRadius, int kPair>
VML_FORCE_INLINE __m128 pairs_to(const float* first, std::ptrdiff_t step, const float* weights) {
    const __m128 taps =
        _mm_add_ps(_mm_loadu_ps(first + kPair * step), _mm_loadu_ps(first + (2 * kRadius - kPair) * step));
    const __m128 pair = _mm_mul_ps(taps, set(weights[kPair]));
    if constexpr (kPair < 4) {
        return pair;
    } else {
        return _mm_add_ps(pairs_to<kRadius, kPair - 4>(first, step, weights), pair);
    }
}

template <int kRadius>
VML_FORCE_INLINE __m128 blur_vector(const float* first, std::ptrdiff_t step, const float* weights) {
    const __m128 middle = _mm_loadu_ps(first + kRadius * step);
    __m128 sum = _mm_mul_ps(middle, set(weights[kRadius]));
    sum = _mm_add_ps(sum, pairs_to<kRadius, last_pair(kRadius, 0)>(first, step, weights));
    sum = _mm_add_ps(sum, pairs_to<kRadius, last_pair(kRadius, 1)>(first, step, weights));
    sum = _mm_add_ps(sum, pairs_to<kRadius, last_pair(kRadius, 2)>(first, step, weights));
    if constexpr (kRadius > 3) {
        sum = _mm_add_ps(sum, pairs_to<kRadius, last_pair(kRadius, 3)>(first, step, weights));
    }
    return sum;
}

template <int kRadius>
VML_FORCE_INLINE void blur_pixels(const float* first, std::ptrdiff_t step, const float* weights, std::size_t width,
                                  float* out) {
    if (width < 4) {
        for (std::size_t x = 0; x < width; ++x)
            out[x] = blur_pixel<kRadius>(first + x, step, weights);
        return;
    }
    std::size_t x = 0;
    for (; x + 4 <= width; x += 4)
        _mm_storeu_ps(out + x, blur_vector<kRadius>(first + x, step, weights));
    if (x == width)
        return;
    x = width - 4;  // the last pixels with some of those before them once more
    _mm_storeu_ps(out + x, blur_vector<kRadius>(first + x, step, weights));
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
    __m128 sum0, sum1, sum2, sum3;

    template <int kPair>
    VML_FORCE_INLINE void add(__m128 pair) {
        __m128& sum = kPair % 4 == 0 ? sum0 : kPair % 4 == 1 ? sum1 : kPair % 4 == 2 ? sum2 : sum3;
        sum = kPair < 4 ? pair : _mm_add_ps(sum, pair);
    }
    template <int kRadius>
    VML_FORCE_INLINE __m128 with_middle(__m128 middle) const {
        const __m128 sum = _mm_add_ps(_mm_add_ps(_mm_add_ps(middle, sum0), sum1), sum2);
        return kRadius > 3 ? _mm_add_ps(sum, sum3) : sum;
    }
};

// Pairs kPair and on of two rows. `before` is the first row's tap kPair and `after` the second row's on the other side;
// at the end they are the two rows' middle taps.
template <int kRadius, int kPair>
VML_FORCE_INLINE void add_pairs_from(const float* first, std::ptrdiff_t step, const float* weights, __m128& before,
                                     __m128& after, PairSums& row0, PairSums& row1) {
    if constexpr (kPair < kRadius) {
        const __m128 next_before = _mm_load_ps(first + (kPair + 1) * step);
        const __m128 next_after = _mm_load_ps(first + (2 * kRadius - kPair) * step);
        const __m128 weight = set(weights[kPair]);
        row0.add<kPair>(_mm_mul_ps(_mm_add_ps(before, next_after), weight));
        row1.add<kPair>(_mm_mul_ps(_mm_add_ps(next_before, after), weight));
        before = next_before;
        after = next_after;
        add_pairs_from<kRadius, kPair + 1>(first, step, weights, before, after, row0, row1);
    }
}

template <int kRadius>
void blur_two_rows(const float* first, std::ptrdiff_t step, const float* weights, std::size_t width, float* out0,
                   float* out1) {
    for (std::size_t x = 0; x < width; x += 4) {
        __m128 before = _mm_load_ps(first + x);
        __m128 after = _mm_load_ps(first + x + (2 * kRadius + 1) * step);
        PairSums row0, row1;
        row0.sum3 = row1.sum3 = _mm_setzero_ps();  // not used by a radius of 3
        add_pairs_from<kRadius, 0>(first + x, step, weights, before, after, row0, row1);
        const __m128 weight = set(weights[kRadius]);
        _mm_store_ps(out0 + x, row0.with_middle<kRadius>(_mm_mul_ps(before, weight)));
        _mm_store_ps(out1 + x, row1.with_middle<kRadius>(_mm_mul_ps(after, weight)));
    }
}

void weighted_rows(const float* const* rows, const float* weights, std::size_t count, float scale, std::size_t width,
                   float* out) {
    for (std::size_t x = 0; x < width; x += 4) {
        __m128 sum = _mm_setzero_ps();
        for (std::size_t i = 0; i < count; ++i) {
            sum = _mm_add_ps(sum, _mm_mul_ps(_mm_load_ps(rows[i] + x), set(weights[i])));
        }
        _mm_store_ps(out + x, _mm_mul_ps(sum, set(scale)));
    }
}

// ---- The split into frequency bands ----

// libjxl's RemoveRangeAroundZero: 0 within the range, and what lies beyond it.
VML_FORCE_INLINE __m128 remove_range(__m128 x, float range) { return _mm_sub_ps(x, clamp(x, range)); }

// libjxl's AmplifyRangeAroundZero: twice the value within the range, and `range` more beyond it.
VML_FORCE_INLINE __m128 amplify_range(__m128 x, float range) { return _mm_add_ps(x, clamp(x, range)); }

// libjxl's MaximumClamp: what lies beyond the limit counts less.
VML_FORCE_INLINE __m128 compress_above(__m128 x, float limit) {
    const __m128 within = clamp(x, limit);
    return multiply_add(_mm_sub_ps(x, within), set(kPastClamp), within);
}

void split_low(const float* const xyb[3], float* const lf[3], float* const mf[3], std::size_t width) {
    for (std::size_t x = 0; x < width; x += 4) {
        const __m128 lf_x = _mm_load_ps(lf[0] + x);
        const __m128 lf_y = _mm_load_ps(lf[1] + x);
        const __m128 lf_b = _mm_load_ps(lf[2] + x);
        _mm_store_ps(mf[0] + x, _mm_sub_ps(_mm_load_ps(xyb[0] + x), lf_x));
        _mm_store_ps(mf[1] + x, _mm_sub_ps(_mm_load_ps(xyb[1] + x), lf_y));
        _mm_store_ps(mf[2] + x, _mm_sub_ps(_mm_load_ps(xyb[2] + x), lf_b));
        // XybLowFreqToVals
        _mm_store_ps(lf[0] + x, _mm_mul_ps(lf_x, set(kLfXScale)));
        _mm_store_ps(lf[1] + x, _mm_mul_ps(lf_y, set(kLfYScale)));
        _mm_store_ps(lf[2] + x, _mm_mul_ps(multiply_add(set(kLfYToB), lf_y, lf_b), set(kLfBScale)));
    }
}

void split_medium(const float* const raw[2], const float* const blurred[2], float* const mf[2], float* const hf[2],
                  std::size_t width) {
    for (std::size_t x = 0; x < width; x += 4) {
        const __m128 blurred_x = _mm_load_ps(blurred[0] + x);
        const __m128 blurred_y = _mm_load_ps(blurred[1] + x);
        const __m128 hf_x = _mm_sub_ps(_mm_load_ps(raw[0] + x), blurred_x);
        const __m128 hf_y = _mm_sub_ps(_mm_load_ps(raw[1] + x), blurred_y);
        _mm_store_ps(mf[0] + x, remove_range(blurred_x, kRemoveMfRange));
        _mm_store_ps(mf[1] + x, amplify_range(blurred_y, kAddMfRange));
        // SuppressXByY
        const __m128 suppress = set(kSuppress);
        const __m128 ratio = _mm_div_ps(suppress, multiply_add(hf_y, hf_y, suppress));
        const __m128 scaler = multiply_add(ratio, set(kSuppressRest), set(kSuppressLeast));
        _mm_store_ps(hf[0] + x, _mm_mul_ps(scaler, hf_x));
        _mm_store_ps(hf[1] + x, hf_y);
    }
}

void split_high(const float* const raw[2], const float* const blurred[2], float* const hf[2], float* const uhf[2],
                float* masking, std::size_t width) {
    const __m128 bias = set(kMaskingBias);
    const __m128 sqrt_bias = _mm_sqrt_ps(bias);
    for (std::size_t x = 0; x < width; x += 4) {
        const __m128 blurred_x = _mm_load_ps(blurred[0] + x);
        const __m128 hf_x = remove_range(blurred_x, kRemoveHfRange);
        const __m128 uhf_x = remove_range(_mm_sub_ps(_mm_load_ps(raw[0] + x), blurred_x), kRemoveUhfRange);
        const __m128 clamped_y = compress_above(_mm_load_ps(blurred[1] + x), kMaxClampHf);
        const __m128 rest_y = _mm_sub_ps(_mm_load_ps(raw[1] + x), clamped_y);
        const __m128 uhf_y = _mm_mul_ps(compress_above(rest_y, kMaxClampUhf), set(kUhfYScale));
        const __m128 hf_y = amplify_range(_mm_mul_ps(clamped_y, set(kHfYScale)), kAddHfRange);
        _mm_store_ps(hf[0] + x, hf_x);
        _mm_store_ps(hf[1] + x, hf_y);
        _mm_store_ps(uhf[0] + x, uhf_x);
        _mm_store_ps(uhf[1] + x, uhf_y);

        const __m128 masking_x = _mm_mul_ps(_mm_add_ps(uhf_x, hf_x), set(kMaskingX));
        const __m128 masking_y = multiply_add(uhf_y, set(kMaskingY), _mm_mul_ps(hf_y, set(kMaskingY)));
        const __m128 squares = multiply_add(masking_x, masking_x, _mm_mul_ps(masking_y, masking_y));
        const __m128 biased = multiply_add(set(kMaskingScale), _mm_sqrt_ps(squares), bias);
        _mm_store_ps(masking + x, _mm_sub_ps(_mm_sqrt_ps(biased), sqrt_bias));
    }
}

// ---- The comparison ----

// Four doubles, in pixel order.
struct Doubles {
    __m128d low, high;
};
VML_FORCE_INLINE Doubles to_doubles(__m128 v) { return {_mm_cvtps_pd(v), _mm_cvtps_pd(_mm_movehl_ps(v, v))}; }
VML_FORCE_INLINE __m128 to_floats(__m128d low, __m128d high) {
    return _mm_movelh_ps(_mm_cvtpd_ps(low), _mm_cvtpd_ps(high));
}

// The second part of MaltaDiffMapT's difference, made in doubles: with r0's sign turned positive, what r1 lacks to
// kMaltaTooSmall * r0 or has above kMaltaTooBig * r0.
VML_FORCE_INLINE __m128d add_half_open(__m128d primary, __m128d scale, __m128d r0, __m128d r1) {
    const __m128d sign_bit = _mm_set1_pd(-0.0);
    const __m128d sign = _mm_and_pd(r0, sign_bit);
    const __m128d size0 = _mm_andnot_pd(sign_bit, r0);
    const __m128d turned1 = _mm_xor_pd(r1, sign);
    const __m128d nearest = _mm_min_pd(_mm_max_pd(turned1, _mm_mul_pd(_mm_set1_pd(kMaltaTooSmall), size0)),
                                       _mm_mul_pd(_mm_set1_pd(kMaltaTooBig), size0));
    return _mm_add_pd(primary, _mm_xor_pd(_mm_mul_pd(scale, _mm_sub_pd(nearest, turned1)), sign));
}

void malta_differences(const float* row0, const float* row1, float norm1, float weight_0gt1, float weight_0lt1,
                       std::size_t width, float* out) {
    const __m128 sign_bit = set(-0.0f);
    for (std::size_t x = 0; x < width; x += 4) {
        const __m128 r0 = _mm_load_ps(row0 + x);
        const __m128 r1 = _mm_load_ps(row1 + x);
        const __m128 sizes = _mm_add_ps(_mm_andnot_ps(sign_bit, r0), _mm_andnot_ps(sign_bit, r1));
        const __m128 denominator = _mm_add_ps(set(norm1), _mm_mul_ps(set(0.5f), sizes));
        const __m128 primary = _mm_mul_ps(_mm_div_ps(set(weight_0gt1), denominator), _mm_sub_ps(r0, r1));
        const __m128 scale = _mm_div_ps(set(weight_0lt1), denominator);
        const Doubles primaries = to_doubles(primary), scales = to_doubles(scale);
        const Doubles source = to_doubles(r0), test = to_doubles(r1);
        const __m128d low = add_half_open(primaries.low, scales.low, source.low, test.low);
        const __m128d high = add_half_open(primaries.high, scales.high, source.high, test.high);
        _mm_store_ps(out + x, to_floats(low, high));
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
    VML_FORCE_INLINE __m128 load() const {
        return _mm_loadu_ps(rows[kY + kMaltaReach] + x + kX);
    }
    // A pixel of a line, and the one across from it.
    template <Offset kOffset>
    VML_FORCE_INLINE __m128 at() const {
        return load<kOffset.y, kOffset.x>();
    }
    template <Offset kOffset>
    VML_FORCE_INLINE __m128 across() const {
        return load<-kOffset.y, -kOffset.x>();
    }
};

// The sums of lines of nine, seven and five pixels, grouped as libjxl's Sum.
template <int kLine>
VML_FORCE_INLINE __m128 long_line(const Around& around) {
    constexpr Offset a = kLongLines[kLine][0], b = kLongLines[kLine][1], c = kLongLines[kLine][2],
                     d = kLongLines[kLine][3];
    const __m128 before =
        _mm_add_ps(_mm_add_ps(around.at<a>(), around.at<b>()), _mm_add_ps(around.at<c>(), around.at<d>()));
    const __m128 after = _mm_add_ps(_mm_add_ps(around.load<0, 0>(), around.across<d>()),
                                    _mm_add_ps(around.across<c>(), around.across<b>()));
    return _mm_add_ps(_mm_add_ps(before, after), around.across<a>());
}
template <int kLine>
VML_FORCE_INLINE __m128 short_line(const Around& around) {
    constexpr Offset a = kShortLines[kLine][0], b = kShortLines[kLine][1], c = kShortLines[kLine][2];
    const __m128 after = _mm_add_ps(_mm_add_ps(around.load<0, 0>(), around.across<c>()),
                                    _mm_add_ps(around.across<b>(), around.across<a>()));
    return _mm_add_ps(_mm_add_ps(around.at<a>(), around.at<b>()), _mm_add_ps(around.at<c>(), after));
}
template <int kLine>
VML_FORCE_INLINE __m128 lf_line(const Around& around) {
    constexpr Offset a = kLfLines[kLine][0], b = kLfLines[kLine][1];
    const __m128 after = _mm_add_ps(around.across<b>(), around.across<a>());
    return _mm_add_ps(_mm_add_ps(around.at<a>(), around.at<b>()), _mm_add_ps(around.load<0, 0>(), after));
}

VML_FORCE_INLINE __m128 add_square(__m128 sum, __m128 v) { return multiply_add(v, v, sum); }

void add_malta(const float* differences, std::ptrdiff_t stride, std::size_t width, float* sums) {
    Around around(differences, stride);
    for (std::size_t x = 0; x < width; x += 4) {
        around.x = x;
        const __m128 long0 = long_line<0>(around);
        __m128 sum = _mm_mul_ps(long0, long0);
        sum = add_square(sum, long_line<1>(around));
        sum = add_square(sum, short_line<0>(around));
        sum = add_square(sum, short_line<1>(around));
        const __m128 long2 = long_line<2>(around);
        const __m128 long3 = long_line<3>(around);
        const __m128 long4 = long_line<4>(around);
        const __m128 long5 = long_line<5>(around);
        sum = add_square(add_square(add_square(add_square(sum, long2), long3), long4), long5);
        sum = add_square(sum, short_line<2>(around));
        sum = add_square(sum, short_line<3>(around));
        sum = add_square(sum, short_line<4>(around));
        sum = add_square(sum, short_line<5>(around));
        sum = add_square(add_square(add_square(add_square(sum, long5), long4), long3), long2);
        _mm_store_ps(sums + x, _mm_add_ps(_mm_load_ps(sums + x), sum));
    }
}

// The squares of LF lines 0 to kLine, added in this order.
template <int kLine>
VML_FORCE_INLINE __m128 lf_lines_to(const Around& around) {
    if constexpr (kLine == 0) {
        const __m128 line = lf_line<0>(around);
        return _mm_mul_ps(line, line);
    } else {
        // First: 16 lines at once would not fit the registers.
        const __m128 before = lf_lines_to<kLine - 1>(around);
        return add_square(before, lf_line<kLine>(around));
    }
}

void add_malta_lf(const float* differences, std::ptrdiff_t stride, std::size_t width, float* sums) {
    Around around(differences, stride);
    for (std::size_t x = 0; x < width; x += 4) {
        around.x = x;
        const __m128 sum = lf_lines_to<kLfLineCount - 1>(around);
        _mm_store_ps(sums + x, _mm_add_ps(_mm_load_ps(sums + x), sum));
    }
}

VML_FORCE_INLINE __m128 difference(const float* row0, const float* row1) {
    return _mm_sub_ps(_mm_load_ps(row0), _mm_load_ps(row1));
}

void add_squared_difference(const float* row0, const float* row1, float weight, std::size_t width, float* sums) {
    for (std::size_t x = 0; x < width; x += 4) {
        const __m128 diff = difference(row0 + x, row1 + x);
        _mm_store_ps(sums + x, multiply_add(_mm_mul_ps(diff, diff), set(weight), _mm_load_ps(sums + x)));
    }
}

void set_squared_difference(const float* row0, const float* row1, float weight, std::size_t width, float* sums) {
    for (std::size_t x = 0; x < width; x += 4) {
        const __m128 diff = difference(row0 + x, row1 + x);
        _mm_store_ps(sums + x, _mm_mul_ps(_mm_mul_ps(diff, diff), set(weight)));
    }
}

void add_asymmetric_difference(const float* row0, const float* row1, float weight_0gt1, float weight_0lt1,
                               std::size_t width, float* sums) {
    const __m128 sign_bit = set(-0.0f);
    for (std::size_t x = 0; x < width; x += 4) {
        const __m128 value0 = _mm_load_ps(row0 + x);
        const __m128 value1 = _mm_load_ps(row1 + x);
        const __m128 diff = _mm_sub_ps(value0, value1);
        const __m128 primary = multiply_add(_mm_mul_ps(diff, diff), set(weight_0gt1), _mm_load_ps(sums + x));
        // As in add_half_open: how far value1 lies outside [kAsymmetricTooSmall * value0, value0]. Only its square
        // counts, not its sign.
        const __m128 size0 = _mm_andnot_ps(sign_bit, value0);
        const __m128 turned1 = _mm_xor_ps(value1, _mm_and_ps(value0, sign_bit));
        const __m128 nearest = _mm_min_ps(_mm_max_ps(turned1, _mm_mul_ps(set(kAsymmetricTooSmall), size0)), size0);
        const __m128 outside = _mm_sub_ps(nearest, turned1);
        _mm_store_ps(sums + x, multiply_add(set(weight_0lt1), _mm_mul_ps(outside, outside), primary));
    }
}

void add_masking_difference(const float* blurred0, const float* blurred1, std::size_t width, float* sums) {
    for (std::size_t x = 0; x < width; x += 4) {
        const __m128 diff = difference(blurred0 + x, blurred1 + x);
        const __m128 scaled = _mm_mul_ps(set(kMaskingDifferenceScale), diff);
        _mm_store_ps(sums + x, multiply_add(scaled, diff, _mm_load_ps(sums + x)));
    }
}

void fuzzy_erosion(const float* above, const float* row, const float* below, std::size_t width, float* out) {
    for (std::size_t x = 0; x < width; x += 4) {
        // The three smallest values so far, in rising order (for values >= 0).
        __m128 least0 = _mm_loadu_ps(row + x);
        __m128 least1 = _mm_add_ps(least0, least0);
        __m128 least2 = least1;
        const auto keep_least = [&](const float* at) {
            const __m128 v = _mm_loadu_ps(at + x);
            const __m128 not0 = _mm_max_ps(least0, v);
            const __m128 not1 = _mm_max_ps(least1, not0);
            least0 = _mm_min_ps(least0, v);
            least1 = _mm_min_ps(least1, not0);
            least2 = _mm_min_ps(least2, not1);
        };
        keep_least(row - kErosionStep);
        keep_least(row + kErosionStep);
        keep_least(above - kErosionStep);
        keep_least(above);
        keep_least(above + kErosionStep);
        keep_least(below - kErosionStep);
        keep_least(below);
        keep_least(below + kErosionStep);
        const __m128 with1 = _mm_mul_ps(set(kErosionWeights[1]), least1);
        const __m128 with0 = multiply_add(set(kErosionWeights[0]), least0, with1);
        _mm_storeu_ps(out + x, multiply_add(set(kErosionWeights[2]), least2, with0));
    }
}

// libjxl's MaskY or MaskDcY for two pixels.
VML_FORCE_INLINE __m128d mask_of(const Mask& mask, __m128d delta) {
    const __m128d divisor = _mm_add_pd(_mm_mul_pd(_mm_set1_pd(mask.scaler), delta), _mm_set1_pd(mask.offset));
    const __m128d c = _mm_div_pd(_mm_set1_pd(mask.multiplier), divisor);
    const __m128d root = _mm_mul_pd(_mm_set1_pd(kGlobalScale), _mm_add_pd(_mm_set1_pd(1.0), c));
    return _mm_mul_pd(root, root);
}

// The 4 pixels at x.
VML_FORCE_INLINE void combine_at(std::size_t x, const float* mask, const float* const dc[3], const float* const ac[3],
                                 float x_multiplier, float* out) {
    const Doubles delta = to_doubles(_mm_loadu_ps(mask + x));
    // libjxl's MaskColor
    const auto masked = [&](const float* const rows[3], const Mask& kind) {
        const __m128 by = to_floats(mask_of(kind, delta.low), mask_of(kind, delta.high));
        const __m128 color0 = _mm_mul_ps(_mm_loadu_ps(rows[0] + x), set(x_multiplier));
        const __m128 with0 = multiply_add(color0, by, _mm_mul_ps(_mm_loadu_ps(rows[1] + x), by));
        return multiply_add(_mm_loadu_ps(rows[2] + x), by, with0);
    };
    _mm_storeu_ps(out + x, _mm_sqrt_ps(_mm_add_ps(masked(dc, kMaskDcY), masked(ac, kMaskY))));
}

void combine(const float* mask, const float* const dc[3], const float* const ac[3], float x_multiplier,
             std::size_t width, float* out) {
    std::size_t x = 0;
    for (; x + 4 <= width; x += 4)
        combine_at(x, mask, dc, ac, x_multiplier, out);
    if (x < width)
        combine_at(width - 4, mask, dc, ac, x_multiplier, out);  // some pixels are made twice
}

void blur_5x5(const float* const rows[5], const float weights[3], std::size_t width, float* out) {
    const __m128 weight0 = set(weights[0]), weight1 = set(weights[1]), weight2 = set(weights[2]);
    const auto blur_vector = [=](const float* const at[5], float* to) VML_FORCE_INLINE_LAMBDA {
        const auto across = [&](int y) { return blur_5(at[y], weight0, weight1, weight2); };
        const __m128 middle = _mm_mul_ps(across(2), weight0);
        const __m128 with1 = multiply_add(_mm_add_ps(across(1), across(3)), weight1, middle);
        _mm_storeu_ps(to, multiply_add(_mm_add_ps(across(0), across(4)), weight2, with1));
    };
    const auto scalar_multiply_add = [](float a, float b, float c) { return a * b + c; };
    blur_5x5_row<4>(rows, weights, width, out, blur_vector, scalar_multiply_add);
}

// Without a fused multiply-add the rounding error of a cube is not at hand: pow it is.
double sum_of_cubes(const float* values, std::size_t count) {
    double sums[8] = {};
    const std::size_t whole = count / 8 * 8;
    for (std::size_t i = 0; i < whole; ++i)
        sums[i % 8] += cube_by_pow(values[i]);
    return join_block(sums, values, whole, count);
}

}  // namespace

const Kernels sse2_kernels = {
    blur_5x5,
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
    sum_of_cubes,
};

}  // namespace vml::butteraugli
