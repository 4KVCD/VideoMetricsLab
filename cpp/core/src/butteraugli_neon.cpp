// Butteraugli's kernels for 64-bit Arm CPUs, Apple's among them (butteraugli_kernels.h).
#include <arm_neon.h>

#include "butteraugli_kernel_parts.h"
#include "butteraugli_kernels.h"

namespace vml::butteraugli {
namespace {

VML_FORCE_INLINE float32x4_t set(float value) { return vdupq_n_f32(value); }

// a * b + c, rounded once.
VML_FORCE_INLINE float32x4_t multiply_add(float32x4_t a, float32x4_t b, float32x4_t c) { return vfmaq_f32(c, a, b); }

// a * b + c, rounded twice: where libjxl leaves it to the compiler, whose builds for Arm do not fuse.
VML_FORCE_INLINE float32x4_t multiply_then_add(float32x4_t a, float32x4_t b, float32x4_t c) {
    return vaddq_f32(vmulq_f32(a, b), c);
}

// v, or -v where `by` is negative.
VML_FORCE_INLINE float32x4_t turned(float32x4_t v, float32x4_t by) {
    const uint32x4_t sign = vandq_u32(vreinterpretq_u32_f32(by), vdupq_n_u32(0x80000000));
    return vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(v), sign));
}

// x limited to [-limit, limit].
VML_FORCE_INLINE float32x4_t clamp(float32x4_t x, float limit) {
    return vminnmq_f32(vmaxnmq_f32(x, set(-limit)), set(limit));
}

// ---- The 5x5 blur and the conversion to XYB ----

// Five taps around each pixel of a row, as libjxl's HorzConvolve.
VML_FORCE_INLINE float32x4_t blur_5(const float* at, float32x4_t weight0, float32x4_t weight1, float32x4_t weight2) {
    const float32x4_t sides1 = vaddq_f32(vld1q_f32(at - 1), vld1q_f32(at + 1));
    const float32x4_t sides2 = vaddq_f32(vld1q_f32(at - 2), vld1q_f32(at + 2));
    const float32x4_t middle = vmulq_f32(vld1q_f32(at), weight0);
    return multiply_add(sides2, weight2, multiply_add(sides1, weight1, middle));
}

// libjxl's FastLog2f: the exponent plus a rational polynomial of the mantissa.
VML_FORCE_INLINE float32x4_t log2(float32x4_t x) {
    const int32x4_t bits = vreinterpretq_s32_f32(x);
    const int32x4_t exponent = vshrq_n_s32(vsubq_s32(bits, vdupq_n_s32(kTwoThirdsBits)), 23);
    const float32x4_t mantissa = vreinterpretq_f32_s32(vsubq_s32(bits, vshlq_n_s32(exponent, 23)));
    const float32x4_t m = vsubq_f32(mantissa, set(1.0f));
    const float32x4_t p = multiply_add(multiply_add(set(kLog2P[2]), m, set(kLog2P[1])), m, set(kLog2P[0]));
    const float32x4_t q = multiply_add(multiply_add(set(kLog2Q[2]), m, set(kLog2Q[1])), m, set(kLog2Q[0]));
    return vaddq_f32(vdivq_f32(p, q), vcvtq_f32_s32(exponent));
}

// libjxl's Gamma, for x > 0.
VML_FORCE_INLINE float32x4_t gamma(float32x4_t x) {
    return multiply_add(set(kGammaScale), log2(vaddq_f32(x, set(kGammaBias))), set(kGammaOffset));
}

// OpsinAbsorbance's output `c`.
VML_FORCE_INLINE float32x4_t absorbance(int c, float32x4_t r, float32x4_t g, float32x4_t b) {
    const float32x4_t with_blue = multiply_add(set(kAbsorbance[c][2]), b, set(kAbsorbanceBias[c]));
    const float32x4_t with_green = multiply_add(set(kAbsorbance[c][1]), g, with_blue);
    return multiply_add(set(kAbsorbance[c][0]), r, with_green);
}

void opsin(const float* const rgb[3], const float* const blurred[3], float intensity_target, std::size_t width,
           float* const xyb[3]) {
    const float32x4_t target = set(intensity_target);
    for (std::size_t x = 0; x < width; x += 4) {
        const auto nits = [&](const float* row) { return vmulq_f32(vld1q_f32(row + x), target); };
        const float32x4_t r = nits(rgb[0]), g = nits(rgb[1]), b = nits(rgb[2]);
        const float32x4_t blurred_r = nits(blurred[0]), blurred_g = nits(blurred[1]), blurred_b = nits(blurred[2]);
        // The gamma function's slope at the blurred value, on the value itself.
        const auto adapted = [&](int c) {
            const float32x4_t least = set(kAbsorbanceBias[c]);
            const float32x4_t around = vmaxnmq_f32(absorbance(c, blurred_r, blurred_g, blurred_b), least);
            const float32x4_t sensitivity = vmaxnmq_f32(vdivq_f32(gamma(around), around), set(kMinSensitivity));
            return vmaxnmq_f32(vmulq_f32(absorbance(c, r, g, b), sensitivity), least);
        };
        const float32x4_t mixed0 = adapted(0);
        const float32x4_t mixed1 = adapted(1);
        vst1q_f32(xyb[0] + x, vsubq_f32(mixed0, mixed1));
        vst1q_f32(xyb[1] + x, vaddq_f32(mixed0, mixed1));
        vst1q_f32(xyb[2] + x, adapted(2));
    }
}

// ---- The Gaussian blurs ----

// The pairs of taps kPair % 4, ..., kPair - 4, kPair, added in this order.
template <int kRadius, int kPair>
VML_FORCE_INLINE float32x4_t pairs_to(const float* first, std::ptrdiff_t step, const float* weights) {
    const float32x4_t taps =
        vaddq_f32(vld1q_f32(first + kPair * step), vld1q_f32(first + (2 * kRadius - kPair) * step));
    const float32x4_t pair = vmulq_f32(taps, set(weights[kPair]));
    if constexpr (kPair < 4) {
        return pair;
    } else {
        return vaddq_f32(pairs_to<kRadius, kPair - 4>(first, step, weights), pair);
    }
}

template <int kRadius>
VML_FORCE_INLINE float32x4_t blur_vector(const float* first, std::ptrdiff_t step, const float* weights) {
    const float32x4_t middle = vld1q_f32(first + kRadius * step);
    float32x4_t sum = vmulq_f32(middle, set(weights[kRadius]));
    sum = vaddq_f32(sum, pairs_to<kRadius, last_pair(kRadius, 0)>(first, step, weights));
    sum = vaddq_f32(sum, pairs_to<kRadius, last_pair(kRadius, 1)>(first, step, weights));
    sum = vaddq_f32(sum, pairs_to<kRadius, last_pair(kRadius, 2)>(first, step, weights));
    if constexpr (kRadius > 3) {
        sum = vaddq_f32(sum, pairs_to<kRadius, last_pair(kRadius, 3)>(first, step, weights));
    }
    return sum;
}

// A copy of a blur's weights, which no write to a row can change: the compiler then keeps them in registers.
template <int kRadius>
struct Weights {
    float at[kRadius + 1];

    explicit Weights(const float* weights) {
        for (int i = 0; i <= kRadius; ++i)
            at[i] = weights[i];
    }
};

template <int kRadius>
VML_FORCE_INLINE void blur_pixels(const float* first, std::ptrdiff_t step, const float* weights, std::size_t width,
                                  float* out) {
    if (width < 4) {
        for (std::size_t x = 0; x < width; ++x)
            out[x] = blur_pixel<kRadius>(first + x, step, weights);
        return;
    }
    const Weights<kRadius> own(weights);
    std::size_t x = 0;
    for (; x + 4 <= width; x += 4)
        vst1q_f32(out + x, blur_vector<kRadius>(first + x, step, own.at));
    if (x == width)
        return;
    x = width - 4;  // the last pixels with some of those before them once more
    vst1q_f32(out + x, blur_vector<kRadius>(first + x, step, own.at));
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
    float32x4_t sum0, sum1, sum2, sum3;

    template <int kPair>
    VML_FORCE_INLINE void add(float32x4_t pair) {
        float32x4_t& sum = kPair % 4 == 0 ? sum0 : kPair % 4 == 1 ? sum1 : kPair % 4 == 2 ? sum2 : sum3;
        sum = kPair < 4 ? pair : vaddq_f32(sum, pair);
    }
    template <int kRadius>
    VML_FORCE_INLINE float32x4_t with_middle(float32x4_t middle) const {
        const float32x4_t sum = vaddq_f32(vaddq_f32(vaddq_f32(middle, sum0), sum1), sum2);
        return kRadius > 3 ? vaddq_f32(sum, sum3) : sum;
    }
};

// Pairs kPair and on of two rows. `before` is the first row's tap kPair and `after` the second row's on the other side;
// at the end they are the two rows' middle taps.
template <int kRadius, int kPair>
VML_FORCE_INLINE void add_pairs_from(const float* first, std::ptrdiff_t step, const float* weights, float32x4_t& before,
                                     float32x4_t& after, PairSums& row0, PairSums& row1) {
    if constexpr (kPair < kRadius) {
        const float32x4_t next_before = vld1q_f32(first + (kPair + 1) * step);
        const float32x4_t next_after = vld1q_f32(first + (2 * kRadius - kPair) * step);
        const float32x4_t weight = set(weights[kPair]);
        row0.add<kPair>(vmulq_f32(vaddq_f32(before, next_after), weight));
        row1.add<kPair>(vmulq_f32(vaddq_f32(next_before, after), weight));
        before = next_before;
        after = next_after;
        add_pairs_from<kRadius, kPair + 1>(first, step, weights, before, after, row0, row1);
    }
}

template <int kRadius>
void blur_two_rows(const float* first, std::ptrdiff_t step, const float* weights, std::size_t width, float* out0,
                   float* out1) {
    const Weights<kRadius> own(weights);
    for (std::size_t x = 0; x < width; x += 4) {
        float32x4_t before = vld1q_f32(first + x);
        float32x4_t after = vld1q_f32(first + x + (2 * kRadius + 1) * step);
        PairSums row0, row1;
        row0.sum3 = row1.sum3 = vdupq_n_f32(0.0f);  // not used by a radius of 3
        add_pairs_from<kRadius, 0>(first + x, step, own.at, before, after, row0, row1);
        const float32x4_t weight = set(own.at[kRadius]);
        vst1q_f32(out0 + x, row0.with_middle<kRadius>(vmulq_f32(before, weight)));
        vst1q_f32(out1 + x, row1.with_middle<kRadius>(vmulq_f32(after, weight)));
    }
}

void weighted_rows(const float* const* rows, const float* weights, std::size_t count, float scale, std::size_t width,
                   float* out) {
    for (std::size_t x = 0; x < width; x += 4) {
        float32x4_t sum = vdupq_n_f32(0.0f);
        for (std::size_t i = 0; i < count; ++i) {
            sum = vaddq_f32(sum, vmulq_f32(vld1q_f32(rows[i] + x), set(weights[i])));
        }
        vst1q_f32(out + x, vmulq_f32(sum, set(scale)));
    }
}

// ---- The split into frequency bands ----

// libjxl's RemoveRangeAroundZero: 0 within the range, and what lies beyond it.
VML_FORCE_INLINE float32x4_t remove_range(float32x4_t x, float range) { return vsubq_f32(x, clamp(x, range)); }

// libjxl's AmplifyRangeAroundZero: twice the value within the range, and `range` more beyond it.
VML_FORCE_INLINE float32x4_t amplify_range(float32x4_t x, float range) { return vaddq_f32(x, clamp(x, range)); }

// libjxl's MaximumClamp: what lies beyond the limit counts less.
VML_FORCE_INLINE float32x4_t compress_above(float32x4_t x, float limit) {
    const float32x4_t within = clamp(x, limit);
    return multiply_add(vsubq_f32(x, within), set(kPastClamp), within);
}

void split_low(const float* const xyb[3], float* const lf[3], float* const mf[3], std::size_t width) {
    for (std::size_t x = 0; x < width; x += 4) {
        const float32x4_t lf_x = vld1q_f32(lf[0] + x);
        const float32x4_t lf_y = vld1q_f32(lf[1] + x);
        const float32x4_t lf_b = vld1q_f32(lf[2] + x);
        vst1q_f32(mf[0] + x, vsubq_f32(vld1q_f32(xyb[0] + x), lf_x));
        vst1q_f32(mf[1] + x, vsubq_f32(vld1q_f32(xyb[1] + x), lf_y));
        vst1q_f32(mf[2] + x, vsubq_f32(vld1q_f32(xyb[2] + x), lf_b));
        // XybLowFreqToVals
        vst1q_f32(lf[0] + x, vmulq_f32(lf_x, set(kLfXScale)));
        vst1q_f32(lf[1] + x, vmulq_f32(lf_y, set(kLfYScale)));
        vst1q_f32(lf[2] + x, vmulq_f32(multiply_add(set(kLfYToB), lf_y, lf_b), set(kLfBScale)));
    }
}

void split_medium(const float* const raw[2], const float* const blurred[2], float* const mf[2], float* const hf[2],
                  std::size_t width) {
    for (std::size_t x = 0; x < width; x += 4) {
        const float32x4_t blurred_x = vld1q_f32(blurred[0] + x);
        const float32x4_t blurred_y = vld1q_f32(blurred[1] + x);
        const float32x4_t hf_x = vsubq_f32(vld1q_f32(raw[0] + x), blurred_x);
        const float32x4_t hf_y = vsubq_f32(vld1q_f32(raw[1] + x), blurred_y);
        vst1q_f32(mf[0] + x, remove_range(blurred_x, kRemoveMfRange));
        vst1q_f32(mf[1] + x, amplify_range(blurred_y, kAddMfRange));
        // SuppressXByY
        const float32x4_t suppress = set(kSuppress);
        const float32x4_t ratio = vdivq_f32(suppress, multiply_add(hf_y, hf_y, suppress));
        const float32x4_t scaler = multiply_add(ratio, set(kSuppressRest), set(kSuppressLeast));
        vst1q_f32(hf[0] + x, vmulq_f32(scaler, hf_x));
        vst1q_f32(hf[1] + x, hf_y);
    }
}

void split_high(const float* const raw[2], const float* const blurred[2], float* const hf[2], float* const uhf[2],
                float* masking, std::size_t width) {
    const float32x4_t bias = set(kMaskingBias);
    const float32x4_t sqrt_bias = vsqrtq_f32(bias);
    for (std::size_t x = 0; x < width; x += 4) {
        const float32x4_t blurred_x = vld1q_f32(blurred[0] + x);
        const float32x4_t hf_x = remove_range(blurred_x, kRemoveHfRange);
        const float32x4_t uhf_x = remove_range(vsubq_f32(vld1q_f32(raw[0] + x), blurred_x), kRemoveUhfRange);
        const float32x4_t clamped_y = compress_above(vld1q_f32(blurred[1] + x), kMaxClampHf);
        const float32x4_t rest_y = vsubq_f32(vld1q_f32(raw[1] + x), clamped_y);
        const float32x4_t uhf_y = vmulq_f32(compress_above(rest_y, kMaxClampUhf), set(kUhfYScale));
        const float32x4_t hf_y = amplify_range(vmulq_f32(clamped_y, set(kHfYScale)), kAddHfRange);
        vst1q_f32(hf[0] + x, hf_x);
        vst1q_f32(hf[1] + x, hf_y);
        vst1q_f32(uhf[0] + x, uhf_x);
        vst1q_f32(uhf[1] + x, uhf_y);

        const float32x4_t masking_x = vmulq_f32(vaddq_f32(uhf_x, hf_x), set(kMaskingX));
        const float32x4_t masking_y = multiply_then_add(uhf_y, set(kMaskingY), vmulq_f32(hf_y, set(kMaskingY)));
        const float32x4_t squares = multiply_then_add(masking_x, masking_x, vmulq_f32(masking_y, masking_y));
        const float32x4_t biased = multiply_then_add(set(kMaskingScale), vsqrtq_f32(squares), bias);
        vst1q_f32(masking + x, vsubq_f32(vsqrtq_f32(biased), sqrt_bias));
    }
}

// ---- The comparison ----

// Four doubles, in pixel order.
struct Doubles {
    float64x2_t low, high;
};
VML_FORCE_INLINE Doubles to_doubles(float32x4_t v) { return {vcvt_f64_f32(vget_low_f32(v)), vcvt_high_f64_f32(v)}; }
VML_FORCE_INLINE float32x4_t to_floats(float64x2_t low, float64x2_t high) {
    return vcvt_high_f32_f64(vcvt_f32_f64(low), high);
}

// The second part of MaltaDiffMapT's difference, made in doubles: with r0's sign turned positive, what r1 lacks to
// kMaltaTooSmall * r0 or has above kMaltaTooBig * r0.
VML_FORCE_INLINE float64x2_t add_half_open(float64x2_t primary, float64x2_t scale, float64x2_t r0, float64x2_t r1) {
    const uint64x2_t sign = vandq_u64(vreinterpretq_u64_f64(r0), vdupq_n_u64(0x8000000000000000));
    const auto turned_by_r0 = [&](float64x2_t v) {
        return vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(v), sign));
    };
    const float64x2_t size0 = vabsq_f64(r0);
    const float64x2_t turned1 = turned_by_r0(r1);
    const float64x2_t nearest =
        vminnmq_f64(vmaxnmq_f64(turned1, vmulq_n_f64(size0, kMaltaTooSmall)), vmulq_n_f64(size0, kMaltaTooBig));
    return vaddq_f64(primary, turned_by_r0(vmulq_f64(scale, vsubq_f64(nearest, turned1))));
}

void malta_differences(const float* row0, const float* row1, float norm1, float weight_0gt1, float weight_0lt1,
                       std::size_t width, float* out) {
    for (std::size_t x = 0; x < width; x += 4) {
        const float32x4_t r0 = vld1q_f32(row0 + x);
        const float32x4_t r1 = vld1q_f32(row1 + x);
        const float32x4_t sizes = vaddq_f32(vabsq_f32(r0), vabsq_f32(r1));
        const float32x4_t denominator = vaddq_f32(set(norm1), vmulq_f32(set(0.5f), sizes));
        const float32x4_t primary = vmulq_f32(vdivq_f32(set(weight_0gt1), denominator), vsubq_f32(r0, r1));
        const float32x4_t scale = vdivq_f32(set(weight_0lt1), denominator);
        const Doubles primaries = to_doubles(primary), scales = to_doubles(scale);
        const Doubles source = to_doubles(r0), test = to_doubles(r1);
        const float64x2_t low = add_half_open(primaries.low, scales.low, source.low, test.low);
        const float64x2_t high = add_half_open(primaries.high, scales.high, source.high, test.high);
        vst1q_f32(out + x, to_floats(low, high));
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
    VML_FORCE_INLINE float32x4_t load() const {
        return vld1q_f32(rows[kY + kMaltaReach] + x + kX);
    }
    // A pixel of a line, and the one across from it.
    template <Offset kOffset>
    VML_FORCE_INLINE float32x4_t at() const {
        return load<kOffset.y, kOffset.x>();
    }
    template <Offset kOffset>
    VML_FORCE_INLINE float32x4_t across() const {
        return load<-kOffset.y, -kOffset.x>();
    }
};

// The sums of lines of nine, seven and five pixels, grouped as libjxl's Sum.
template <int kLine>
VML_FORCE_INLINE float32x4_t long_line(const Around& around) {
    constexpr Offset a = kLongLines[kLine][0], b = kLongLines[kLine][1], c = kLongLines[kLine][2],
                     d = kLongLines[kLine][3];
    const float32x4_t before =
        vaddq_f32(vaddq_f32(around.at<a>(), around.at<b>()), vaddq_f32(around.at<c>(), around.at<d>()));
    const float32x4_t after = vaddq_f32(vaddq_f32(around.load<0, 0>(), around.across<d>()),
                                        vaddq_f32(around.across<c>(), around.across<b>()));
    return vaddq_f32(vaddq_f32(before, after), around.across<a>());
}
template <int kLine>
VML_FORCE_INLINE float32x4_t short_line(const Around& around) {
    constexpr Offset a = kShortLines[kLine][0], b = kShortLines[kLine][1], c = kShortLines[kLine][2];
    const float32x4_t after = vaddq_f32(vaddq_f32(around.load<0, 0>(), around.across<c>()),
                                        vaddq_f32(around.across<b>(), around.across<a>()));
    return vaddq_f32(vaddq_f32(around.at<a>(), around.at<b>()), vaddq_f32(around.at<c>(), after));
}
template <int kLine>
VML_FORCE_INLINE float32x4_t lf_line(const Around& around) {
    constexpr Offset a = kLfLines[kLine][0], b = kLfLines[kLine][1];
    const float32x4_t after = vaddq_f32(around.across<b>(), around.across<a>());
    return vaddq_f32(vaddq_f32(around.at<a>(), around.at<b>()), vaddq_f32(around.load<0, 0>(), after));
}

VML_FORCE_INLINE float32x4_t add_square(float32x4_t sum, float32x4_t v) { return multiply_add(v, v, sum); }

void add_malta(const float* differences, std::ptrdiff_t stride, std::size_t width, float* sums) {
    Around around(differences, stride);
    for (std::size_t x = 0; x < width; x += 4) {
        around.x = x;
        const float32x4_t long0 = long_line<0>(around);
        float32x4_t sum = vmulq_f32(long0, long0);
        sum = add_square(sum, long_line<1>(around));
        sum = add_square(sum, short_line<0>(around));
        sum = add_square(sum, short_line<1>(around));
        const float32x4_t long2 = long_line<2>(around);
        const float32x4_t long3 = long_line<3>(around);
        const float32x4_t long4 = long_line<4>(around);
        const float32x4_t long5 = long_line<5>(around);
        sum = add_square(add_square(add_square(add_square(sum, long2), long3), long4), long5);
        sum = add_square(sum, short_line<2>(around));
        sum = add_square(sum, short_line<3>(around));
        sum = add_square(sum, short_line<4>(around));
        sum = add_square(sum, short_line<5>(around));
        sum = add_square(add_square(add_square(add_square(sum, long5), long4), long3), long2);
        vst1q_f32(sums + x, vaddq_f32(vld1q_f32(sums + x), sum));
    }
}

// The squares of LF lines 0 to kLine, added in this order.
template <int kLine>
VML_FORCE_INLINE float32x4_t lf_lines_to(const Around& around) {
    if constexpr (kLine == 0) {
        const float32x4_t line = lf_line<0>(around);
        return vmulq_f32(line, line);
    } else {
        // First: 16 lines at once would not fit the registers.
        const float32x4_t before = lf_lines_to<kLine - 1>(around);
        return add_square(before, lf_line<kLine>(around));
    }
}

void add_malta_lf(const float* differences, std::ptrdiff_t stride, std::size_t width, float* sums) {
    Around around(differences, stride);
    for (std::size_t x = 0; x < width; x += 4) {
        around.x = x;
        const float32x4_t sum = lf_lines_to<kLfLineCount - 1>(around);
        vst1q_f32(sums + x, vaddq_f32(vld1q_f32(sums + x), sum));
    }
}

VML_FORCE_INLINE float32x4_t difference(const float* row0, const float* row1) {
    return vsubq_f32(vld1q_f32(row0), vld1q_f32(row1));
}

void add_squared_difference(const float* row0, const float* row1, float weight, std::size_t width, float* sums) {
    for (std::size_t x = 0; x < width; x += 4) {
        const float32x4_t diff = difference(row0 + x, row1 + x);
        vst1q_f32(sums + x, multiply_add(vmulq_f32(diff, diff), set(weight), vld1q_f32(sums + x)));
    }
}

void set_squared_difference(const float* row0, const float* row1, float weight, std::size_t width, float* sums) {
    for (std::size_t x = 0; x < width; x += 4) {
        const float32x4_t diff = difference(row0 + x, row1 + x);
        vst1q_f32(sums + x, vmulq_f32(vmulq_f32(diff, diff), set(weight)));
    }
}

void add_asymmetric_difference(const float* row0, const float* row1, float weight_0gt1, float weight_0lt1,
                               std::size_t width, float* sums) {
    for (std::size_t x = 0; x < width; x += 4) {
        const float32x4_t value0 = vld1q_f32(row0 + x);
        const float32x4_t value1 = vld1q_f32(row1 + x);
        const float32x4_t diff = vsubq_f32(value0, value1);
        const float32x4_t primary = multiply_add(vmulq_f32(diff, diff), set(weight_0gt1), vld1q_f32(sums + x));
        // As in add_half_open: how far value1 lies outside [kAsymmetricTooSmall * value0, value0]. Only its square
        // counts, not its sign.
        const float32x4_t size0 = vabsq_f32(value0);
        const float32x4_t turned1 = turned(value1, value0);
        const float32x4_t nearest =
            vminnmq_f32(vmaxnmq_f32(turned1, vmulq_f32(set(kAsymmetricTooSmall), size0)), size0);
        const float32x4_t outside = vsubq_f32(nearest, turned1);
        vst1q_f32(sums + x, multiply_add(set(weight_0lt1), vmulq_f32(outside, outside), primary));
    }
}

void add_masking_difference(const float* blurred0, const float* blurred1, std::size_t width, float* sums) {
    for (std::size_t x = 0; x < width; x += 4) {
        const float32x4_t diff = difference(blurred0 + x, blurred1 + x);
        const float32x4_t scaled = vmulq_f32(set(kMaskingDifferenceScale), diff);
        vst1q_f32(sums + x, multiply_then_add(scaled, diff, vld1q_f32(sums + x)));
    }
}

void fuzzy_erosion(const float* above, const float* row, const float* below, std::size_t width, float* out) {
    for (std::size_t x = 0; x < width; x += 4) {
        // The three smallest values so far, in rising order (for values >= 0).
        float32x4_t least0 = vld1q_f32(row + x);
        float32x4_t least1 = vaddq_f32(least0, least0);
        float32x4_t least2 = least1;
        const auto keep_least = [&](const float* at) {
            const float32x4_t v = vld1q_f32(at + x);
            const float32x4_t not0 = vmaxnmq_f32(least0, v);
            const float32x4_t not1 = vmaxnmq_f32(least1, not0);
            least0 = vminnmq_f32(least0, v);
            least1 = vminnmq_f32(least1, not0);
            least2 = vminnmq_f32(least2, not1);
        };
        keep_least(row - kErosionStep);
        keep_least(row + kErosionStep);
        keep_least(above - kErosionStep);
        keep_least(above);
        keep_least(above + kErosionStep);
        keep_least(below - kErosionStep);
        keep_least(below);
        keep_least(below + kErosionStep);
        const float32x4_t with1 = vmulq_f32(set(kErosionWeights[1]), least1);
        const float32x4_t with0 = multiply_then_add(set(kErosionWeights[0]), least0, with1);
        vst1q_f32(out + x, multiply_then_add(set(kErosionWeights[2]), least2, with0));
    }
}

// libjxl's MaskY or MaskDcY for two pixels.
VML_FORCE_INLINE float64x2_t mask_of(const Mask& mask, float64x2_t delta) {
    const float64x2_t divisor = vaddq_f64(vmulq_n_f64(delta, mask.scaler), vdupq_n_f64(mask.offset));
    const float64x2_t c = vdivq_f64(vdupq_n_f64(mask.multiplier), divisor);
    const float64x2_t root = vmulq_n_f64(vaddq_f64(vdupq_n_f64(1.0), c), kGlobalScale);
    return vmulq_f64(root, root);
}

// The 4 pixels at x.
VML_FORCE_INLINE void combine_at(std::size_t x, const float* mask, const float* const dc[3], const float* const ac[3],
                                 float x_multiplier, float* out) {
    const Doubles delta = to_doubles(vld1q_f32(mask + x));
    // libjxl's MaskColor
    const auto masked = [&](const float* const rows[3], const Mask& kind) {
        const float32x4_t by = to_floats(mask_of(kind, delta.low), mask_of(kind, delta.high));
        const float32x4_t color0 = vmulq_f32(vld1q_f32(rows[0] + x), set(x_multiplier));
        const float32x4_t with0 = multiply_then_add(color0, by, vmulq_f32(vld1q_f32(rows[1] + x), by));
        return multiply_then_add(vld1q_f32(rows[2] + x), by, with0);
    };
    vst1q_f32(out + x, vsqrtq_f32(vaddq_f32(masked(dc, kMaskDcY), masked(ac, kMaskY))));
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
    const float32x4_t weight0 = set(weights[0]), weight1 = set(weights[1]), weight2 = set(weights[2]);
    const auto blur_vector = [=](const float* const at[5], float* to) VML_FORCE_INLINE_LAMBDA {
        const auto across = [&](int y) { return blur_5(at[y], weight0, weight1, weight2); };
        const float32x4_t middle = vmulq_f32(across(2), weight0);
        const float32x4_t with1 = multiply_add(vaddq_f32(across(1), across(3)), weight1, middle);
        vst1q_f32(to, multiply_add(vaddq_f32(across(0), across(4)), weight2, with1));
    };
    const auto scalar_multiply_add = [](float a, float b, float c) { return a * b + c; };
    blur_5x5_row<4>(rows, weights, width, out, blur_vector, scalar_multiply_add);
}

// The cubes of 2 values (cube_by_pow). The square of a float is exact in a double, so its product with the value is
// rounded once, and the fused multiply-add gives what the rounding cut off.
VML_FORCE_INLINE float64x2_t cubes(const float* values) {
    const float64x2_t x = vabsq_f64(vcvt_f64_f32(vld1_f32(values)));
    const float64x2_t square = vmulq_f64(x, x);
    const float64x2_t cube = vmulq_f64(square, x);
    const float64x2_t cut_off = vabsq_f64(vfmaq_f64(vnegq_f64(cube), square, x));
    const float64x2_t exponent =
        vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(cube), vdupq_n_u64(0x7ff0000000000000)));
    // NaN and infinity compare false: unsure.
    const uint64x2_t sure = vcleq_f64(cut_off, vmulq_f64(exponent, vdupq_n_f64(kCubeUnsure)));
    if (vminvq_u32(vreinterpretq_u32_u64(sure)) != 0)
        return cube;
    const double made[2] = {vgetq_lane_u64(sure, 0) != 0 ? vgetq_lane_f64(cube, 0) : cube_by_pow(values[0]),
                            vgetq_lane_u64(sure, 1) != 0 ? vgetq_lane_f64(cube, 1) : cube_by_pow(values[1])};
    return vld1q_f64(made);
}

double sum_of_cubes(const float* values, std::size_t count) {
    const std::size_t whole = count / 8 * 8;
    float64x2_t lanes[4] = {vdupq_n_f64(0.0), vdupq_n_f64(0.0), vdupq_n_f64(0.0), vdupq_n_f64(0.0)};
    for (std::size_t i = 0; i < whole; i += 8) {
        for (int k = 0; k < 4; ++k)
            lanes[k] = vaddq_f64(lanes[k], cubes(values + i + 2 * k));
    }
    double sums[8];
    for (int k = 0; k < 4; ++k)
        vst1q_f64(sums + 2 * k, lanes[k]);
    return join_block(sums, values, whole, count);
}

}  // namespace

const Kernels neon_kernels = {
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
