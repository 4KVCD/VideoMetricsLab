// Butteraugli's kernels (butteraugli_kernels.h), written once for all instruction sets, in the operations of the header
// that each one's file includes first: simd_sse2.h, simd_avx2.h, simd_avx512.h or simd_neon.h.
#pragma once

#include <cstddef>
#include <type_traits>

#include "butteraugli_kernel_parts.h"
#include "butteraugli_kernels.h"

namespace vml::butteraugli {
namespace {

using namespace simd;

// x limited to [-limit, limit].
VML_FORCE_INLINE Floats clamp(Floats x, float limit) {
    return smaller(larger(x, set(-limit)), set(limit));
}

// ---- The conversion to XYB ----

// libjxl's FastLog2f: the exponent plus a rational polynomial of the mantissa.
VML_FORCE_INLINE Floats log2(Floats x) {
    const Parts parts = parts_of(x, kTwoThirdsBits);
    const Floats m = subtract(parts.mantissa, set(1.0f));
    const Floats p = multiply_add(multiply_add(set(kLog2P[2]), m, set(kLog2P[1])), m, set(kLog2P[0]));
    const Floats q = multiply_add(multiply_add(set(kLog2Q[2]), m, set(kLog2Q[1])), m, set(kLog2Q[0]));
    return add(divide(p, q), parts.exponent);
}

// libjxl's Gamma, for x > 0.
VML_FORCE_INLINE Floats gamma(Floats x) {
    return multiply_add(set(kGammaScale), log2(add(x, set(kGammaBias))), set(kGammaOffset));
}

// OpsinAbsorbance's output `c`.
VML_FORCE_INLINE Floats absorbance(int c, Floats r, Floats g, Floats b) {
    const Floats with_blue = multiply_add(set(kAbsorbance[c][2]), b, set(kAbsorbanceBias[c]));
    const Floats with_green = multiply_add(set(kAbsorbance[c][1]), g, with_blue);
    return multiply_add(set(kAbsorbance[c][0]), r, with_green);
}

void opsin(const float* const rgb[3], const float* const blurred[3], float intensity_target, std::size_t width,
           float* const xyb[3]) {
    const Floats target = set(intensity_target);
    for (std::size_t x = 0; x < width; x += kLanes) {
        const auto nits = [&](const float* row) { return multiply(load(row + x), target); };
        const Floats r = nits(rgb[0]), g = nits(rgb[1]), b = nits(rgb[2]);
        const Floats blurred_r = nits(blurred[0]), blurred_g = nits(blurred[1]), blurred_b = nits(blurred[2]);
        // Apply local adaptation gain gamma(around) / around (clamped to kMinSensitivity) to the unblurred absorbance.
        const auto adapted = [&](int c) {
            const Floats least = set(kAbsorbanceBias[c]);
            const Floats around = larger(absorbance(c, blurred_r, blurred_g, blurred_b), least);
            const Floats sensitivity = larger(divide(gamma(around), around), set(kMinSensitivity));
            return larger(multiply(absorbance(c, r, g, b), sensitivity), least);
        };
        const Floats mixed0 = adapted(0);
        const Floats mixed1 = adapted(1);
        store(xyb[0] + x, subtract(mixed0, mixed1));
        store(xyb[1] + x, add(mixed0, mixed1));
        store(xyb[2] + x, adapted(2));
    }
}

// ---- The Gaussian blurs ----

// The pairs of taps kPair % 4, ..., kPair - 4, kPair, added in this order.
template <int kRadius, int kPair>
VML_FORCE_INLINE Floats pairs_to(const float* first, std::ptrdiff_t step, const float* weights) {
    const Floats taps = add(load_anywhere(first + kPair * step), load_anywhere(first + (2 * kRadius - kPair) * step));
    const Floats pair = multiply(taps, set(weights[kPair]));
    if constexpr (kPair < 4) {
        return pair;
    } else {
        return add(pairs_to<kRadius, kPair - 4>(first, step, weights), pair);
    }
}

template <int kRadius>
VML_FORCE_INLINE Floats blur_vector(const float* first, std::ptrdiff_t step, const float* weights) {
    const Floats middle = load_anywhere(first + kRadius * step);
    Floats sum = multiply(middle, set(weights[kRadius]));
    sum = add(sum, pairs_to<kRadius, last_pair(kRadius, 0)>(first, step, weights));
    sum = add(sum, pairs_to<kRadius, last_pair(kRadius, 1)>(first, step, weights));
    sum = add(sum, pairs_to<kRadius, last_pair(kRadius, 2)>(first, step, weights));
    if constexpr (kRadius > 3) {
        sum = add(sum, pairs_to<kRadius, last_pair(kRadius, 3)>(first, step, weights));
    }
    return sum;
}

// A copy of a blur's weights, which no write to a row can change: the compiler then keeps them in registers.
template <int kRadius>
struct CopiedWeights {
    float at[kRadius + 1];

    explicit CopiedWeights(const float* weights) {
        for (int i = 0; i <= kRadius; ++i)
            at[i] = weights[i];
    }
};
struct SameWeights {
    const float* at;

    explicit SameWeights(const float* weights) : at(weights) {}
};
template <int kRadius>
using Weights = std::conditional_t<kWeightsInRegisters, CopiedWeights<kRadius>, SameWeights>;

template <int kRadius>
VML_FORCE_INLINE void blur_pixels(const float* first, std::ptrdiff_t step, const float* weights, std::size_t width,
                                  float* out) {
    if (width < kLanes) {
        for (std::size_t x = 0; x < width; ++x)
            out[x] = blur_pixel<kRadius>(first + x, step, weights);
        return;
    }
    const Weights<kRadius> own(weights);
    std::size_t x = 0;
    for (; x + kLanes <= width; x += kLanes)
        store_anywhere(out + x, blur_vector<kRadius>(first + x, step, own.at));
    if (x == width)
        return;
    x = width - kLanes;  // Handle trailing < kLanes pixels with an overlapping unaligned vector ending at width.
    store_anywhere(out + x, blur_vector<kRadius>(first + x, step, own.at));
}

template <int kRadius>
void blur(const float* first, std::ptrdiff_t step, const float* weights, std::size_t width, float* out) {
    if (step == 1) {  // Specialize horizontal pass (step == 1) so the compiler emits unit-stride addressing.
        blur_pixels<kRadius>(first, 1, weights, width, out);
    } else {
        blur_pixels<kRadius>(first, step, weights, width, out);
    }
}

// The four sums of pairs of one row (butteraugli_kernel_parts.h's last_pair).
struct PairSums {
    Floats sum0, sum1, sum2, sum3;

    template <int kPair>
    VML_FORCE_INLINE void add_pair(Floats pair) {
        Floats& sum = kPair % 4 == 0 ? sum0 : kPair % 4 == 1 ? sum1 : kPair % 4 == 2 ? sum2 : sum3;
        sum = kPair < 4 ? pair : add(sum, pair);
    }
    template <int kRadius>
    VML_FORCE_INLINE Floats with_middle(Floats middle) const {
        const Floats sum = add(add(add(middle, sum0), sum1), sum2);
        return kRadius > 3 ? add(sum, sum3) : sum;
    }
};

// Pairs kPair and on of two rows. `before` is the first row's tap kPair and `after` the second row's on the other side;
// at the end they are the two rows' middle taps.
template <int kRadius, int kPair>
VML_FORCE_INLINE void add_pairs_from(const float* first, std::ptrdiff_t step, const float* weights, Floats& before,
                                     Floats& after, PairSums& row0, PairSums& row1) {
    if constexpr (kPair < kRadius) {
        const Floats next_before = load(first + (kPair + 1) * step);
        const Floats next_after = load(first + (2 * kRadius - kPair) * step);
        const Floats weight = set(weights[kPair]);
        row0.add_pair<kPair>(multiply(add(before, next_after), weight));
        row1.add_pair<kPair>(multiply(add(next_before, after), weight));
        before = next_before;
        after = next_after;
        add_pairs_from<kRadius, kPair + 1>(first, step, weights, before, after, row0, row1);
    }
}

template <int kRadius>
void blur_two_rows(const float* first, std::ptrdiff_t step, const float* weights, std::size_t width, float* out0,
                   float* out1) {
    const Weights<kRadius> own(weights);
    for (std::size_t x = 0; x < width; x += kLanes) {
        Floats before = load(first + x);
        Floats after = load(first + x + (2 * kRadius + 1) * step);
        PairSums row0, row1;
        row0.sum3 = row1.sum3 = set(0.0f);  // not used by a radius of 3
        add_pairs_from<kRadius, 0>(first + x, step, own.at, before, after, row0, row1);
        const Floats weight = set(own.at[kRadius]);
        store(out0 + x, row0.with_middle<kRadius>(multiply(before, weight)));
        store(out1 + x, row1.with_middle<kRadius>(multiply(after, weight)));
    }
}

void weighted_rows(const float* const* rows, const float* weights, std::size_t count, float scale, std::size_t width,
                   float* out) {
    for (std::size_t x = 0; x < width; x += kLanes) {
        Floats sum = set(0.0f);
        for (std::size_t i = 0; i < count; ++i) {
            sum = add(sum, multiply(load(rows[i] + x), set(weights[i])));
        }
        store(out + x, multiply(sum, set(scale)));
    }
}

// ---- The split into frequency bands ----

// libjxl's RemoveRangeAroundZero: 0 within the range, and what lies beyond it.
VML_FORCE_INLINE Floats remove_range(Floats x, float range) { return subtract(x, clamp(x, range)); }

// libjxl's AmplifyRangeAroundZero: twice the value within the range, and `range` more beyond it.
VML_FORCE_INLINE Floats amplify_range(Floats x, float range) { return add(x, clamp(x, range)); }

// libjxl's MaximumClamp: what lies beyond the limit counts less.
VML_FORCE_INLINE Floats compress_above(Floats x, float limit) {
    const Floats within = clamp(x, limit);
    return multiply_add(subtract(x, within), set(kPastClamp), within);
}

void split_low(const float* const xyb[3], float* const lf[3], float* const mf[3], std::size_t width) {
    for (std::size_t x = 0; x < width; x += kLanes) {
        const Floats lf_x = load(lf[0] + x);
        const Floats lf_y = load(lf[1] + x);
        const Floats lf_b = load(lf[2] + x);
        store(mf[0] + x, subtract(load(xyb[0] + x), lf_x));
        store(mf[1] + x, subtract(load(xyb[1] + x), lf_y));
        store(mf[2] + x, subtract(load(xyb[2] + x), lf_b));
        // XybLowFreqToVals
        store(lf[0] + x, multiply(lf_x, set(kLfXScale)));
        store(lf[1] + x, multiply(lf_y, set(kLfYScale)));
        store(lf[2] + x, multiply(multiply_add(set(kLfYToB), lf_y, lf_b), set(kLfBScale)));
    }
}

void split_medium(const float* const raw[2], const float* const blurred[2], float* const mf[2], float* const hf[2],
                  std::size_t width) {
    for (std::size_t x = 0; x < width; x += kLanes) {
        const Floats blurred_x = load(blurred[0] + x);
        const Floats blurred_y = load(blurred[1] + x);
        const Floats hf_x = subtract(load(raw[0] + x), blurred_x);
        const Floats hf_y = subtract(load(raw[1] + x), blurred_y);
        store(mf[0] + x, remove_range(blurred_x, kRemoveMfRange));
        store(mf[1] + x, amplify_range(blurred_y, kAddMfRange));
        // SuppressXByY
        const Floats suppress = set(kSuppress);
        const Floats ratio = divide(suppress, multiply_add(hf_y, hf_y, suppress));
        const Floats scaler = multiply_add(ratio, set(kSuppressRest), set(kSuppressLeast));
        store(hf[0] + x, multiply(scaler, hf_x));
        store(hf[1] + x, hf_y);
    }
}

void split_high(const float* const raw[2], const float* const blurred[2], float* const hf[2], float* const uhf[2],
                float* masking, std::size_t width) {
    const Floats bias = set(kMaskingBias);
    const Floats sqrt_bias = square_root(bias);
    for (std::size_t x = 0; x < width; x += kLanes) {
        const Floats blurred_x = load(blurred[0] + x);
        const Floats hf_x = remove_range(blurred_x, kRemoveHfRange);
        const Floats uhf_x = remove_range(subtract(load(raw[0] + x), blurred_x), kRemoveUhfRange);
        const Floats clamped_y = compress_above(load(blurred[1] + x), kMaxClampHf);
        const Floats rest_y = subtract(load(raw[1] + x), clamped_y);
        const Floats uhf_y = multiply(compress_above(rest_y, kMaxClampUhf), set(kUhfYScale));
        const Floats hf_y = amplify_range(multiply(clamped_y, set(kHfYScale)), kAddHfRange);
        store(hf[0] + x, hf_x);
        store(hf[1] + x, hf_y);
        store(uhf[0] + x, uhf_x);
        store(uhf[1] + x, uhf_y);

        const Floats masking_x = multiply(add(uhf_x, hf_x), set(kMaskingX));
        const Floats masking_y = compiled_multiply_add(uhf_y, set(kMaskingY), multiply(hf_y, set(kMaskingY)));
        const Floats squares = compiled_multiply_add(masking_x, masking_x, multiply(masking_y, masking_y));
        const Floats biased = compiled_multiply_add(set(kMaskingScale), square_root(squares), bias);
        store(masking + x, subtract(square_root(biased), sqrt_bias));
    }
}

// ---- The comparison ----

// Asymmetric Malta penalty in float64: flips signs so r0 >= 0, then penalizes r1 falling outside
// [kMaltaTooSmall * |r0|, kMaltaTooBig * |r0|].
VML_FORCE_INLINE Doubles add_half_open(Doubles primary, Doubles scale, Doubles r0, Doubles r1) {
    const Doubles size0 = magnitude(r0);
    const Doubles turned1 = turned(r1, r0);
    const Doubles nearest =
        smaller(larger(turned1, multiply(set(kMaltaTooSmall), size0)), multiply(set(kMaltaTooBig), size0));
    return add(primary, turned(multiply(scale, subtract(nearest, turned1)), r0));
}

void malta_differences(const float* row0, const float* row1, float norm1, float weight_0gt1, float weight_0lt1,
                       std::size_t width, float* out) {
    for (std::size_t x = 0; x < width; x += kLanes) {
        const Floats r0 = load(row0 + x);
        const Floats r1 = load(row1 + x);
        const Floats sizes = add(magnitude(r0), magnitude(r1));
        const Floats denominator = add(set(norm1), multiply(set(0.5f), sizes));
        const Floats primary = multiply(divide(set(weight_0gt1), denominator), subtract(r0, r1));
        const Floats scale = divide(set(weight_0lt1), denominator);
        const Doubles low = add_half_open(low_doubles(primary), low_doubles(scale), low_doubles(r0), low_doubles(r1));
        const Doubles high =
            add_half_open(high_doubles(primary), high_doubles(scale), high_doubles(r0), high_doubles(r1));
        store(out + x, to_floats(low, high));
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
    VML_FORCE_INLINE Floats load() const {
        return load_anywhere(rows[kY + kMaltaReach] + x + kX);
    }
    // A pixel of a line, and the one across from it.
    template <Offset kOffset>
    VML_FORCE_INLINE Floats at() const {
        return load<kOffset.y, kOffset.x>();
    }
    template <Offset kOffset>
    VML_FORCE_INLINE Floats across() const {
        return load<-kOffset.y, -kOffset.x>();
    }
};

// The sums of lines of nine, seven and five pixels, grouped as libjxl's Sum.
template <int kLine>
VML_FORCE_INLINE Floats long_line(const Around& around) {
    constexpr Offset a = kLongLines[kLine][0], b = kLongLines[kLine][1], c = kLongLines[kLine][2],
                     d = kLongLines[kLine][3];
    const Floats before = add(add(around.at<a>(), around.at<b>()), add(around.at<c>(), around.at<d>()));
    const Floats after = add(add(around.load<0, 0>(), around.across<d>()), add(around.across<c>(), around.across<b>()));
    return add(add(before, after), around.across<a>());
}
template <int kLine>
VML_FORCE_INLINE Floats short_line(const Around& around) {
    constexpr Offset a = kShortLines[kLine][0], b = kShortLines[kLine][1], c = kShortLines[kLine][2];
    const Floats after = add(add(around.load<0, 0>(), around.across<c>()), add(around.across<b>(), around.across<a>()));
    return add(add(around.at<a>(), around.at<b>()), add(around.at<c>(), after));
}
template <int kLine>
VML_FORCE_INLINE Floats lf_line(const Around& around) {
    constexpr Offset a = kLfLines[kLine][0], b = kLfLines[kLine][1];
    const Floats after = add(around.across<b>(), around.across<a>());
    return add(add(around.at<a>(), around.at<b>()), add(around.load<0, 0>(), after));
}

VML_FORCE_INLINE Floats add_square(Floats sum, Floats v) { return multiply_add(v, v, sum); }

void add_malta(const float* differences, std::ptrdiff_t stride, std::size_t width, float* sums) {
    Around around(differences, stride);
    for (std::size_t x = 0; x < width; x += kLanes) {
        around.x = x;
        const Floats long0 = long_line<0>(around);
        Floats sum = multiply(long0, long0);
        sum = add_square(sum, long_line<1>(around));
        sum = add_square(sum, short_line<0>(around));
        sum = add_square(sum, short_line<1>(around));
        const Floats long2 = long_line<2>(around);
        const Floats long3 = long_line<3>(around);
        const Floats long4 = long_line<4>(around);
        const Floats long5 = long_line<5>(around);
        sum = add_square(add_square(add_square(add_square(sum, long2), long3), long4), long5);
        sum = add_square(sum, short_line<2>(around));
        sum = add_square(sum, short_line<3>(around));
        sum = add_square(sum, short_line<4>(around));
        sum = add_square(sum, short_line<5>(around));
        sum = add_square(add_square(add_square(add_square(sum, long5), long4), long3), long2);
        store(sums + x, add(load(sums + x), sum));
    }
}

// The squares of LF lines 0 to kLine, added in this order.
template <int kLine>
VML_FORCE_INLINE Floats lf_lines_to(const Around& around) {
    if constexpr (kLine == 0) {
        const Floats line = lf_line<0>(around);
        return multiply(line, line);
    } else {
        // First: 16 lines at once would not fit the registers.
        const Floats before = lf_lines_to<kLine - 1>(around);
        return add_square(before, lf_line<kLine>(around));
    }
}

void add_malta_lf(const float* differences, std::ptrdiff_t stride, std::size_t width, float* sums) {
    Around around(differences, stride);
    for (std::size_t x = 0; x < width; x += kLanes) {
        around.x = x;
        const Floats sum = lf_lines_to<kLfLineCount - 1>(around);
        store(sums + x, add(load(sums + x), sum));
    }
}

VML_FORCE_INLINE Floats difference(const float* row0, const float* row1) {
    return subtract(load(row0), load(row1));
}

void add_squared_difference(const float* row0, const float* row1, float weight, std::size_t width, float* sums) {
    for (std::size_t x = 0; x < width; x += kLanes) {
        const Floats diff = difference(row0 + x, row1 + x);
        store(sums + x, multiply_add(multiply(diff, diff), set(weight), load(sums + x)));
    }
}

void set_squared_difference(const float* row0, const float* row1, float weight, std::size_t width, float* sums) {
    for (std::size_t x = 0; x < width; x += kLanes) {
        const Floats diff = difference(row0 + x, row1 + x);
        store(sums + x, multiply(multiply(diff, diff), set(weight)));
    }
}

void add_asymmetric_difference(const float* row0, const float* row1, float weight_0gt1, float weight_0lt1,
                               std::size_t width, float* sums) {
    for (std::size_t x = 0; x < width; x += kLanes) {
        const Floats value0 = load(row0 + x);
        const Floats value1 = load(row1 + x);
        const Floats diff = subtract(value0, value1);
        const Floats primary = multiply_add(multiply(diff, diff), set(weight_0gt1), load(sums + x));
        // As in add_half_open: how far value1 lies outside [kAsymmetricTooSmall * value0, value0]. Only its square
        // counts, not its sign.
        const Floats size0 = magnitude(value0);
        const Floats turned1 = turned(value1, value0);
        const Floats nearest = smaller(larger(turned1, multiply(set(kAsymmetricTooSmall), size0)), size0);
        const Floats outside = subtract(nearest, turned1);
        store(sums + x, multiply_add(set(weight_0lt1), multiply(outside, outside), primary));
    }
}

void add_masking_difference(const float* blurred0, const float* blurred1, std::size_t width, float* sums) {
    for (std::size_t x = 0; x < width; x += kLanes) {
        const Floats diff = difference(blurred0 + x, blurred1 + x);
        const Floats scaled = multiply(set(kMaskingDifferenceScale), diff);
        store(sums + x, compiled_multiply_add(scaled, diff, load(sums + x)));
    }
}

void fuzzy_erosion(const float* above, const float* row, const float* below, std::size_t width, float* out) {
    for (std::size_t x = 0; x < width; x += kLanes) {
        // The three smallest values so far, in rising order (for values >= 0).
        Floats least0 = load_anywhere(row + x);
        Floats least1 = add(least0, least0);
        Floats least2 = least1;
        const auto keep_least = [&](const float* at) {
            const Floats v = load_anywhere(at + x);
            const Floats not0 = larger(least0, v);
            const Floats not1 = larger(least1, not0);
            least0 = smaller(least0, v);
            least1 = smaller(least1, not0);
            least2 = smaller(least2, not1);
        };
        keep_least(row - kErosionStep);
        keep_least(row + kErosionStep);
        keep_least(above - kErosionStep);
        keep_least(above);
        keep_least(above + kErosionStep);
        keep_least(below - kErosionStep);
        keep_least(below);
        keep_least(below + kErosionStep);
        const Floats with1 = multiply(set(kErosionWeights[1]), least1);
        const Floats with0 = compiled_multiply_add(set(kErosionWeights[0]), least0, with1);
        store_anywhere(out + x, compiled_multiply_add(set(kErosionWeights[2]), least2, with0));
    }
}

// libjxl's MaskY or MaskDcY.
VML_FORCE_INLINE Doubles mask_of(const Mask& mask, Doubles delta) {
    const Doubles divisor = compiled_multiply_add(set(mask.scaler), delta, set(mask.offset));
    const Doubles c = divide(set(mask.multiplier), divisor);
    const Doubles root = multiply(set(kGlobalScale), add(set(1.0), c));
    return multiply(root, root);
}

void combine(const float* mask, const float* const dc[3], const float* const ac[3], float x_multiplier,
             std::size_t width, float* out) {
    const auto combined_at = [&](std::size_t x) VML_FORCE_INLINE_LAMBDA {
        const Floats delta = load(mask + x);
        const Doubles low = low_doubles(delta), high = high_doubles(delta);
        // libjxl's MaskColor
        const auto masked = [&](const float* const rows[3], const Mask& kind) VML_FORCE_INLINE_LAMBDA {
            const Floats by = to_floats(mask_of(kind, low), mask_of(kind, high));
            const Floats color0 = multiply(load(rows[0] + x), set(x_multiplier));
            const Floats with0 = compiled_multiply_add(color0, by, multiply(load(rows[1] + x), by));
            return compiled_multiply_add(load(rows[2] + x), by, with0);
        };
        return square_root(add(masked(dc, kMaskDcY), masked(ac, kMaskY)));
    };
    std::size_t x = 0;
    for (; x + kLanes <= width; x += kLanes)
        store_anywhere(out + x, combined_at(x));
    if (x == width)
        return;
    alignas(sizeof(Floats)) float last[kLanes];  // `out` ends with the row
    store(last, combined_at(x));
    for (std::size_t i = 0; x + i < width; ++i)
        out[x + i] = last[i];
}

// Five taps around each pixel of a row, as libjxl's HorzConvolve.
VML_FORCE_INLINE Floats blur_5(const float* at, Floats weight0, Floats weight1, Floats weight2) {
    const Floats sides1 = add(load_anywhere(at - 1), load_anywhere(at + 1));
    const Floats sides2 = add(load_anywhere(at - 2), load_anywhere(at + 2));
    const Floats middle = multiply(load_anywhere(at), weight0);
    return multiply_add(sides2, weight2, multiply_add(sides1, weight1, middle));
}

// Kernels::blur_5x5. `scalar_multiply_add`: as libjxl's build for the CPU rounds the last pixels of a row.
template <class MultiplyAdd>
void blur_5x5_with(const float* const rows[5], const float weights[3], std::size_t width, float* out,
                   const MultiplyAdd& scalar_multiply_add) {
    const Floats weight0 = set(weights[0]), weight1 = set(weights[1]), weight2 = set(weights[2]);
    const auto blur_vector = [=](const float* const at[5], float* to) VML_FORCE_INLINE_LAMBDA {
        const auto across = [&](int y) { return blur_5(at[y], weight0, weight1, weight2); };
        const Floats middle = multiply(across(2), weight0);
        const Floats with1 = multiply_add(add(across(1), across(3)), weight1, middle);
        store_anywhere(to, multiply_add(add(across(0), across(4)), weight2, with1));
    };
    blur_5x5_row<kLanes>(rows, weights, width, out, blur_vector, scalar_multiply_add);
}

// Builds a Kernels table combining these shared SIMD kernels with the two ISA-specific ones (blur_5x5, sum_of_cubes).
constexpr Kernels kernels_with(decltype(Kernels::blur_5x5) blur_5x5, decltype(Kernels::sum_of_cubes) sum_of_cubes) {
    return {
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
}

}  // namespace
}  // namespace vml::butteraugli
