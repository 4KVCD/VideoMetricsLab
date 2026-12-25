// SSIMULACRA2's kernels for 64-bit Arm CPUs, Apple's among them (ssimulacra2_kernels.h).
#include <arm_neon.h>

#include "ssimulacra2_kernel_parts.h"
#include "ssimulacra2_kernels.h"

namespace vml::ssimulacra2_kernels {
namespace {

float multiply_add(float a, float b, float c) { return __builtin_fmaf(a, b, c); }

// libjxl's CubeRootAndAdd for x >= 0: three Newton iterations for 1 / cbrt(x) from a guess made of the exponent, a last
// refinement, then x * r^2 + add.
float32x4_t cube_root_and_add(float32x4_t x, float32x4_t add) {
    const int32x4_t exponent_bias = vdupq_n_s32(0x54800000);  // the float bits of 1.0, times 4/3
    constexpr int32_t exponent_third = 0x002AAAAA;            // 1/3 in the exponent's place
    const float32x4_t third = vdupq_n_f32(1.0f / 3);
    const float32x4_t x_third = vmulq_f32(third, x);
    const int32x4_t bits = vreinterpretq_s32_f32(x);
    const int32x4_t guess = vmlsq_n_s32(exponent_bias, vshrq_n_s32(bits, 23), exponent_third);
    const int32x4_t is_zero = vreinterpretq_s32_u32(vceqzq_s32(bits));
    float32x4_t r = vreinterpretq_f32_s32(vbicq_s32(guess, is_zero));  // 0 for x = 0, against NaNs
    for (int i = 0; i < 3; ++i) {
        const float32x4_t r2 = vmulq_f32(r, r);
        r = vfmsq_f32(vmulq_n_f32(r, 4.0f / 3), x_third, vmulq_f32(r2, r2));
    }
    float32x4_t r2 = vmulq_f32(r, r);
    r = vfmaq_f32(r, third, vfmsq_f32(r, x, vmulq_f32(r2, r2)));
    r2 = vmulq_f32(r, r);
    return vfmaq_f32(add, r2, x);
}

void positive_xyb_row(const float* red, const float* green, const float* blue, const float* opsin, float* x_out,
                      float* y_out, float* b_out, std::size_t count) {
    const float32x4_t bias = vdupq_n_f32(opsin[9]);
    const float32x4_t neg_cbrt_bias = vdupq_n_f32(opsin[10]);
    for (std::size_t i = 0; i < count; i += 4) {
        const float32x4_t r = vld1q_f32(red + i);
        const float32x4_t g = vld1q_f32(green + i);
        const float32x4_t b = vld1q_f32(blue + i);
        // OpsinAbsorbance, then ZeroIfNegative and CubeRootAndAdd.
        const auto mixed = [&](const float* weights) {
            const float32x4_t with_blue = vfmaq_n_f32(bias, b, weights[2]);
            const float32x4_t with_green = vfmaq_n_f32(with_blue, g, weights[1]);
            const int32x4_t sum = vreinterpretq_s32_f32(vfmaq_n_f32(with_green, r, weights[0]));
            const int32x4_t not_negative = vbicq_s32(sum, vshrq_n_s32(sum, 31));  // by the sign bit: -0 -> 0
            return cube_root_and_add(vreinterpretq_f32_s32(not_negative), neg_cbrt_bias);
        };
        const float32x4_t mixed0 = mixed(opsin);
        const float32x4_t mixed1 = mixed(opsin + 3);
        const float32x4_t mixed2 = mixed(opsin + 6);
        // StoreXYB, then MakePositiveXYB, which libjxl compiles without fused multiply-adds.
        const float32x4_t x = vmulq_n_f32(vsubq_f32(mixed0, mixed1), 0.5f);
        const float32x4_t y = vmulq_n_f32(vaddq_f32(mixed0, mixed1), 0.5f);
        vst1q_f32(b_out + i, vaddq_f32(vsubq_f32(mixed2, y), vdupq_n_f32(0.55f)));
        vst1q_f32(x_out + i, vaddq_f32(vmulq_n_f32(x, 14.0f), vdupq_n_f32(0.42f)));
        vst1q_f32(y_out + i, vaddq_f32(y, vdupq_n_f32(0.01f)));
    }
}

void multiply_row(const float* a, const float* b, float* out, std::size_t count) {
    for (std::size_t i = 0; i < count; i += 4) {
        vst1q_f32(out + i, vmulq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
    }
}

// One of the three recursive filters along a row, four outputs at once.
struct FourOutputs {
    float32x4_t input[4];
    float32x4_t by_previous, by_before_previous;
    float32x4_t last;  // the last four outputs; the next ones are made from lanes 2 and 3

    FourOutputs(int k, const RowState& state)
        : input{vld1q_f32(kInput[k][0]), vld1q_f32(kInput[k][1]), vld1q_f32(kInput[k][2]), vld1q_f32(kInput[k][3])},
          by_previous(vld1q_f32(kPrevious[k])),
          by_before_previous(vld1q_f32(kBeforePrevious[k])),
          last(vsetq_lane_f32(state.before_previous[k], vdupq_n_f32(state.previous[k]), 2)) {}

    float32x4_t step(float32x4_t inputs) {
        float32x4_t out = vmulq_laneq_f32(input[0], inputs, 0);
        out = vfmaq_laneq_f32(out, input[1], inputs, 1);
        out = vfmaq_laneq_f32(out, input[2], inputs, 2);
        out = vfmaq_laneq_f32(out, input[3], inputs, 3);
        out = vfmaq_laneq_f32(out, by_before_previous, last, 2);
        out = vfmaq_laneq_f32(out, by_previous, last, 3);
        last = out;
        return out;
    }

    void save(int k, RowState& state) const {
        state.previous[k] = vgetq_lane_f32(last, 3);
        state.before_previous[k] = vgetq_lane_f32(last, 2);
    }
};

void blur_row(const float* in, float* out, std::size_t row_width) {
    const auto width = static_cast<std::ptrdiff_t>(row_width);
    RowState state;
    std::ptrdiff_t n = start_row(in, out, width, state, multiply_add);
    if (n < end_of_fours(width)) {
        FourOutputs filter0(0, state), filter1(1, state), filter2(2, state);
        for (; n < end_of_fours(width); n += 4) {
            const float32x4_t inputs = vaddq_f32(vld1q_f32(in + n - kRadius - 1), vld1q_f32(in + n + kRadius - 1));
            const float32x4_t out0 = filter0.step(inputs);
            const float32x4_t out1 = filter1.step(inputs);
            const float32x4_t out2 = filter2.step(inputs);
            vst1q_f32(out + n, vaddq_f32(out0, vaddq_f32(out1, out2)));
        }
        filter0.save(0, state);
        filter1.save(1, state);
        filter2.save(2, state);
    }
    blur_pixels(in, out, width, n, width, state, multiply_add);
}

void blur_rows(const float* const* in, float* const* out, std::size_t rows, std::size_t width) {
    for (std::size_t i = 0; i < rows; ++i)
        blur_row(in[i], out[i], width);
}

// One of the three recursive filters down four columns.
struct ColumnFilter {
    float32x4_t previous, before_previous;

    float32x4_t step(int k, float32x4_t sum) {
        const float32x4_t from_before = vnegq_f32(vfmaq_n_f32(before_previous, previous, kColumnPrevious[k]));
        const float32x4_t out = vfmaq_n_f32(from_before, sum, kColumnInput[k]);
        before_previous = previous;
        previous = out;
        return out;
    }
};

// The three filters down four columns. `state`: their rows of outputs, `count` floats apart.
struct FourColumns {
    ColumnFilter filter0, filter1, filter2;

    FourColumns(const float* state, std::size_t count)
        : filter0{vld1q_f32(state), vld1q_f32(state + count)},
          filter1{vld1q_f32(state + 2 * count), vld1q_f32(state + 3 * count)},
          filter2{vld1q_f32(state + 4 * count), vld1q_f32(state + 5 * count)} {}

    float32x4_t step(float32x4_t sum) {
        const float32x4_t out0 = filter0.step(0, sum);
        const float32x4_t out1 = filter1.step(1, sum);
        const float32x4_t out2 = filter2.step(2, sum);
        return vaddq_f32(out0, vaddq_f32(out1, out2));
    }

    void save(float* state, std::size_t count) const {
        vst1q_f32(state, filter0.previous);
        vst1q_f32(state + count, filter0.before_previous);
        vst1q_f32(state + 2 * count, filter1.previous);
        vst1q_f32(state + 3 * count, filter1.before_previous);
        vst1q_f32(state + 4 * count, filter2.previous);
        vst1q_f32(state + 5 * count, filter2.before_previous);
    }
};

// Sixteen columns side by side: each step of a filter waits for the one before, and the CPU makes the other columns'
// meanwhile.
void blur_column_steps(const float* const* tops, const float* const* bottoms, float* state, float* const* outs,
                       std::size_t steps, std::size_t count) {
    for (std::size_t i = 0; i < count; i += 16) {
        FourColumns columns[4] = {{state + i, count}, {state + i + 4, count}, {state + i + 8, count},
                                  {state + i + 12, count}};
        for (std::size_t k = 0; k < steps; ++k) {
            for (std::size_t j = 0; j < 4; ++j) {
                const std::size_t x = i + 4 * j;
                const float32x4_t below = vld1q_f32(bottoms[k] + x);
                const float32x4_t sum = tops[k] ? vaddq_f32(vld1q_f32(tops[k] + x), below) : below;
                const float32x4_t out = columns[j].step(sum);
                if (outs[k])
                    vst1q_f32(outs[k] + x, out);
            }
        }
        for (std::size_t j = 0; j < 4; ++j)
            columns[j].save(state + i + 4 * j, count);
    }
}

void halve_rows(const float* upper, const float* lower, std::size_t in_width, float* out) {
    std::size_t x = 0;
    for (; 2 * x + 8 <= in_width; x += 4) {
        // A row's 8 pixels: the ones with an even place, then the ones with an odd place.
        const float32x4x2_t above = vld2q_f32(upper + 2 * x);
        const float32x4x2_t below = vld2q_f32(lower + 2 * x);
        const float32x4_t of_upper = vaddq_f32(vaddq_f32(vdupq_n_f32(0.0f), above.val[0]), above.val[1]);
        const float32x4_t sum = vaddq_f32(vaddq_f32(of_upper, below.val[0]), below.val[1]);
        vst1q_f32(out + x, vmulq_n_f32(sum, 0.25f));
    }
    halve_pixels(upper, lower, in_width, out, x);
}

// Four doubles, in pixel order.
struct Doubles {
    float64x2_t low, high;
};

Doubles to_doubles(float32x4_t v) { return {vcvt_f64_f32(vget_low_f32(v)), vcvt_high_f64_f32(v)}; }

// std::max(v, 0.0), which keeps NaN and -0.
float64x2_t at_least_zero(float64x2_t v) { return vbslq_f64(vcltzq_f64(v), vdupq_n_f64(0.0), v); }

float64x2_t fourth_power(float64x2_t v) {
    const float64x2_t square = vmulq_f64(v, v);
    return vmulq_f64(square, square);
}

// The sums of the maps are made one pixel after the other, as libjxl's scalar code rounds them: each addition waits for
// the one before. Made right after their terms, they wait while the CPU works on the next pixels' terms.

// Adds the terms of two pixels to `totals`, the sums of the terms and of their fourth powers: the first pixel's, then
// the second's unless the row ends with the first. `left`: how many pixels of the row are left from the first one on.
float64x2_t add_terms(float64x2_t totals, float64x2_t v, std::size_t left) {
    const float64x2_t term = at_least_zero(v);
    const float64x2_t power = fourth_power(term);
    totals = vaddq_f64(totals, vzip1q_f64(term, power));
    if (left > 1)
        totals = vaddq_f64(totals, vzip2q_f64(term, power));
    return totals;
}

// The sums of an SsimRow.
struct SsimSums {
    const SsimRow& row;
    float32x4_t c2;
    float64x2_t totals;

    SsimSums(const SsimRow& of, float c2_value) : row(of), c2(vdupq_n_f32(c2_value)), totals(vld1q_f64(of.sums)) {}

    // Adds the first `count` of the four pixels from x on.
    void add(std::size_t x, std::size_t count) {
        const float64x2_t one = vdupq_n_f64(1.0);
        const float32x4_t mu1 = vld1q_f32(row.mean1 + x);
        const float32x4_t mu2 = vld1q_f32(row.mean2 + x);
        const float32x4_t mu11 = vmulq_f32(mu1, mu1);
        const float32x4_t mu22 = vmulq_f32(mu2, mu2);
        const float32x4_t mu12 = vmulq_f32(mu1, mu2);
        // As libjxl: squared as floats, subtracted from 1.0 as doubles.
        const float32x4_t diff = vsubq_f32(mu1, mu2);
        const Doubles square = to_doubles(vmulq_f32(diff, diff));
        const float32x4_t num_m =
            vcvt_high_f32_f64(vcvt_f32_f64(vsubq_f64(one, square.low)), vsubq_f64(one, square.high));
        const float32x4_t num_s = vaddq_f32(vmulq_n_f32(vsubq_f32(vld1q_f32(row.product + x), mu12), 2.0f), c2);
        const float32x4_t variance1 = vsubq_f32(vld1q_f32(row.square1 + x), mu11);
        const float32x4_t variance2 = vsubq_f32(vld1q_f32(row.square2 + x), mu22);
        const float32x4_t denom_s = vaddq_f32(vaddq_f32(variance1, variance2), c2);
        const Doubles similarity = to_doubles(vdivq_f32(vmulq_f32(num_m, num_s), denom_s));
        totals = add_terms(totals, vsubq_f64(one, similarity.low), count);
        if (count > 2)
            totals = add_terms(totals, vsubq_f64(one, similarity.high), count - 2);
    }

    void save() const { vst1q_f64(row.sums, totals); }
};

// The sums of an EdgeRow.
struct EdgeSums {
    const EdgeRow& row;
    float64x2_t artifacts, details_lost;

    explicit EdgeSums(const EdgeRow& of)
        : row(of), artifacts(vld1q_f64(of.sums)), details_lost(vld1q_f64(of.sums + 2)) {}

    // Adds the terms of two pixels, made from their edges in both pictures.
    void add_pair(std::size_t count, float64x2_t edge1, float64x2_t edge2) {
        const float64x2_t one = vdupq_n_f64(1.0);
        const float64x2_t d1 = vsubq_f64(vdivq_f64(vaddq_f64(one, edge2), vaddq_f64(one, edge1)), one);
        artifacts = add_terms(artifacts, d1, count);
        details_lost = add_terms(details_lost, vnegq_f64(d1), count);
    }

    // Adds the first `count` of the four pixels from x on.
    void add(std::size_t x, std::size_t count) {
        // As libjxl: the absolute difference as floats, the rest as doubles.
        const Doubles edge1 = to_doubles(vabdq_f32(vld1q_f32(row.image1 + x), vld1q_f32(row.mean1 + x)));
        const Doubles edge2 = to_doubles(vabdq_f32(vld1q_f32(row.image2 + x), vld1q_f32(row.mean2 + x)));
        add_pair(count, edge1.low, edge2.low);
        if (count > 2)
            add_pair(count - 2, edge1.high, edge2.high);
    }

    void save() const {
        vst1q_f64(row.sums, artifacts);
        vst1q_f64(row.sums + 2, details_lost);
    }
};

void add_edge_row(const EdgeRow& row, std::size_t width) { add_row(width, EdgeSums(row)); }
void add_ssim_row(const SsimRow& row, std::size_t width, float c2) { add_row(width, SsimSums(row, c2)); }

}  // namespace

const Kernels neon_kernels = {
    positive_xyb_row, multiply_row, blur_rows, blur_column_steps, halve_rows, add_edge_row, add_ssim_row,
};

}  // namespace vml::ssimulacra2_kernels
