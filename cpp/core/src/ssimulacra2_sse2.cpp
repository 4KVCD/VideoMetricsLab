// SSIMULACRA2's kernels for every x86-64 CPU (ssimulacra2_kernels.h). SSE2 has no fused multiply-add: these round
// twice.
#include <emmintrin.h>

#include "ssimulacra2_kernel_parts.h"
#include "ssimulacra2_kernels.h"

namespace vml::ssimulacra2_kernels {
namespace {

float multiply_add(float a, float b, float c) { return a * b + c; }

__m128 multiply_add(__m128 a, __m128 b, __m128 c) { return _mm_add_ps(_mm_mul_ps(a, b), c); }

// c - a * b
__m128 subtract_product(__m128 a, __m128 b, __m128 c) { return _mm_sub_ps(c, _mm_mul_ps(a, b)); }

// The low 32 bits of the products, for factors >= 0 (SSE2 only multiplies every other lane).
__m128i multiply_int32(__m128i a, __m128i b) {
    const __m128i even = _mm_mul_epu32(a, b);
    const __m128i odd = _mm_mul_epu32(_mm_srli_si128(a, 4), _mm_srli_si128(b, 4));
    return _mm_unpacklo_epi32(_mm_shuffle_epi32(even, _MM_SHUFFLE(0, 0, 2, 0)),
                              _mm_shuffle_epi32(odd, _MM_SHUFFLE(0, 0, 2, 0)));
}

// libjxl's CubeRootAndAdd for x >= 0: three Newton iterations for 1 / cbrt(x) from a guess made of the exponent, a last
// refinement, then x * r^2 + add.
__m128 cube_root_and_add(__m128 x, __m128 add) {
    const __m128i exponent_bias = _mm_set1_epi32(0x54800000);   // the float bits of 1.0, times 4/3
    const __m128i exponent_third = _mm_set1_epi32(0x002AAAAA);  // 1/3 in the exponent's place
    const __m128 third = _mm_set1_ps(1.0f / 3);
    const __m128 four_thirds = _mm_set1_ps(4.0f / 3);
    const __m128 x_third = _mm_mul_ps(third, x);
    const __m128i bits = _mm_castps_si128(x);
    const __m128i is_zero = _mm_cmpeq_epi32(bits, _mm_setzero_si128());
    const __m128i guess = _mm_sub_epi32(exponent_bias, multiply_int32(_mm_srai_epi32(bits, 23), exponent_third));
    __m128 r = _mm_castsi128_ps(_mm_andnot_si128(is_zero, guess));  // 0 for x = 0, against NaNs
    for (int i = 0; i < 3; ++i) {
        const __m128 r2 = _mm_mul_ps(r, r);
        r = subtract_product(x_third, _mm_mul_ps(r2, r2), _mm_mul_ps(four_thirds, r));
    }
    __m128 r2 = _mm_mul_ps(r, r);
    r = multiply_add(third, subtract_product(x, _mm_mul_ps(r2, r2), r), r);
    r2 = _mm_mul_ps(r, r);
    return multiply_add(r2, x, add);
}

void positive_xyb_row(const float* red, const float* green, const float* blue, const float* opsin, float* x_out,
                      float* y_out, float* b_out, std::size_t count) {
    const __m128 bias = _mm_set1_ps(opsin[9]);
    const __m128 neg_cbrt_bias = _mm_set1_ps(opsin[10]);
    const __m128 half = _mm_set1_ps(0.5f);
    for (std::size_t i = 0; i < count; i += 4) {
        const __m128 r = _mm_load_ps(red + i);
        const __m128 g = _mm_load_ps(green + i);
        const __m128 b = _mm_load_ps(blue + i);
        // OpsinAbsorbance, then ZeroIfNegative and CubeRootAndAdd.
        const auto mixed = [&](const float* weights) {
            const __m128 with_blue = multiply_add(_mm_set1_ps(weights[2]), b, bias);
            const __m128 with_green = multiply_add(_mm_set1_ps(weights[1]), g, with_blue);
            const __m128 sum = multiply_add(_mm_set1_ps(weights[0]), r, with_green);
            const __m128i negative = _mm_srai_epi32(_mm_castps_si128(sum), 31);  // by the sign bit: -0 -> 0
            return cube_root_and_add(_mm_andnot_ps(_mm_castsi128_ps(negative), sum), neg_cbrt_bias);
        };
        const __m128 mixed0 = mixed(opsin);
        const __m128 mixed1 = mixed(opsin + 3);
        const __m128 mixed2 = mixed(opsin + 6);
        // StoreXYB, then MakePositiveXYB.
        const __m128 x = _mm_mul_ps(half, _mm_sub_ps(mixed0, mixed1));
        const __m128 y = _mm_mul_ps(half, _mm_add_ps(mixed0, mixed1));
        _mm_store_ps(b_out + i, _mm_add_ps(_mm_sub_ps(mixed2, y), _mm_set1_ps(0.55f)));
        _mm_store_ps(x_out + i, _mm_add_ps(_mm_mul_ps(x, _mm_set1_ps(14.0f)), _mm_set1_ps(0.42f)));
        _mm_store_ps(y_out + i, _mm_add_ps(y, _mm_set1_ps(0.01f)));
    }
}

void multiply_row(const float* a, const float* b, float* out, std::size_t count) {
    for (std::size_t i = 0; i < count; i += 4) {
        _mm_store_ps(out + i, _mm_mul_ps(_mm_load_ps(a + i), _mm_load_ps(b + i)));
    }
}

template <int kLane>
__m128 all_lanes(__m128 v) {
    return _mm_shuffle_ps(v, v, _MM_SHUFFLE(kLane, kLane, kLane, kLane));
}

// One of the three recursive filters along a row, four outputs at once.
struct FourOutputs {
    __m128 input[4];
    __m128 by_previous, by_before_previous;
    __m128 previous, before_previous;

    FourOutputs(int k, const RowState& state)
        : input{_mm_load_ps(kInput[k][0]), _mm_load_ps(kInput[k][1]), _mm_load_ps(kInput[k][2]),
                _mm_load_ps(kInput[k][3])},
          by_previous(_mm_load_ps(kPrevious[k])),
          by_before_previous(_mm_load_ps(kBeforePrevious[k])),
          previous(_mm_set1_ps(state.previous[k])),
          before_previous(_mm_set1_ps(state.before_previous[k])) {}

    // `in0` to `in3`: each of the four inputs in all lanes.
    __m128 step(__m128 in0, __m128 in1, __m128 in2, __m128 in3) {
        __m128 out = _mm_mul_ps(in0, input[0]);
        out = multiply_add(input[1], in1, out);
        out = multiply_add(input[2], in2, out);
        out = multiply_add(input[3], in3, out);
        out = multiply_add(by_before_previous, before_previous, out);
        out = multiply_add(by_previous, previous, out);
        before_previous = all_lanes<2>(out);
        previous = all_lanes<3>(out);
        return out;
    }

    void save(int k, RowState& state) const {
        state.previous[k] = _mm_cvtss_f32(previous);
        state.before_previous[k] = _mm_cvtss_f32(before_previous);
    }
};

void blur_row(const float* in, float* out, std::size_t row_width) {
    const auto width = static_cast<std::ptrdiff_t>(row_width);
    const auto scalar_multiply_add = [](float a, float b, float c) { return multiply_add(a, b, c); };
    RowState state;
    std::ptrdiff_t n = start_row(in, out, width, state, scalar_multiply_add);
    if (n < end_of_fours(width)) {
        FourOutputs filter0(0, state), filter1(1, state), filter2(2, state);
        for (; n < end_of_fours(width); n += 4) {
            const __m128 sum = _mm_add_ps(_mm_loadu_ps(in + n - kRadius - 1), _mm_loadu_ps(in + n + kRadius - 1));
            const __m128 in0 = all_lanes<0>(sum);
            const __m128 in1 = all_lanes<1>(sum);
            const __m128 in2 = all_lanes<2>(sum);
            const __m128 in3 = all_lanes<3>(sum);
            const __m128 out0 = filter0.step(in0, in1, in2, in3);
            const __m128 out1 = filter1.step(in0, in1, in2, in3);
            const __m128 out2 = filter2.step(in0, in1, in2, in3);
            _mm_storeu_ps(out + n, _mm_add_ps(out0, _mm_add_ps(out1, out2)));
        }
        filter0.save(0, state);
        filter1.save(1, state);
        filter2.save(2, state);
    }
    blur_pixels(in, out, width, n, width, state, scalar_multiply_add);
}

void blur_rows2(const float* in_a, float* out_a, const float* in_b, float* out_b, std::size_t width) {
    blur_row(in_a, out_a, width);
    blur_row(in_b, out_b, width);
}

// One of the three recursive filters down four columns.
struct ColumnFilter {
    __m128 previous, before_previous;

    __m128 step(int k, __m128 sum) {
        const __m128 from_before = _mm_sub_ps(_mm_mul_ps(_mm_set1_ps(-kColumnPrevious[k]), previous), before_previous);
        const __m128 out = multiply_add(_mm_set1_ps(kColumnInput[k]), sum, from_before);
        before_previous = previous;
        previous = out;
        return out;
    }
};

void blur_column_steps(const float* const* tops, const float* const* bottoms, float* state, float* const* outs,
                       std::size_t steps, std::size_t count) {
    for (std::size_t i = 0; i < count; i += 4) {
        const auto state_row = [=](std::size_t row) { return state + row * count + i; };
        ColumnFilter filter0{_mm_load_ps(state_row(0)), _mm_load_ps(state_row(1))};
        ColumnFilter filter1{_mm_load_ps(state_row(2)), _mm_load_ps(state_row(3))};
        ColumnFilter filter2{_mm_load_ps(state_row(4)), _mm_load_ps(state_row(5))};
        for (std::size_t k = 0; k < steps; ++k) {
            const __m128 below = _mm_load_ps(bottoms[k] + i);
            const __m128 sum = tops[k] ? _mm_add_ps(_mm_load_ps(tops[k] + i), below) : below;
            const __m128 out0 = filter0.step(0, sum);
            const __m128 out1 = filter1.step(1, sum);
            const __m128 out2 = filter2.step(2, sum);
            if (outs[k])
                _mm_store_ps(outs[k] + i, _mm_add_ps(out0, _mm_add_ps(out1, out2)));
        }
        _mm_store_ps(state_row(0), filter0.previous);
        _mm_store_ps(state_row(1), filter0.before_previous);
        _mm_store_ps(state_row(2), filter1.previous);
        _mm_store_ps(state_row(3), filter1.before_previous);
        _mm_store_ps(state_row(4), filter2.previous);
        _mm_store_ps(state_row(5), filter2.before_previous);
    }
}

// Four doubles, in pixel order.
struct Doubles {
    __m128d low, high;
};

Doubles to_doubles(__m128 v) { return {_mm_cvtps_pd(v), _mm_cvtps_pd(_mm_movehl_ps(v, v))}; }

// std::max(v, 0.0), which keeps NaN and -0.
__m128d at_least_zero(__m128d v) { return _mm_andnot_pd(_mm_cmplt_pd(v, _mm_setzero_pd()), v); }

__m128d fourth_power(__m128d v) {
    const __m128d square = _mm_mul_pd(v, v);
    return _mm_mul_pd(square, square);
}

// The sums of the maps are made one pixel after the other, as libjxl's scalar code rounds them: each addition waits for
// the one before. Made right after their terms, they wait while the CPU works on the next pixels' terms.

// Adds the terms of two pixels to `totals`, the sums of the terms and of their fourth powers: the first pixel's, then
// the second's unless the row ends with the first. `left`: how many pixels of the row are left from the first one on.
__m128d add_terms(__m128d totals, __m128d v, std::size_t left) {
    const __m128d term = at_least_zero(v);
    const __m128d power = fourth_power(term);
    totals = _mm_add_pd(totals, _mm_unpacklo_pd(term, power));
    if (left > 1)
        totals = _mm_add_pd(totals, _mm_unpackhi_pd(term, power));
    return totals;
}

void add_ssim_row(const float* m1, const float* m2, const float* s11, const float* s22, const float* s12,
                  std::size_t width, float c2_value, double* sums) {
    const __m128d one = _mm_set1_pd(1.0);
    const __m128 two = _mm_set1_ps(2.0f);
    const __m128 c2 = _mm_set1_ps(c2_value);
    __m128d totals = _mm_loadu_pd(sums);
    for (std::size_t x = 0; x < width; x += 4) {
        const __m128 mu1 = _mm_loadu_ps(m1 + x);
        const __m128 mu2 = _mm_loadu_ps(m2 + x);
        const __m128 mu11 = _mm_mul_ps(mu1, mu1);
        const __m128 mu22 = _mm_mul_ps(mu2, mu2);
        const __m128 mu12 = _mm_mul_ps(mu1, mu2);
        // As libjxl: squared as floats, subtracted from 1.0 as doubles.
        const __m128 diff = _mm_sub_ps(mu1, mu2);
        const Doubles square = to_doubles(_mm_mul_ps(diff, diff));
        const __m128 num_m =
            _mm_movelh_ps(_mm_cvtpd_ps(_mm_sub_pd(one, square.low)), _mm_cvtpd_ps(_mm_sub_pd(one, square.high)));
        const __m128 num_s = _mm_add_ps(_mm_mul_ps(two, _mm_sub_ps(_mm_loadu_ps(s12 + x), mu12)), c2);
        const __m128 denom_s = _mm_add_ps(
            _mm_add_ps(_mm_sub_ps(_mm_loadu_ps(s11 + x), mu11), _mm_sub_ps(_mm_loadu_ps(s22 + x), mu22)), c2);
        const Doubles similarity = to_doubles(_mm_div_ps(_mm_mul_ps(num_m, num_s), denom_s));
        totals = add_terms(totals, _mm_sub_pd(one, similarity.low), width - x);
        if (width - x > 2)
            totals = add_terms(totals, _mm_sub_pd(one, similarity.high), width - x - 2);
    }
    _mm_storeu_pd(sums, totals);
}

void add_edge_row(const float* img1, const float* mu1, const float* img2, const float* mu2, std::size_t width,
                  double* sums) {
    const __m128d one = _mm_set1_pd(1.0);
    const __m128d sign = _mm_set1_pd(-0.0);
    const __m128 no_sign = _mm_castsi128_ps(_mm_set1_epi32(0x7FFFFFFF));
    __m128d artifacts = _mm_loadu_pd(sums);
    __m128d details_lost = _mm_loadu_pd(sums + 2);
    // Adds the terms of two pixels, made from their edges in both pictures.
    const auto add_pair = [&](std::size_t left, __m128d edge1, __m128d edge2) {
        const __m128d d1 = _mm_sub_pd(_mm_div_pd(_mm_add_pd(one, edge2), _mm_add_pd(one, edge1)), one);
        artifacts = add_terms(artifacts, d1, left);
        details_lost = add_terms(details_lost, _mm_xor_pd(d1, sign), left);
    };
    for (std::size_t x = 0; x < width; x += 4) {
        // As libjxl: the absolute difference as floats, the rest as doubles.
        const auto edge = [&](const float* image, const float* mean) {
            const __m128 difference = _mm_sub_ps(_mm_loadu_ps(image + x), _mm_loadu_ps(mean + x));
            return to_doubles(_mm_and_ps(difference, no_sign));
        };
        const Doubles edge1 = edge(img1, mu1);
        const Doubles edge2 = edge(img2, mu2);
        add_pair(width - x, edge1.low, edge2.low);
        if (width - x > 2)
            add_pair(width - x - 2, edge1.high, edge2.high);
    }
    _mm_storeu_pd(sums, artifacts);
    _mm_storeu_pd(sums + 2, details_lost);
}

}  // namespace

const Kernels sse2_kernels = {
    positive_xyb_row, multiply_row, blur_row, blur_rows2, blur_column_steps, add_ssim_row, add_edge_row,
};

}  // namespace vml::ssimulacra2_kernels
