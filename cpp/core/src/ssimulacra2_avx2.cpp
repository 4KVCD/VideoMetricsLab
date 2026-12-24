// SSIMULACRA2's kernels for CPUs with AVX2 and FMA (ssimulacra2_kernels.h).
#include <immintrin.h>

#include "ssimulacra2_kernel_parts.h"
#include "ssimulacra2_kernels.h"

namespace vml::ssimulacra2_kernels {
namespace {

float multiply_add(float a, float b, float c) {
    return _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(a), _mm_set_ss(b), _mm_set_ss(c)));
}

// libjxl's CubeRootAndAdd for x >= 0: three Newton iterations for 1 / cbrt(x) from a guess made of the exponent, a last
// refinement, then x * r^2 + add.
__m256 cube_root_and_add(__m256 x, __m256 add) {
    const __m256i exponent_bias = _mm256_set1_epi32(0x54800000);   // the float bits of 1.0, times 4/3
    const __m256i exponent_third = _mm256_set1_epi32(0x002AAAAA);  // 1/3 in the exponent's place
    const __m256 third = _mm256_set1_ps(1.0f / 3);
    const __m256 four_thirds = _mm256_set1_ps(4.0f / 3);
    const __m256 x_third = _mm256_mul_ps(third, x);
    const __m256i bits = _mm256_castps_si256(x);
    const __m256i is_zero = _mm256_cmpeq_epi32(bits, _mm256_setzero_si256());
    const __m256i guess =
        _mm256_sub_epi32(exponent_bias, _mm256_mullo_epi32(_mm256_srai_epi32(bits, 23), exponent_third));
    __m256 r = _mm256_castsi256_ps(_mm256_andnot_si256(is_zero, guess));  // 0 for x = 0, against NaNs
    for (int i = 0; i < 3; ++i) {
        const __m256 r2 = _mm256_mul_ps(r, r);
        r = _mm256_fnmadd_ps(x_third, _mm256_mul_ps(r2, r2), _mm256_mul_ps(four_thirds, r));
    }
    __m256 r2 = _mm256_mul_ps(r, r);
    r = _mm256_fmadd_ps(third, _mm256_fnmadd_ps(x, _mm256_mul_ps(r2, r2), r), r);
    r2 = _mm256_mul_ps(r, r);
    return _mm256_fmadd_ps(r2, x, add);
}

void positive_xyb_row(const float* red, const float* green, const float* blue, const float* opsin, float* x_out,
                      float* y_out, float* b_out, std::size_t count) {
    const __m256 bias = _mm256_set1_ps(opsin[9]);
    const __m256 neg_cbrt_bias = _mm256_set1_ps(opsin[10]);
    const __m256 half = _mm256_set1_ps(0.5f);
    for (std::size_t i = 0; i < count; i += 8) {
        const __m256 r = _mm256_load_ps(red + i);
        const __m256 g = _mm256_load_ps(green + i);
        const __m256 b = _mm256_load_ps(blue + i);
        // OpsinAbsorbance, then ZeroIfNegative and CubeRootAndAdd.
        const auto mixed = [&](const float* weights) {
            const __m256 with_blue = _mm256_fmadd_ps(_mm256_set1_ps(weights[2]), b, bias);
            const __m256 with_green = _mm256_fmadd_ps(_mm256_set1_ps(weights[1]), g, with_blue);
            const __m256 sum = _mm256_fmadd_ps(_mm256_set1_ps(weights[0]), r, with_green);
            const __m256 not_negative = _mm256_blendv_ps(sum, _mm256_setzero_ps(), sum);  // by the sign bit: -0 -> 0
            return cube_root_and_add(not_negative, neg_cbrt_bias);
        };
        const __m256 mixed0 = mixed(opsin);
        const __m256 mixed1 = mixed(opsin + 3);
        const __m256 mixed2 = mixed(opsin + 6);
        // StoreXYB, then MakePositiveXYB, which libjxl compiles without fused multiply-adds.
        const __m256 x = _mm256_mul_ps(half, _mm256_sub_ps(mixed0, mixed1));
        const __m256 y = _mm256_mul_ps(half, _mm256_add_ps(mixed0, mixed1));
        _mm256_store_ps(b_out + i, _mm256_add_ps(_mm256_sub_ps(mixed2, y), _mm256_set1_ps(0.55f)));
        _mm256_store_ps(x_out + i, _mm256_add_ps(_mm256_mul_ps(x, _mm256_set1_ps(14.0f)), _mm256_set1_ps(0.42f)));
        _mm256_store_ps(y_out + i, _mm256_add_ps(y, _mm256_set1_ps(0.01f)));
    }
}

void multiply_row(const float* a, const float* b, float* out, std::size_t count) {
    for (std::size_t i = 0; i < count; i += 8) {
        _mm256_store_ps(out + i, _mm256_mul_ps(_mm256_load_ps(a + i), _mm256_load_ps(b + i)));
    }
}

// Two floats, each in all lanes of its half: row a's below, row b's above.
__m256 two_rows(float a, float b) { return _mm256_set_m128(_mm_set1_ps(b), _mm_set1_ps(a)); }

// One of the three recursive filters along two rows, four outputs of each at once.
struct FourOutputs {
    __m256 input[4];
    __m256 by_previous, by_before_previous;
    __m256 previous, before_previous;

    FourOutputs(int k, const RowState& a, const RowState& b)
        : input{_mm256_broadcast_ps(reinterpret_cast<const __m128*>(kInput[k][0])),
                _mm256_broadcast_ps(reinterpret_cast<const __m128*>(kInput[k][1])),
                _mm256_broadcast_ps(reinterpret_cast<const __m128*>(kInput[k][2])),
                _mm256_broadcast_ps(reinterpret_cast<const __m128*>(kInput[k][3]))},
          by_previous(_mm256_broadcast_ps(reinterpret_cast<const __m128*>(kPrevious[k]))),
          by_before_previous(_mm256_broadcast_ps(reinterpret_cast<const __m128*>(kBeforePrevious[k]))),
          previous(two_rows(a.previous[k], b.previous[k])),
          before_previous(two_rows(a.before_previous[k], b.before_previous[k])) {}

    // `in0` to `in3`: each of the four inputs in all lanes of its row's half.
    __m256 step(__m256 in0, __m256 in1, __m256 in2, __m256 in3) {
        __m256 out = _mm256_mul_ps(in0, input[0]);
        out = _mm256_fmadd_ps(input[1], in1, out);
        out = _mm256_fmadd_ps(input[2], in2, out);
        out = _mm256_fmadd_ps(input[3], in3, out);
        out = _mm256_fmadd_ps(by_before_previous, before_previous, out);
        out = _mm256_fmadd_ps(by_previous, previous, out);
        before_previous = _mm256_permute_ps(out, 0xAA);
        previous = _mm256_permute_ps(out, 0xFF);
        return out;
    }

    void save(int k, RowState& a, RowState& b) const {
        a.previous[k] = _mm256_cvtss_f32(previous);
        a.before_previous[k] = _mm256_cvtss_f32(before_previous);
        b.previous[k] = _mm_cvtss_f32(_mm256_extractf128_ps(previous, 1));
        b.before_previous[k] = _mm_cvtss_f32(_mm256_extractf128_ps(before_previous, 1));
    }
};

void blur_rows2(const float* in_a, float* out_a, const float* in_b, float* out_b, std::size_t row_width) {
    const auto width = static_cast<std::ptrdiff_t>(row_width);
    RowState a, b;
    start_row(in_a, out_a, width, a, multiply_add);
    std::ptrdiff_t n = start_row(in_b, out_b, width, b, multiply_add);
    if (n < end_of_fours(width)) {
        FourOutputs filter0(0, a, b), filter1(1, a, b), filter2(2, a, b);
        for (; n < end_of_fours(width); n += 4) {
            const auto both = [n](const float* row_a, const float* row_b, std::ptrdiff_t at) {
                return _mm256_loadu2_m128(row_b + n + at, row_a + n + at);
            };
            const __m256 sum = _mm256_add_ps(both(in_a, in_b, -kRadius - 1), both(in_a, in_b, kRadius - 1));
            const __m256 in0 = _mm256_permute_ps(sum, 0x00);
            const __m256 in1 = _mm256_permute_ps(sum, 0x55);
            const __m256 in2 = _mm256_permute_ps(sum, 0xAA);
            const __m256 in3 = _mm256_permute_ps(sum, 0xFF);
            const __m256 out0 = filter0.step(in0, in1, in2, in3);
            const __m256 out1 = filter1.step(in0, in1, in2, in3);
            const __m256 out2 = filter2.step(in0, in1, in2, in3);
            _mm256_storeu2_m128(out_b + n, out_a + n, _mm256_add_ps(out0, _mm256_add_ps(out1, out2)));
        }
        filter0.save(0, a, b);
        filter1.save(1, a, b);
        filter2.save(2, a, b);
    }
    blur_pixels(in_a, out_a, width, n, width, a, multiply_add);
    blur_pixels(in_b, out_b, width, n, width, b, multiply_add);
}

// The second row of blur_rows2 is nearly free: one row is blurred as both.
void blur_row(const float* in, float* out, std::size_t width) { blur_rows2(in, out, in, out, width); }

// One of the three recursive filters down eight columns.
struct ColumnFilter {
    __m256 previous, before_previous;

    __m256 step(int k, __m256 sum) {
        const __m256 from_before = _mm256_fnmsub_ps(_mm256_set1_ps(kColumnPrevious[k]), previous, before_previous);
        const __m256 out = _mm256_fmadd_ps(_mm256_set1_ps(kColumnInput[k]), sum, from_before);
        before_previous = previous;
        previous = out;
        return out;
    }
};

void blur_column_steps(const float* const* tops, const float* const* bottoms, float* state, float* const* outs,
                       std::size_t steps, std::size_t count) {
    for (std::size_t i = 0; i < count; i += 8) {
        const auto state_row = [=](std::size_t row) { return state + row * count + i; };
        ColumnFilter filter0{_mm256_load_ps(state_row(0)), _mm256_load_ps(state_row(1))};
        ColumnFilter filter1{_mm256_load_ps(state_row(2)), _mm256_load_ps(state_row(3))};
        ColumnFilter filter2{_mm256_load_ps(state_row(4)), _mm256_load_ps(state_row(5))};
        for (std::size_t k = 0; k < steps; ++k) {
            const __m256 below = _mm256_load_ps(bottoms[k] + i);
            const __m256 sum = tops[k] ? _mm256_add_ps(_mm256_load_ps(tops[k] + i), below) : below;
            const __m256 out0 = filter0.step(0, sum);
            const __m256 out1 = filter1.step(1, sum);
            const __m256 out2 = filter2.step(2, sum);
            if (outs[k])
                _mm256_store_ps(outs[k] + i, _mm256_add_ps(out0, _mm256_add_ps(out1, out2)));
        }
        _mm256_store_ps(state_row(0), filter0.previous);
        _mm256_store_ps(state_row(1), filter0.before_previous);
        _mm256_store_ps(state_row(2), filter1.previous);
        _mm256_store_ps(state_row(3), filter1.before_previous);
        _mm256_store_ps(state_row(4), filter2.previous);
        _mm256_store_ps(state_row(5), filter2.before_previous);
    }
}

// std::max(v, 0.0), which keeps NaN and -0.
__m256d at_least_zero(__m256d v) { return _mm256_andnot_pd(_mm256_cmp_pd(v, _mm256_setzero_pd(), _CMP_LT_OQ), v); }

__m256d fourth_power(__m256d v) {
    const __m256d square = _mm256_mul_pd(v, v);
    return _mm256_mul_pd(square, square);
}

// The sums of the maps are made one pixel after the other, as libjxl's scalar code rounds them: each addition waits for
// the one before. Made right after their terms, they wait while the CPU works on the next pixels' terms.

void add_ssim_row(const float* m1, const float* m2, const float* s11, const float* s22, const float* s12,
                  std::size_t width, float c2_value, double* sums) {
    const __m256d one = _mm256_set1_pd(1.0);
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
        const __m128 num_m = _mm256_cvtpd_ps(_mm256_sub_pd(one, _mm256_cvtps_pd(_mm_mul_ps(diff, diff))));
        const __m128 num_s = _mm_add_ps(_mm_mul_ps(two, _mm_sub_ps(_mm_loadu_ps(s12 + x), mu12)), c2);
        const __m128 denom_s = _mm_add_ps(
            _mm_add_ps(_mm_sub_ps(_mm_loadu_ps(s11 + x), mu11), _mm_sub_ps(_mm_loadu_ps(s22 + x), mu22)), c2);
        const __m128 similarity = _mm_div_ps(_mm_mul_ps(num_m, num_s), denom_s);
        const __m256d term = at_least_zero(_mm256_sub_pd(one, _mm256_cvtps_pd(similarity)));
        const __m256d power = fourth_power(term);
        // {term, power} of pixels 0 and 2, and of pixels 1 and 3.
        const __m256d even = _mm256_unpacklo_pd(term, power);
        const __m256d odd = _mm256_unpackhi_pd(term, power);
        const std::size_t left = width - x;
        totals = _mm_add_pd(totals, _mm256_castpd256_pd128(even));
        if (left > 1)
            totals = _mm_add_pd(totals, _mm256_castpd256_pd128(odd));
        if (left > 2)
            totals = _mm_add_pd(totals, _mm256_extractf128_pd(even, 1));
        if (left > 3)
            totals = _mm_add_pd(totals, _mm256_extractf128_pd(odd, 1));
    }
    _mm_storeu_pd(sums, totals);
}

void add_edge_row(const float* img1, const float* mu1, const float* img2, const float* mu2, std::size_t width,
                  double* sums) {
    const __m256d one = _mm256_set1_pd(1.0);
    const __m128 no_sign = _mm_castsi128_ps(_mm_set1_epi32(0x7FFFFFFF));
    const __m256d sign = _mm256_set1_pd(-0.0);
    __m256d totals = _mm256_loadu_pd(sums);
    for (std::size_t x = 0; x < width; x += 4) {
        // As libjxl: the absolute difference as floats, the rest as doubles.
        const auto edge = [&](const float* image, const float* mean) {
            const __m128 difference = _mm_sub_ps(_mm_loadu_ps(image + x), _mm_loadu_ps(mean + x));
            return _mm256_cvtps_pd(_mm_and_ps(difference, no_sign));
        };
        const __m256d ratio = _mm256_div_pd(_mm256_add_pd(one, edge(img2, mu2)), _mm256_add_pd(one, edge(img1, mu1)));
        const __m256d d1 = _mm256_sub_pd(ratio, one);
        const __m256d artifact = at_least_zero(d1);
        const __m256d detail_lost = at_least_zero(_mm256_xor_pd(d1, sign));
        const __m256d artifact_power = fourth_power(artifact);
        const __m256d detail_power = fourth_power(detail_lost);
        // The four terms of each pixel in one vector: of pixels 0 and 2 half by half, and of pixels 1 and 3.
        const __m256d artifacts_even = _mm256_unpacklo_pd(artifact, artifact_power);
        const __m256d artifacts_odd = _mm256_unpackhi_pd(artifact, artifact_power);
        const __m256d details_even = _mm256_unpacklo_pd(detail_lost, detail_power);
        const __m256d details_odd = _mm256_unpackhi_pd(detail_lost, detail_power);
        const std::size_t left = width - x;
        totals = _mm256_add_pd(totals, _mm256_permute2f128_pd(artifacts_even, details_even, 0x20));
        if (left > 1)
            totals = _mm256_add_pd(totals, _mm256_permute2f128_pd(artifacts_odd, details_odd, 0x20));
        if (left > 2)
            totals = _mm256_add_pd(totals, _mm256_permute2f128_pd(artifacts_even, details_even, 0x31));
        if (left > 3)
            totals = _mm256_add_pd(totals, _mm256_permute2f128_pd(artifacts_odd, details_odd, 0x31));
    }
    _mm256_storeu_pd(sums, totals);
}

}  // namespace

const Kernels avx2_kernels = {
    positive_xyb_row, multiply_row, blur_row, blur_rows2, blur_column_steps, add_ssim_row, add_edge_row,
};

}  // namespace vml::ssimulacra2_kernels
