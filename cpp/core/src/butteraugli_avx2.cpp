// Butteraugli's kernels for CPUs with AVX2 and FMA (butteraugli_kernels.h).
#include "simd_avx2.h"
#include "butteraugli_simd.h"

namespace vml::butteraugli {
namespace {

// The cubes of 4 values (cube_by_pow). The square of a float is exact in a double, so its product with the value is
// rounded once, and the fused multiply-subtract gives what the rounding cut off.
VML_FORCE_INLINE __m256d cubes(const float* values) {
    const __m256d sign_bit = _mm256_set1_pd(-0.0);
    const __m256d x = _mm256_andnot_pd(sign_bit, _mm256_cvtps_pd(_mm_loadu_ps(values)));
    const __m256d square = _mm256_mul_pd(x, x);
    const __m256d cube = _mm256_mul_pd(square, x);
    const __m256d cut_off = _mm256_andnot_pd(sign_bit, _mm256_fmsub_pd(square, x, cube));
    const __m256d exponent = _mm256_and_pd(cube, _mm256_castsi256_pd(_mm256_set1_epi64x(0x7ff0000000000000)));
    // "Not less or equal", so that NaN and infinity count as unsure.
    const __m256d unsure = _mm256_cmp_pd(cut_off, _mm256_mul_pd(exponent, _mm256_set1_pd(kCubeUnsure)), _CMP_NLE_UQ);
    const int lanes = _mm256_movemask_pd(unsure);
    if (lanes == 0)
        return cube;
    alignas(32) double made[4];
    _mm256_store_pd(made, cube);
    for (int i = 0; i < 4; ++i) {
        if ((lanes >> i & 1) != 0)
            made[i] = cube_by_pow(values[i]);
    }
    return _mm256_load_pd(made);
}

}  // namespace

double sum_of_cubes_avx2(const float* values, std::size_t count) {
    const std::size_t whole = count / 8 * 8;
    __m256d low = _mm256_setzero_pd();
    __m256d high = _mm256_setzero_pd();
    for (std::size_t i = 0; i < whole; i += 8) {
        low = _mm256_add_pd(low, cubes(values + i));
        high = _mm256_add_pd(high, cubes(values + i + 4));
    }
    double sums[8];
    _mm256_storeu_pd(sums, low);
    _mm256_storeu_pd(sums + 4, high);
    return join_block(sums, values, whole, count);
}

void blur_5x5_avx2(const float* const rows[5], const float weights[3], std::size_t width, float* out) {
    if (width < 10) {  // libjxl's narrow rows, whose multiply-adds are never fused
        blur_5x5_pixels(rows, weights, width, 0, width, out, [](float a, float b, float c) { return a * b + c; });
        return;
    }
    blur_5x5_with(rows, weights, width, out, [](float a, float b, float c) { return multiply_add(a, b, c); });
}

constinit const Kernels avx2_kernels = kernels_with(blur_5x5_avx2, sum_of_cubes_avx2);

}  // namespace vml::butteraugli
