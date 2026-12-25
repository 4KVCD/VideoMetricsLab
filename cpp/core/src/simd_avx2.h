// The operations of simd_sse2.h for CPUs with AVX2 and FMA.
#pragma once

#include <immintrin.h>

#include <cstddef>

#include "simd_inline.h"

namespace vml::simd {
namespace {

using Floats = __m256;
using Doubles = __m256d;
constexpr std::size_t kLanes = 8;

constexpr bool kWeightsInRegisters = false;

VML_FORCE_INLINE Floats set(float value) { return _mm256_set1_ps(value); }
VML_FORCE_INLINE Doubles set(double value) { return _mm256_set1_pd(value); }
VML_FORCE_INLINE Floats load(const float* from) { return _mm256_load_ps(from); }
VML_FORCE_INLINE void store(float* to, Floats v) { _mm256_store_ps(to, v); }
VML_FORCE_INLINE Floats load_anywhere(const float* from) { return _mm256_loadu_ps(from); }
VML_FORCE_INLINE void store_anywhere(float* to, Floats v) { _mm256_storeu_ps(to, v); }

VML_FORCE_INLINE Floats add(Floats a, Floats b) { return _mm256_add_ps(a, b); }
VML_FORCE_INLINE Doubles add(Doubles a, Doubles b) { return _mm256_add_pd(a, b); }
VML_FORCE_INLINE Floats subtract(Floats a, Floats b) { return _mm256_sub_ps(a, b); }
VML_FORCE_INLINE Doubles subtract(Doubles a, Doubles b) { return _mm256_sub_pd(a, b); }
VML_FORCE_INLINE Floats multiply(Floats a, Floats b) { return _mm256_mul_ps(a, b); }
VML_FORCE_INLINE Doubles multiply(Doubles a, Doubles b) { return _mm256_mul_pd(a, b); }
VML_FORCE_INLINE Floats divide(Floats a, Floats b) { return _mm256_div_ps(a, b); }
VML_FORCE_INLINE Doubles divide(Doubles a, Doubles b) { return _mm256_div_pd(a, b); }
VML_FORCE_INLINE Floats smaller(Floats a, Floats b) { return _mm256_min_ps(a, b); }
VML_FORCE_INLINE Doubles smaller(Doubles a, Doubles b) { return _mm256_min_pd(a, b); }
VML_FORCE_INLINE Floats larger(Floats a, Floats b) { return _mm256_max_ps(a, b); }
VML_FORCE_INLINE Doubles larger(Doubles a, Doubles b) { return _mm256_max_pd(a, b); }
VML_FORCE_INLINE Floats square_root(Floats v) { return _mm256_sqrt_ps(v); }

VML_FORCE_INLINE float multiply_add(float a, float b, float c) {
    return _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(a), _mm_set_ss(b), _mm_set_ss(c)));
}
VML_FORCE_INLINE Floats multiply_add(Floats a, Floats b, Floats c) { return _mm256_fmadd_ps(a, b, c); }
VML_FORCE_INLINE Floats compiled_multiply_add(Floats a, Floats b, Floats c) { return _mm256_fmadd_ps(a, b, c); }
VML_FORCE_INLINE Doubles compiled_multiply_add(Doubles a, Doubles b, Doubles c) { return _mm256_fmadd_pd(a, b, c); }

VML_FORCE_INLINE Floats magnitude(Floats v) { return _mm256_andnot_ps(set(-0.0f), v); }
VML_FORCE_INLINE Doubles magnitude(Doubles v) { return _mm256_andnot_pd(set(-0.0), v); }
VML_FORCE_INLINE Floats turned(Floats v, Floats by) { return _mm256_xor_ps(v, _mm256_and_ps(by, set(-0.0f))); }
VML_FORCE_INLINE Doubles turned(Doubles v, Doubles by) { return _mm256_xor_pd(v, _mm256_and_pd(by, set(-0.0))); }

VML_FORCE_INLINE Doubles low_doubles(Floats v) { return _mm256_cvtps_pd(_mm256_castps256_ps128(v)); }
VML_FORCE_INLINE Doubles high_doubles(Floats v) { return _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1)); }
VML_FORCE_INLINE Floats to_floats(Doubles low, Doubles high) {
    return _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(low)), _mm256_cvtpd_ps(high), 1);
}

struct Parts {
    Floats mantissa, exponent;
};
VML_FORCE_INLINE Parts parts_of(Floats v, int least_bits) {
    const __m256i bits = _mm256_castps_si256(v);
    const __m256i exponent = _mm256_srai_epi32(_mm256_sub_epi32(bits, _mm256_set1_epi32(least_bits)), 23);
    return {_mm256_castsi256_ps(_mm256_sub_epi32(bits, _mm256_slli_epi32(exponent, 23))),
            _mm256_cvtepi32_ps(exponent)};
}

}  // namespace
}  // namespace vml::simd
