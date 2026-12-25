// The operations of simd_sse2.h for CPUs with AVX-512 F, DQ, BW, CD and VL.
#pragma once

#include <immintrin.h>

#include <cstddef>

#include "simd_inline.h"

namespace vml::simd {
namespace {

using Floats = __m512;
using Doubles = __m512d;
constexpr std::size_t kLanes = 16;

constexpr bool kWeightsInRegisters = false;

VML_FORCE_INLINE Floats set(float value) { return _mm512_set1_ps(value); }
VML_FORCE_INLINE Doubles set(double value) { return _mm512_set1_pd(value); }
VML_FORCE_INLINE Floats load(const float* from) { return _mm512_load_ps(from); }
VML_FORCE_INLINE void store(float* to, Floats v) { _mm512_store_ps(to, v); }
VML_FORCE_INLINE Floats load_anywhere(const float* from) { return _mm512_loadu_ps(from); }
VML_FORCE_INLINE void store_anywhere(float* to, Floats v) { _mm512_storeu_ps(to, v); }

VML_FORCE_INLINE Floats add(Floats a, Floats b) { return _mm512_add_ps(a, b); }
VML_FORCE_INLINE Doubles add(Doubles a, Doubles b) { return _mm512_add_pd(a, b); }
VML_FORCE_INLINE Floats subtract(Floats a, Floats b) { return _mm512_sub_ps(a, b); }
VML_FORCE_INLINE Doubles subtract(Doubles a, Doubles b) { return _mm512_sub_pd(a, b); }
VML_FORCE_INLINE Floats multiply(Floats a, Floats b) { return _mm512_mul_ps(a, b); }
VML_FORCE_INLINE Doubles multiply(Doubles a, Doubles b) { return _mm512_mul_pd(a, b); }
VML_FORCE_INLINE Floats divide(Floats a, Floats b) { return _mm512_div_ps(a, b); }
VML_FORCE_INLINE Doubles divide(Doubles a, Doubles b) { return _mm512_div_pd(a, b); }
VML_FORCE_INLINE Floats smaller(Floats a, Floats b) { return _mm512_min_ps(a, b); }
VML_FORCE_INLINE Doubles smaller(Doubles a, Doubles b) { return _mm512_min_pd(a, b); }
VML_FORCE_INLINE Floats larger(Floats a, Floats b) { return _mm512_max_ps(a, b); }
VML_FORCE_INLINE Doubles larger(Doubles a, Doubles b) { return _mm512_max_pd(a, b); }
VML_FORCE_INLINE Floats square_root(Floats v) { return _mm512_sqrt_ps(v); }

VML_FORCE_INLINE float multiply_add(float a, float b, float c) {
    return _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(a), _mm_set_ss(b), _mm_set_ss(c)));
}
VML_FORCE_INLINE Floats multiply_add(Floats a, Floats b, Floats c) { return _mm512_fmadd_ps(a, b, c); }
VML_FORCE_INLINE Floats compiled_multiply_add(Floats a, Floats b, Floats c) { return _mm512_fmadd_ps(a, b, c); }
VML_FORCE_INLINE Doubles compiled_multiply_add(Doubles a, Doubles b, Doubles c) { return _mm512_fmadd_pd(a, b, c); }

VML_FORCE_INLINE Floats magnitude(Floats v) { return _mm512_andnot_ps(set(-0.0f), v); }
VML_FORCE_INLINE Doubles magnitude(Doubles v) { return _mm512_andnot_pd(set(-0.0), v); }
VML_FORCE_INLINE Floats turned(Floats v, Floats by) { return _mm512_xor_ps(v, _mm512_and_ps(by, set(-0.0f))); }
VML_FORCE_INLINE Doubles turned(Doubles v, Doubles by) { return _mm512_xor_pd(v, _mm512_and_pd(by, set(-0.0))); }

VML_FORCE_INLINE Doubles low_doubles(Floats v) { return _mm512_cvtps_pd(_mm512_castps512_ps256(v)); }
VML_FORCE_INLINE Doubles high_doubles(Floats v) { return _mm512_cvtps_pd(_mm512_extractf32x8_ps(v, 1)); }
VML_FORCE_INLINE Floats to_floats(Doubles low, Doubles high) {
    return _mm512_insertf32x8(_mm512_castps256_ps512(_mm512_cvtpd_ps(low)), _mm512_cvtpd_ps(high), 1);
}

struct Parts {
    Floats mantissa, exponent;
};
VML_FORCE_INLINE Parts parts_of(Floats v, int least_bits) {
    const __m512i bits = _mm512_castps_si512(v);
    const __m512i exponent = _mm512_srai_epi32(_mm512_sub_epi32(bits, _mm512_set1_epi32(least_bits)), 23);
    return {_mm512_castsi512_ps(_mm512_sub_epi32(bits, _mm512_slli_epi32(exponent, 23))),
            _mm512_cvtepi32_ps(exponent)};
}

}  // namespace
}  // namespace vml::simd
