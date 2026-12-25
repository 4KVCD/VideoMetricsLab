// The operations the engines' vector code is written in, for every x86-64 CPU. simd_avx2.h, simd_avx512.h and
// simd_neon.h have the same ones by the same names: butteraugli_simd.h and ssimulacra2_simd4.h hold the algorithms, and
// each instruction set's file includes its operations first. All of it has internal linkage: a file has its own copy,
// compiled for its CPU.
#pragma once

#include <emmintrin.h>

#include <cstddef>

#include "simd_inline.h"

namespace vml::simd {
namespace {

using Floats = __m128;
using Doubles = __m128d;  // half as many
constexpr std::size_t kLanes = 4;

// Whether a loop's weights are best kept in registers. x86 multiplies by them from memory.
constexpr bool kWeightsInRegisters = false;

VML_FORCE_INLINE Floats set(float value) { return _mm_set1_ps(value); }
VML_FORCE_INLINE Doubles set(double value) { return _mm_set1_pd(value); }
// Aligned load/store (address must be a multiple of sizeof(Floats)).
VML_FORCE_INLINE Floats load(const float* from) { return _mm_load_ps(from); }
VML_FORCE_INLINE void store(float* to, Floats v) { _mm_store_ps(to, v); }
VML_FORCE_INLINE Floats load_anywhere(const float* from) { return _mm_loadu_ps(from); }
VML_FORCE_INLINE void store_anywhere(float* to, Floats v) { _mm_storeu_ps(to, v); }

VML_FORCE_INLINE Floats add(Floats a, Floats b) { return _mm_add_ps(a, b); }
VML_FORCE_INLINE Doubles add(Doubles a, Doubles b) { return _mm_add_pd(a, b); }
VML_FORCE_INLINE Floats subtract(Floats a, Floats b) { return _mm_sub_ps(a, b); }
VML_FORCE_INLINE Doubles subtract(Doubles a, Doubles b) { return _mm_sub_pd(a, b); }
VML_FORCE_INLINE Floats multiply(Floats a, Floats b) { return _mm_mul_ps(a, b); }
VML_FORCE_INLINE Doubles multiply(Doubles a, Doubles b) { return _mm_mul_pd(a, b); }
VML_FORCE_INLINE Floats divide(Floats a, Floats b) { return _mm_div_ps(a, b); }
VML_FORCE_INLINE Doubles divide(Doubles a, Doubles b) { return _mm_div_pd(a, b); }
VML_FORCE_INLINE Floats smaller(Floats a, Floats b) { return _mm_min_ps(a, b); }
VML_FORCE_INLINE Doubles smaller(Doubles a, Doubles b) { return _mm_min_pd(a, b); }
VML_FORCE_INLINE Floats larger(Floats a, Floats b) { return _mm_max_ps(a, b); }
VML_FORCE_INLINE Doubles larger(Doubles a, Doubles b) { return _mm_max_pd(a, b); }
VML_FORCE_INLINE Floats square_root(Floats v) { return _mm_sqrt_ps(v); }

// a * b + c as libjxl's vector code rounds it: once where the CPU has a fused multiply-add, which SSE2 has not.
VML_FORCE_INLINE float multiply_add(float a, float b, float c) { return a * b + c; }
VML_FORCE_INLINE Floats multiply_add(Floats a, Floats b, Floats c) { return add(multiply(a, b), c); }
// a * b + c where libjxl leaves the rounding to the compiler: its builds for x86 fuse where the CPU can.
VML_FORCE_INLINE Floats compiled_multiply_add(Floats a, Floats b, Floats c) { return add(multiply(a, b), c); }
VML_FORCE_INLINE Doubles compiled_multiply_add(Doubles a, Doubles b, Doubles c) { return add(multiply(a, b), c); }

// The value without its sign.
VML_FORCE_INLINE Floats magnitude(Floats v) { return _mm_andnot_ps(set(-0.0f), v); }
VML_FORCE_INLINE Doubles magnitude(Doubles v) { return _mm_andnot_pd(set(-0.0), v); }
// v, or -v where `by` is negative.
VML_FORCE_INLINE Floats turned(Floats v, Floats by) { return _mm_xor_ps(v, _mm_and_ps(by, set(-0.0f))); }
VML_FORCE_INLINE Doubles turned(Doubles v, Doubles by) { return _mm_xor_pd(v, _mm_and_pd(by, set(-0.0))); }

// The first and the second half of a vector's lanes as doubles, and both halves together again.
VML_FORCE_INLINE Doubles low_doubles(Floats v) { return _mm_cvtps_pd(v); }
VML_FORCE_INLINE Doubles high_doubles(Floats v) { return _mm_cvtps_pd(_mm_movehl_ps(v, v)); }
VML_FORCE_INLINE Floats to_floats(Doubles low, Doubles high) {
    return _mm_movelh_ps(_mm_cvtpd_ps(low), _mm_cvtpd_ps(high));
}

// v > 0 as mantissa * 2^exponent.
struct Parts {
    Floats mantissa, exponent;
};
// With mantissas from the float whose bits are `least_bits` to twice that.
VML_FORCE_INLINE Parts parts_of(Floats v, int least_bits) {
    const __m128i bits = _mm_castps_si128(v);
    const __m128i exponent = _mm_srai_epi32(_mm_sub_epi32(bits, _mm_set1_epi32(least_bits)), 23);
    return {_mm_castsi128_ps(_mm_sub_epi32(bits, _mm_slli_epi32(exponent, 23))), _mm_cvtepi32_ps(exponent)};
}

// ---- Of vectors of four floats only (ssimulacra2_simd4.h) ----

VML_FORCE_INLINE Doubles load_anywhere(const double* from) { return _mm_loadu_pd(from); }
VML_FORCE_INLINE void store_anywhere(double* to, Doubles v) { _mm_storeu_pd(to, v); }

// c - a * b, rounded as multiply_add.
VML_FORCE_INLINE Floats subtract_product(Floats a, Floats b, Floats c) { return subtract(c, multiply(a, b)); }
VML_FORCE_INLINE Doubles negated(Doubles v) { return _mm_xor_pd(v, set(-0.0)); }
// std::max(v, 0.0), which keeps NaN and -0: maxpd gives its second value where either is NaN or both are zero.
VML_FORCE_INLINE Doubles at_least_zero(Doubles v) { return _mm_max_pd(_mm_setzero_pd(), v); }
// v, or 0 where its sign bit is set: -0 becomes 0.
VML_FORCE_INLINE Floats zero_if_negative(Floats v) {
    return _mm_andnot_ps(_mm_castsi128_ps(_mm_srai_epi32(_mm_castps_si128(v), 31)), v);
}

// Of the eight floats of `first` and `second`, the ones with an even place and the ones with an odd place.
VML_FORCE_INLINE Floats even_places(Floats first, Floats second) { return _mm_shuffle_ps(first, second, 0x88); }
VML_FORCE_INLINE Floats odd_places(Floats first, Floats second) { return _mm_shuffle_ps(first, second, 0xDD); }
// The first lanes of a and b, and the second ones.
VML_FORCE_INLINE Doubles first_lanes(Doubles a, Doubles b) { return _mm_unpacklo_pd(a, b); }
VML_FORCE_INLINE Doubles second_lanes(Doubles a, Doubles b) { return _mm_unpackhi_pd(a, b); }

}  // namespace
}  // namespace vml::simd
