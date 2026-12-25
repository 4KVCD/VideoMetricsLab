// The operations of simd_sse2.h for 64-bit Arm CPUs, Apple's among them.
#pragma once

#include <arm_neon.h>

#include <cstddef>

#include "simd_inline.h"

namespace vml::simd {
namespace {

using Floats = float32x4_t;
using Doubles = float64x2_t;
constexpr std::size_t kLanes = 4;

constexpr bool kWeightsInRegisters = true;

VML_FORCE_INLINE Floats set(float value) { return vdupq_n_f32(value); }
VML_FORCE_INLINE Doubles set(double value) { return vdupq_n_f64(value); }
VML_FORCE_INLINE Floats load(const float* from) { return vld1q_f32(from); }
VML_FORCE_INLINE void store(float* to, Floats v) { vst1q_f32(to, v); }
VML_FORCE_INLINE Floats load_anywhere(const float* from) { return vld1q_f32(from); }
VML_FORCE_INLINE void store_anywhere(float* to, Floats v) { vst1q_f32(to, v); }

VML_FORCE_INLINE Floats add(Floats a, Floats b) { return vaddq_f32(a, b); }
VML_FORCE_INLINE Doubles add(Doubles a, Doubles b) { return vaddq_f64(a, b); }
VML_FORCE_INLINE Floats subtract(Floats a, Floats b) { return vsubq_f32(a, b); }
VML_FORCE_INLINE Doubles subtract(Doubles a, Doubles b) { return vsubq_f64(a, b); }
VML_FORCE_INLINE Floats multiply(Floats a, Floats b) { return vmulq_f32(a, b); }
VML_FORCE_INLINE Doubles multiply(Doubles a, Doubles b) { return vmulq_f64(a, b); }
VML_FORCE_INLINE Floats divide(Floats a, Floats b) { return vdivq_f32(a, b); }
VML_FORCE_INLINE Doubles divide(Doubles a, Doubles b) { return vdivq_f64(a, b); }
VML_FORCE_INLINE Floats smaller(Floats a, Floats b) { return vminnmq_f32(a, b); }
VML_FORCE_INLINE Doubles smaller(Doubles a, Doubles b) { return vminnmq_f64(a, b); }
VML_FORCE_INLINE Floats larger(Floats a, Floats b) { return vmaxnmq_f32(a, b); }
VML_FORCE_INLINE Doubles larger(Doubles a, Doubles b) { return vmaxnmq_f64(a, b); }
VML_FORCE_INLINE Floats square_root(Floats v) { return vsqrtq_f32(v); }

VML_FORCE_INLINE float multiply_add(float a, float b, float c) { return __builtin_fmaf(a, b, c); }
VML_FORCE_INLINE Floats multiply_add(Floats a, Floats b, Floats c) { return vfmaq_f32(c, a, b); }
// libjxl's builds for Arm do not fuse where it leaves the rounding to the compiler.
VML_FORCE_INLINE Floats compiled_multiply_add(Floats a, Floats b, Floats c) { return add(multiply(a, b), c); }
VML_FORCE_INLINE Doubles compiled_multiply_add(Doubles a, Doubles b, Doubles c) { return add(multiply(a, b), c); }

VML_FORCE_INLINE Floats magnitude(Floats v) { return vabsq_f32(v); }
VML_FORCE_INLINE Doubles magnitude(Doubles v) { return vabsq_f64(v); }
VML_FORCE_INLINE Floats turned(Floats v, Floats by) {
    const uint32x4_t sign = vandq_u32(vreinterpretq_u32_f32(by), vdupq_n_u32(0x80000000));
    return vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(v), sign));
}
VML_FORCE_INLINE Doubles turned(Doubles v, Doubles by) {
    const uint64x2_t sign = vandq_u64(vreinterpretq_u64_f64(by), vdupq_n_u64(0x8000000000000000));
    return vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(v), sign));
}

VML_FORCE_INLINE Doubles low_doubles(Floats v) { return vcvt_f64_f32(vget_low_f32(v)); }
VML_FORCE_INLINE Doubles high_doubles(Floats v) { return vcvt_high_f64_f32(v); }
VML_FORCE_INLINE Floats to_floats(Doubles low, Doubles high) { return vcvt_high_f32_f64(vcvt_f32_f64(low), high); }

struct Parts {
    Floats mantissa, exponent;
};
VML_FORCE_INLINE Parts parts_of(Floats v, int least_bits) {
    const int32x4_t bits = vreinterpretq_s32_f32(v);
    const int32x4_t exponent = vshrq_n_s32(vsubq_s32(bits, vdupq_n_s32(least_bits)), 23);
    return {vreinterpretq_f32_s32(vsubq_s32(bits, vshlq_n_s32(exponent, 23))), vcvtq_f32_s32(exponent)};
}

// ---- Of vectors of four floats only (ssimulacra2_simd4.h) ----

VML_FORCE_INLINE Doubles load_anywhere(const double* from) { return vld1q_f64(from); }
VML_FORCE_INLINE void store_anywhere(double* to, Doubles v) { vst1q_f64(to, v); }

VML_FORCE_INLINE Floats subtract_product(Floats a, Floats b, Floats c) { return vfmsq_f32(c, a, b); }
VML_FORCE_INLINE Doubles negated(Doubles v) { return vnegq_f64(v); }
VML_FORCE_INLINE Doubles at_least_zero(Doubles v) { return vbslq_f64(vcltzq_f64(v), set(0.0), v); }
VML_FORCE_INLINE Floats zero_if_negative(Floats v) {
    const int32x4_t bits = vreinterpretq_s32_f32(v);
    return vreinterpretq_f32_s32(vbicq_s32(bits, vshrq_n_s32(bits, 31)));
}

VML_FORCE_INLINE Floats even_places(Floats first, Floats second) { return vuzp1q_f32(first, second); }
VML_FORCE_INLINE Floats odd_places(Floats first, Floats second) { return vuzp2q_f32(first, second); }
VML_FORCE_INLINE Doubles first_lanes(Doubles a, Doubles b) { return vzip1q_f64(a, b); }
VML_FORCE_INLINE Doubles second_lanes(Doubles a, Doubles b) { return vzip2q_f64(a, b); }

}  // namespace
}  // namespace vml::simd
