// Butteraugli's kernels for 64-bit Arm CPUs, Apple's among them (butteraugli_kernels.h).
#include "simd_neon.h"
#include "butteraugli_simd.h"

namespace vml::butteraugli {
namespace {

void blur_5x5(const float* const rows[5], const float weights[3], std::size_t width, float* out) {
    blur_5x5_with(rows, weights, width, out, [](float a, float b, float c) { return a * b + c; });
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

constinit const Kernels neon_kernels = kernels_with(blur_5x5, sum_of_cubes);

}  // namespace vml::butteraugli
