// Butteraugli's kernels for every x86-64 CPU (butteraugli_kernels.h).
#include "simd_sse2.h"
#include "butteraugli_simd.h"

namespace vml::butteraugli {
namespace {

void blur_5x5(const float* const rows[5], const float weights[3], std::size_t width, float* out) {
    blur_5x5_with(rows, weights, width, out, [](float a, float b, float c) { return a * b + c; });
}

// Without a fused multiply-add the rounding error of a cube is not at hand: pow it is.
double sum_of_cubes(const float* values, std::size_t count) {
    double sums[8] = {};
    const std::size_t whole = count / 8 * 8;
    for (std::size_t i = 0; i < whole; ++i)
        sums[i % 8] += cube_by_pow(values[i]);
    return join_block(sums, values, whole, count);
}

}  // namespace

constinit const Kernels sse2_kernels = kernels_with(blur_5x5, sum_of_cubes);

}  // namespace vml::butteraugli
