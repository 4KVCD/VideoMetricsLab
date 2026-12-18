// Highway SIMD kernels for SSIMULACRA2 (ssimulacra2.cpp), implemented in
// ssimulacra2_kernels.cpp with runtime ISA dispatch matching libjxl.
//
// Each kernel executes libjxl 0.12's operations in the same order with matching FMA usage
// so outputs are bit-identical on the same CPU. Rows must be 64-byte aligned and padded to
// a multiple of 16 floats.
#pragma once

#include <cstddef>

namespace vml::ssimulacra2_kernels {

// Returns whether the dispatched target uses native FMA (AVX2/AVX-512/NEON do; SSE does not),
// so the color conversion step (JxlLinearRgb::make) can match libjxl's rounding.
bool fused_multiply_add();

// Converts linear sRGB to positive XYB (libjxl's LinearRGBRowToXYB + MakePositiveXYB).
// `opsin` holds the intensity-scaled 3x3 absorbance matrix (row-major), followed by the
// bias and -cbrt(bias).
void positive_xyb_row(const float* red, const float* green, const float* blue, const float* opsin, float* x,
                      float* y, float* b, std::size_t count);

// Element-wise product: out[i] = a[i] * b[i].
void multiply_row(const float* a, const float* b, float* out, std::size_t count);

// Horizontal recursive Gaussian blur (sigma = 1.5, libjxl's FastGaussian1D).
void blur_row(const float* in, float* out, std::size_t width);

// Blurs two same-width rows simultaneously on 256-bit+ SIMD targets (sequential fallback otherwise).
void blur_rows2(const float* in_a, float* out_a, const float* in_b, float* out_b, std::size_t width);

// Runs `steps` rows of libjxl's vertical recursive Gaussian (VerticalBlock) over `count`
// columns. Step k reads horizontally blurred row +4 (`bottoms[k]`, zero row past EOF) plus
// row -6 (`tops[k]`, null before output row 6). `state` holds 6 rows (previous two outputs
// for each of the 3 filters) updated in place. `outs[k]` is null during warm-up steps.
void blur_column_steps(const float* const* tops, const float* const* bottoms, float* state, float* const* outs,
                       std::size_t steps, std::size_t count);

// Accumulates libjxl's SSIMMap for one channel row (means m1/m2, blurred products
// s11/s22/s12, constant c2) into sums[0..1] (mean, 4th-power) in pixel order.
// Both add_ssim_row and add_edge_row read full vectors up to 7 floats past `width`.
void add_ssim_row(const float* m1, const float* m2, const float* s11, const float* s22, const float* s12,
                  std::size_t width, float c2, double* sums);

// Accumulates libjxl's EdgeDiffMap for one channel row into sums[0..3]
// (artifacts, artifacts^4, detail lost, detail lost^4) in pixel order.
void add_edge_row(const float* img1, const float* mu1, const float* img2, const float* mu2, std::size_t width,
                  double* sums);

}  // namespace vml::ssimulacra2_kernels
