// The vector code of SSIMULACRA2 (ssimulacra2.cpp), written once for each instruction set: ssimulacra2_sse2.cpp,
// ssimulacra2_avx2.cpp and ssimulacra2_neon.cpp.
//
// Ported from libjxl 0.12 (lib/jxl/enc_xyb.cc, lib/jxl/base/fast_math-inl.h, tools/gauss_blur.cc,
// tools/ssimulacra2.cc; BSD license, docs/THIRD_PARTY.md). Every kernel makes libjxl's operations in libjxl's order,
// with multiply-adds fused where libjxl's code for the same CPU fuses them, so that the scores are the same to the last
// bit. Rows must be 64-byte aligned and padded to a multiple of 16 floats.
//
// The files of an instruction set are compiled for it as a whole. They must not use inline functions that other files
// use too (the standard library's or this app's): the linker keeps one copy, which older CPUs then could not run.
#pragma once

#include <cstddef>

#include "simd_level.h"

namespace vml::ssimulacra2_kernels {

// A row of one channel for libjxl's EdgeDiffMap: both pictures and their means. Adds to sums[0..3]: artifacts,
// artifacts^4, detail lost, detail lost^4.
struct EdgeRow {
    const float* image1;
    const float* mean1;
    const float* image2;
    const float* mean2;
    double* sums;
};

// A row of one channel for libjxl's SSIMMap: the means and the blurred products. Adds to sums[0..1]: 1 - SSIM and its
// 4th power.
struct SsimRow {
    const float* mean1;
    const float* mean2;
    const float* square1;
    const float* square2;
    const float* product;
    double* sums;
};

// The most rows Kernels::blur_rows takes at once.
constexpr std::size_t kBlurRows = 8;

struct Kernels {
    // Converts linear sRGB to positive XYB (libjxl's LinearRGBRowToXYB + MakePositiveXYB).
    // `opsin` holds the intensity-scaled 3x3 absorbance matrix (row-major), followed by the
    // bias and -cbrt(bias).
    void (*positive_xyb_row)(const float* red, const float* green, const float* blue, const float* opsin, float* x,
                             float* y, float* b, std::size_t count);

    // Element-wise product: out[i] = a[i] * b[i].
    void (*multiply_row)(const float* a, const float* b, float* out, std::size_t count);

    // Horizontal recursive Gaussian blur (sigma = 1.5, libjxl's FastGaussian1D) of 1 to kBlurRows rows of the same
    // width, from in[i] to out[i]. A full set takes the least time per row.
    void (*blur_rows)(const float* const* in, float* const* out, std::size_t rows, std::size_t width);

    // Runs `steps` rows of libjxl's vertical recursive Gaussian (VerticalBlock) over `count`
    // columns, a multiple of 16. Step k reads horizontally blurred row +4 (`bottoms[k]`, zero row past EOF) plus
    // row -6 (`tops[k]`, null before output row 6). `state` holds 6 rows (previous two outputs
    // for each of the 3 filters) updated in place. `outs[k]` is null during warm-up steps, and may be
    // the row `tops[k]`.
    void (*blur_column_steps)(const float* const* tops, const float* const* bottoms, float* state,
                              float* const* outs, std::size_t steps, std::size_t count);

    // Averages 2x2 pixels (libjxl's Downsample(in, 2, 2)) of two rows into one of (in_width + 1) / 2, the sum made in
    // libjxl's order. An odd width's last pixel counts twice.
    void (*halve_rows)(const float* upper, const float* lower, std::size_t in_width, float* out);

    // The sums of libjxl's maps over a row, in pixel order. Both read whole vectors, up to 3 floats past `width`.
    void (*add_edge_row)(const EdgeRow& row, std::size_t width);
    void (*add_ssim_row)(const SsimRow& row, std::size_t width, float c2);
};

#if defined(_M_X64) || defined(__x86_64__)
// The blurs' weights (ssimulacra2_kernel_parts.h), each in every lane. Defined in another file (ssimulacra2.cpp), so that
// the compiler reads each one from memory where it is used, which the CPU does along with the multiplication. Weights it
// knows it would keep in registers, and spill the filters' outputs, which the next step waits for.
struct BlurWeights {
    using Lanes = float[8];
    // Along rows. [filter][i]: what an input adds to the output i places on, and what the last output and the one
    // before it add to the next output i.
    alignas(32) Lanes row_input[3][4];
    alignas(32) Lanes row_previous[3][4];
    alignas(32) Lanes row_before_previous[3][4];
    // Down columns. [vector][filter]: a new input's weight, and the last output's, negated. A copy for each of the two
    // vectors blurred side by side: of a weight used twice the compiler would keep one in a register.
    alignas(32) Lanes column_input[2][3];
    alignas(32) Lanes column_previous[2][3];
};
extern const BlurWeights blur_weights;

extern const Kernels sse2_kernels;
extern const Kernels avx2_kernels;
#else
extern const Kernels neon_kernels;
#endif

// The kernels for a CPU of `level` (ssimulacra2.cpp).
const Kernels& kernels_for(SimdLevel level);

}  // namespace vml::ssimulacra2_kernels
