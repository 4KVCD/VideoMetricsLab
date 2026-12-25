// The vector code of Butteraugli (butteraugli_stages.cpp), written once for each instruction set: butteraugli_sse2.cpp,
// butteraugli_avx2.cpp, butteraugli_avx512.cpp and butteraugli_neon.cpp.
//
// Ported from libjxl 0.12 (butteraugli.cc, enc_convolve_separable5.cc, convolve-inl.h, fast_math-inl.h,
// rational_polynomial-inl.h; BSD license, docs/THIRD_PARTY.md). Every kernel gives what libjxl's code gives on the same
// CPU to the last bit: its additions and multiplications in its order, with multiply-adds fused where its build for
// that CPU fuses them. Where a kernel takes a shorter way, its comment says why the result is the same.
//
// The files of an instruction set are compiled for it as a whole. They must not use inline functions that other files
// use too (the standard library's or this app's, butteraugli_image.h's among them): the linker keeps one copy, which
// older CPUs then could not run.
#pragma once

#include <cstddef>

#include "simd_level.h"

namespace vml::butteraugli {

// Each kernel makes `width` pixels of a row (at least 8). Unless its comment says otherwise, rows are 64-byte aligned
// and padded: kernels read and write whole vectors, up to 15 floats past the last pixel.
struct Kernels {
    // libjxl's Separable5: a 5x5 blur of the middle one of five rows, mirrored at both ends. `weights` are those at
    // distance 0, 1 and 2.
    void (*blur_5x5)(const float* const rows[5], const float weights[3], std::size_t width, float* out);

    // libjxl's OpsinDynamicsImage: linear RGB, and the same blurred, to XYB.
    void (*opsin)(const float* const rgb[3], const float* const blurred[3], float intensity_target, std::size_t width,
                  float* const xyb[3]);

    // The Gaussian blurs of radius 16, 7, 6 and 3 away from the picture's borders: out[x] is the sum of the
    // 2 * radius + 1 taps first[x], first[x + step], ..., with `weights` for the first ones up to the middle one. A
    // `step` of 1 blurs along a row, a row stride down the columns.
    struct Blur {
        // Nothing need be aligned or padded: exactly `width` pixels are written, and `width` may be less than 8.
        void (*row)(const float* first, std::ptrdiff_t step, const float* weights, std::size_t width, float* out);
        // Two rows down the columns, the second's first taps one `step` on. All their taps but two are the same: each
        // is loaded once.
        void (*two_rows)(const float* first, std::ptrdiff_t step, const float* weights, std::size_t width, float* out0,
                         float* out1);
    };
    Blur blur_16, blur_7, blur_6, blur_3;

    // A row of the vertical blur near the picture's top or bottom: the sum of `count` rows by their weights, by
    // `scale`.
    void (*weighted_rows)(const float* const* rows, const float* weights, std::size_t count, float scale,
                          std::size_t width, float* out);

    // SeparateLFAndMF: mf = xyb - lf, then lf (the blurred xyb) to the "vals" space, in place.
    void (*split_low)(const float* const xyb[3], float* const lf[3], float* const mf[3], std::size_t width);

    // SeparateMFAndHF for X and Y: hf = raw - blurred, mf = blurred with its small values reshaped; then SuppressXByY.
    void (*split_medium)(const float* const raw[2], const float* const blurred[2], float* const mf[2],
                         float* const hf[2], std::size_t width);

    // SeparateHFAndUHF for X and Y, and the masking's input made of both (CombineChannelsForMasking, DiffPrecompute).
    // `masking` may be one of the `blurred` rows.
    void (*split_high)(const float* const raw[2], const float* const blurred[2], float* const hf[2],
                       float* const uhf[2], float* masking, std::size_t width);

    // MaltaDiffMapT's difference of each pixel of the source (`row0`) and the test picture (`row1`).
    void (*malta_differences)(const float* row0, const float* row1, float norm1, float weight_0gt1, float weight_0lt1,
                              std::size_t width, float* out);

    // Adds to `sums` MaltaUnit of each pixel: the squared sums of 16 lines through it, up to 4 pixels long each way.
    // `differences` need not be aligned; its rows are `stride` floats apart.
    using Malta = void (*)(const float* differences, std::ptrdiff_t stride, std::size_t width, float* sums);
    Malta add_malta, add_malta_lf;

    // L2Diff and SetL2Diff: (row0 - row1)^2 * weight, added to `sums` or set.
    using SquaredDifference = void (*)(const float* row0, const float* row1, float weight, std::size_t width,
                                       float* sums);
    SquaredDifference add_squared_difference, set_squared_difference;

    // L2DiffAsymmetric, with libjxl's weights already multiplied by 0.8.
    void (*add_asymmetric_difference)(const float* row0, const float* row1, float weight_0gt1, float weight_0lt1,
                                      std::size_t width, float* sums);

    // Adds what the difference of the two pictures' blurred masking adds to Y.
    void (*add_masking_difference)(const float* blurred0, const float* blurred1, std::size_t width, float* sums);

    // FuzzyErosion: of each pixel and its eight neighbours 3 pixels away, the three smallest values, weighted. Reads
    // 3 floats before and after the rows; infinity stands for a neighbour outside the picture. Not aligned.
    void (*fuzzy_erosion)(const float* above, const float* row, const float* below, std::size_t width, float* out);

    // CombineChannelsToDiffmap. `out` is neither aligned nor padded: exactly `width` pixels are written.
    void (*combine)(const float* mask, const float* const dc[3], const float* const ac[3], float x_multiplier,
                    std::size_t width, float* out);

    // vml::sum_of_cubes.
    double (*sum_of_cubes)(const float* values, std::size_t count);
};

// |value|^3 as the C library's pow gives it (butteraugli_stages.cpp).
double cube_by_pow(float value);

#if defined(_M_X64) || defined(__x86_64__)
extern const Kernels sse2_kernels;
extern const Kernels avx2_kernels;
extern const Kernels avx512_kernels;

double sum_of_cubes_avx2(const float* values, std::size_t count);  // the AVX-512 table's too

// The AVX-512 table's 5x5 blur too: libjxl's blur rounds the last pixels of a row (width % 8 of them) in another way,
// so one with vectors of 16 would change scores.
void blur_5x5_avx2(const float* const rows[5], const float weights[3], std::size_t width, float* out);
#else
extern const Kernels neon_kernels;
#endif

// The kernels for a CPU of `level` (butteraugli_stages.cpp).
const Kernels& kernels_for(SimdLevel level);

}  // namespace vml::butteraugli
