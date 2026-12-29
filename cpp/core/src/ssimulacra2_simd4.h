// Shared 4-lane float SIMD implementation of SSIMULACRA2 kernels (ssimulacra2_kernels.h) for SSE2 and NEON.
// Each ISA file includes simd_sse2.h or simd_neon.h first and defines the ISA-specific helpers declared below.
// (AVX2 uses 8-row batching in ssimulacra2_avx2.cpp instead.)
#pragma once

#include <cstddef>

#include "ssimulacra2_kernel_parts.h"
#include "ssimulacra2_kernels.h"

namespace vml::ssimulacra2_kernels {
namespace {

using namespace simd;

// ---- What each file defines ----

// The first guess for 1 / cbrt(x), made of x's exponent; 0 for x = 0, against NaNs.
Floats inverse_cube_root_guess(Floats x);

// Kernels::blur_rows for one row, and Kernels::blur_column_steps: written for how many registers the CPU has and how it
// multiplies by one lane.
void blur_row(const float* in, float* out, std::size_t row_width);
void blur_column_steps(const float* const* tops, const float* const* bottoms, float* state, float* const* outs,
                       std::size_t steps, std::size_t count);

constexpr int kGuessExponentBias = 0x54800000;   // the float bits of 1.0, times 4/3
constexpr int kGuessExponentThird = 0x002AAAAA;  // 1/3 in the exponent's place

// ---- The conversion to XYB and the pictures' sizes ----

// libjxl's CubeRootAndAdd for x >= 0: three Newton iterations for 1 / cbrt(x), a last refinement, then x * r^2 + add.
VML_FORCE_INLINE Floats cube_root_and_add(Floats x, Floats to_add) {
    const Floats third = set(1.0f / 3);
    const Floats x_third = multiply(third, x);
    Floats r = inverse_cube_root_guess(x);
    for (int i = 0; i < 3; ++i) {
        const Floats r2 = multiply(r, r);
        r = subtract_product(x_third, multiply(r2, r2), multiply(set(4.0f / 3), r));
    }
    Floats r2 = multiply(r, r);
    r = multiply_add(third, subtract_product(x, multiply(r2, r2), r), r);
    r2 = multiply(r, r);
    return multiply_add(r2, x, to_add);
}

void positive_xyb_row(const float* red, const float* green, const float* blue, const float* opsin, float* x_out,
                      float* y_out, float* b_out, std::size_t count) {
    const Floats bias = set(opsin[9]);
    const Floats neg_cbrt_bias = set(opsin[10]);
    for (std::size_t i = 0; i < count; i += kLanes) {
        const Floats r = load(red + i);
        const Floats g = load(green + i);
        const Floats b = load(blue + i);
        // OpsinAbsorbance, then ZeroIfNegative and CubeRootAndAdd.
        const auto mixed = [&](const float* weights) {
            const Floats with_blue = multiply_add(set(weights[2]), b, bias);
            const Floats with_green = multiply_add(set(weights[1]), g, with_blue);
            const Floats sum = multiply_add(set(weights[0]), r, with_green);
            return cube_root_and_add(zero_if_negative(sum), neg_cbrt_bias);
        };
        const Floats mixed0 = mixed(opsin);
        const Floats mixed1 = mixed(opsin + 3);
        const Floats mixed2 = mixed(opsin + 6);
        // StoreXYB, then MakePositiveXYB, which libjxl compiles without fused multiply-adds.
        const Floats x = multiply(set(0.5f), subtract(mixed0, mixed1));
        const Floats y = multiply(set(0.5f), add(mixed0, mixed1));
        store(b_out + i, add(subtract(mixed2, y), set(0.55f)));
        store(x_out + i, add(multiply(x, set(14.0f)), set(0.42f)));
        store(y_out + i, add(y, set(0.01f)));
    }
}

void multiply_row(const float* a, const float* b, float* out, std::size_t count) {
    for (std::size_t i = 0; i < count; i += kLanes)
        store(out + i, multiply(load(a + i), load(b + i)));
}

void halve_rows(const float* upper, const float* lower, std::size_t in_width, float* out) {
    std::size_t x = 0;
    for (; 2 * x + 2 * kLanes <= in_width; x += kLanes) {
        // Of a row's 8 pixels, the ones with an even place, then the ones with an odd place.
        const auto add_row = [x](Floats sum, const float* row) {
            const Floats first = load_anywhere(row + 2 * x);
            const Floats second = load_anywhere(row + 2 * x + kLanes);
            return add(add(sum, even_places(first, second)), odd_places(first, second));
        };
        const Floats sum = add_row(add_row(set(0.0f), upper), lower);
        store_anywhere(out + x, multiply(sum, set(0.25f)));
    }
    halve_pixels(upper, lower, in_width, out, x);
}

void blur_rows(const float* const* in, float* const* out, std::size_t rows, std::size_t width) {
    for (std::size_t i = 0; i < rows; ++i)
        blur_row(in[i], out[i], width);
}

// ---- The maps ----

VML_FORCE_INLINE Doubles fourth_power(Doubles v) {
    const Doubles square = multiply(v, v);
    return multiply(square, square);
}

// Accumulate map totals sequentially per pixel to match libjxl's scalar float64 rounding order. Running the serial
// accumulation right after each pixel's terms hides its latency behind computing the next pixels' terms.

// Adds the terms of two pixels to `totals`, the sums of the terms and of their fourth powers: the first pixel's, then
// the second's unless the row ends with the first. `left`: how many pixels of the row are left from the first one on.
VML_FORCE_INLINE Doubles add_terms(Doubles totals, Doubles v, std::size_t left) {
    const Doubles term = at_least_zero(v);
    const Doubles power = fourth_power(term);
    totals = add(totals, first_lanes(term, power));
    if (left > 1)
        totals = add(totals, second_lanes(term, power));
    return totals;
}

// The sums of an SsimRow.
struct SsimSums {
    const SsimRow& row;
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(push)
#pragma warning(disable : 4324)  // The SIMD member needs padding after the row reference.
#endif
    Floats c2;
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(pop)
#endif
    Doubles totals;

    SsimSums(const SsimRow& of, float c2_value) : row(of), c2(set(c2_value)), totals(load_anywhere(of.sums)) {}

    // Adds the first `count` of the four pixels from x on.
    void add_pixels(std::size_t x, std::size_t count) {
        const Doubles one = set(1.0);
        const Floats mu1 = load_anywhere(row.mean1 + x);
        const Floats mu2 = load_anywhere(row.mean2 + x);
        const Floats mu11 = multiply(mu1, mu1);
        const Floats mu22 = multiply(mu2, mu2);
        const Floats mu12 = multiply(mu1, mu2);
        // As libjxl: squared as floats, subtracted from 1.0 as doubles.
        const Floats diff = subtract(mu1, mu2);
        const Floats square = multiply(diff, diff);
        const Floats num_m = to_floats(subtract(one, low_doubles(square)), subtract(one, high_doubles(square)));
        const Floats covariance = subtract(load_anywhere(row.product + x), mu12);
        const Floats num_s = add(multiply(set(2.0f), covariance), c2);
        const Floats variance1 = subtract(load_anywhere(row.square1 + x), mu11);
        const Floats variance2 = subtract(load_anywhere(row.square2 + x), mu22);
        const Floats denom_s = add(add(variance1, variance2), c2);
        const Floats similarity = divide(multiply(num_m, num_s), denom_s);
        totals = add_terms(totals, subtract(one, low_doubles(similarity)), count);
        if (count > 2)
            totals = add_terms(totals, subtract(one, high_doubles(similarity)), count - 2);
    }

    void save() const { store_anywhere(row.sums, totals); }
};

// The sums of an EdgeRow.
struct EdgeSums {
    const EdgeRow& row;
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(push)
#pragma warning(disable : 4324)  // The SIMD member needs padding after the row reference.
#endif
    Doubles artifacts, details_lost;
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(pop)
#endif

    explicit EdgeSums(const EdgeRow& of)
        : row(of), artifacts(load_anywhere(of.sums)), details_lost(load_anywhere(of.sums + 2)) {}

    // Adds the terms of two pixels, made from their edges in both pictures.
    void add_pair(std::size_t count, Doubles edge1, Doubles edge2) {
        const Doubles one = set(1.0);
        const Doubles d1 = subtract(divide(add(one, edge2), add(one, edge1)), one);
        artifacts = add_terms(artifacts, d1, count);
        details_lost = add_terms(details_lost, negated(d1), count);
    }

    // Adds the first `count` of the four pixels from x on.
    void add_pixels(std::size_t x, std::size_t count) {
        // As libjxl: the absolute difference as floats, the rest as doubles.
        const auto edge = [x](const float* image, const float* mean) {
            return magnitude(subtract(load_anywhere(image + x), load_anywhere(mean + x)));
        };
        const Floats edge1 = edge(row.image1, row.mean1);
        const Floats edge2 = edge(row.image2, row.mean2);
        add_pair(count, low_doubles(edge1), low_doubles(edge2));
        if (count > 2)
            add_pair(count - 2, high_doubles(edge1), high_doubles(edge2));
    }

    void save() const {
        store_anywhere(row.sums, artifacts);
        store_anywhere(row.sums + 2, details_lost);
    }
};

void add_edge_row(const EdgeRow& row, std::size_t width) { add_row(width, EdgeSums(row)); }
void add_ssim_row(const SsimRow& row, std::size_t width, float c2) { add_row(width, SsimSums(row, c2)); }

constexpr Kernels four_lane_kernels = {
    positive_xyb_row, multiply_row, blur_rows, blur_column_steps, halve_rows, add_edge_row, add_ssim_row,
};

}  // namespace
}  // namespace vml::ssimulacra2_kernels
