// What the SSIMULACRA2 kernels of all instruction sets share: the blur's constants and its scalar steps. All of it has
// internal linkage: each file has its own copy, compiled for its CPU (ssimulacra2_kernels.h).
#pragma once

#include <cstddef>

namespace vml::ssimulacra2_kernels {
namespace {

// libjxl's CreateRecursiveGaussian(1.5): three recursive filters (k = 1, 3, 5) of radius 5 whose outputs are added.
constexpr std::ptrdiff_t kRadius = 5;
constexpr int kFilters = 3;

// The horizontal pass makes four outputs at once, from their four inputs and the two outputs before them.
// kInput[filter][i]: what input i adds to outputs 0 to 3.
alignas(16) constexpr float kInput[kFilters][4][4] = {
    {{0x1.c4fa84p-5f, 0x1.aecee8p-4f, 0x1.287a74p-3f, 0x1.5c87fap-3f},
     {0.0f, 0x1.c4fa84p-5f, 0x1.aecee8p-4f, 0x1.287a74p-3f},
     {0.0f, 0.0f, 0x1.c4fa84p-5f, 0x1.aecee8p-4f},
     {0.0f, 0.0f, 0.0f, 0x1.c4fa84p-5f}},
    {{-0x1.e1fd7ap-5f, -0x1.1b4e84p-4f, -0x1.70352cp-6f, 0x1.5e2fb4p-5f},
     {0.0f, -0x1.e1fd7ap-5f, -0x1.1b4e84p-4f, -0x1.70352cp-6f},
     {0.0f, 0.0f, -0x1.e1fd7ap-5f, -0x1.1b4e84p-4f},
     {0.0f, 0.0f, 0.0f, -0x1.e1fd7ap-5f}},
    {{0x1.a8894ap-7f, 0x1.d44a64p-60f, -0x1.a8894ap-7f, -0x1.d44a64p-59f},
     {0.0f, 0x1.a8894ap-7f, 0x1.d44a64p-60f, -0x1.a8894ap-7f},
     {0.0f, 0.0f, 0x1.a8894ap-7f, 0x1.d44a64p-60f},
     {0.0f, 0.0f, 0.0f, 0x1.a8894ap-7f}}};
// What the output before them adds, and the one before that.
alignas(16) constexpr float kPrevious[kFilters][4] = {{0x1.e6f0e2p+0f, 0x1.4f1bbcp+1f, 0x1.89f188p+1f, 0x1.9e377ap+1f},
                                                      {0x1.2cf23p+0f, 0x1.87221ap-2f, -0x1.73fd62p-1f, -0x1.3c6ef4p+0f},
                                                      {0x1.1a6264p-53f, -0x1p+0f, -0x1.1a6264p-52f, 0x1p+0f}};
alignas(16) constexpr float kBeforePrevious[kFilters][4] = {
    {-0x1p+0f, -0x1.e6f0e2p+0f, -0x1.4f1bbcp+1f, -0x1.89f188p+1f},
    {-0x1p+0f, -0x1.2cf23p+0f, -0x1.87221ap-2f, 0x1.73fd62p-1f},
    {-0x1p+0f, -0x1.1a6264p-53f, 0x1p+0f, 0x1.1a6264p-52f}};

// The vertical pass makes one row of outputs at once, from its input row and the two rows of outputs before it.
constexpr float kColumnInput[kFilters] = {0x1.c4fa84p-5f, -0x1.e1fd7ap-5f, 0x1.a8894ap-7f};
constexpr float kColumnPrevious[kFilters] = {-0x1.e6f0e2p+0f, -0x1.2cf23p+0f, -0x1.1a6264p-53f};

// The last two outputs of each filter along a row.
struct RowState {
    float previous[kFilters] = {};
    float before_previous[kFilters] = {};
};

// One output of the horizontal pass, for the ends of a row: pixels outside it count as 0, and outputs with n < 0 only
// start the filters. `multiply_add(a, b, c)` is a * b + c as the instruction set rounds it.
template <class MultiplyAdd>
void blur_pixel(const float* in, float* out, std::ptrdiff_t width, std::ptrdiff_t n, RowState& state,
                const MultiplyAdd& multiply_add) {
    const std::ptrdiff_t left = n - kRadius - 1;
    const std::ptrdiff_t right = n + kRadius - 1;
    const float sum = (left >= 0 ? in[left] : 0.0f) + (right < width ? in[right] : 0.0f);
    float outputs[kFilters];
    for (int k = 0; k < kFilters; ++k) {
        const float with_input = multiply_add(kBeforePrevious[k][0], state.before_previous[k], sum * kInput[k][0][0]);
        outputs[k] = multiply_add(kPrevious[k][0], state.previous[k], with_input);
        state.before_previous[k] = state.previous[k];
        state.previous[k] = outputs[k];
    }
    if (n >= 0)
        out[n] = outputs[0] + (outputs[1] + outputs[2]);
}

// The outputs made four at once start at 8 (an aligned place whose inputs all lie in the row) and go on while
// n < end_of_fours(width). blur_pixel makes those before and after.
constexpr std::ptrdiff_t end_of_fours(std::ptrdiff_t width) { return width - kRadius + 1 - 3; }

template <class MultiplyAdd>
void blur_pixels(const float* in, float* out, std::ptrdiff_t width, std::ptrdiff_t begin, std::ptrdiff_t end,
                 RowState& state, const MultiplyAdd& multiply_add) {
    for (std::ptrdiff_t n = begin; n < end; ++n)
        blur_pixel(in, out, width, n, state, multiply_add);
}

// Makes a row's outputs before the ones made four at once. Returns the next output's place.
template <class MultiplyAdd>
std::ptrdiff_t start_row(const float* in, float* out, std::ptrdiff_t width, RowState& state,
                         const MultiplyAdd& multiply_add) {
    constexpr std::ptrdiff_t first_four = 8;
    const std::ptrdiff_t end = first_four < width ? first_four : width;
    blur_pixels(in, out, width, 1 - kRadius, end, state, multiply_add);
    return end;
}

// The outputs of a halved row from `begin` on, one at a time (Kernels::halve_rows).
inline void halve_pixels(const float* upper, const float* lower, std::size_t in_width, float* out, std::size_t begin) {
    for (std::size_t x = begin; 2 * x < in_width; ++x) {
        const std::size_t left = 2 * x;
        const std::size_t right = left + 1 < in_width ? left + 1 : left;
        out[x] = (0.0f + upper[left] + upper[right] + lower[left] + lower[right]) * 0.25f;
    }
}

// Adds a row's pixels to its sums, four pixels at a time.
template <class Sums>
void add_row(std::size_t width, Sums sums) {
    std::size_t x = 0;
    for (; x + 4 <= width; x += 4)
        sums.add_pixels(x, 4);
    if (x < width)
        sums.add_pixels(x, width - x);
    sums.save();
}

}  // namespace
}  // namespace vml::ssimulacra2_kernels
