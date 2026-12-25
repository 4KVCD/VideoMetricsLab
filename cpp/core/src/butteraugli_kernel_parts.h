// What the Butteraugli kernels of all instruction sets share: libjxl's constants, Malta's lines, the 5x5 blur's ends of a
// row and what the sum of cubes needs. All of it has internal linkage: each file has its own copy, compiled for its
// CPU (butteraugli_kernels.h).
#pragma once

#include <cstddef>

#include "butteraugli_kernels.h"

// For the small functions of the innermost loops, which must not become calls.
#if defined(_MSC_VER)
#define VML_FORCE_INLINE __forceinline
#else
#define VML_FORCE_INLINE inline __attribute__((always_inline))
#endif
// The same for a lambda, after its parameters; MSVC, which only compiles these files without clang-cl, decides itself.
#if defined(_MSC_VER) && !defined(__clang__)
#define VML_FORCE_INLINE_LAMBDA
#else
#define VML_FORCE_INLINE_LAMBDA __attribute__((always_inline))
#endif

namespace vml::butteraugli {
namespace {

// ---- OpsinAbsorbance, Gamma and FastLog2f ----

constexpr float kAbsorbance[3][3] = {
    {static_cast<float>(0.29956550340058319), static_cast<float>(0.63373087833825936),
     static_cast<float>(0.077705617820981968)},
    {static_cast<float>(0.22158691104574774), static_cast<float>(0.69391388044116142),
     static_cast<float>(0.0987313588422)},
    {static_cast<float>(0.02), static_cast<float>(0.02), static_cast<float>(0.20480129041026129)}};
constexpr float kAbsorbanceBias[3] = {static_cast<float>(1.7557483643287353), static_cast<float>(1.7557483643287353),
                                      static_cast<float>(12.226454707163354)};
constexpr float kMinSensitivity = 1e-4f;

constexpr float kGammaScale = 19.245013259874995f * static_cast<float>(0.6931471805599453);  // by ln(2)
constexpr float kGammaOffset = static_cast<float>(-23.16046239805755);
constexpr float kGammaBias = static_cast<float>(9.9710635769299145);

// log2 of the mantissa less 1, reduced to [-1/3, 1/3]: p / q, coefficients from the constant one up.
constexpr float kLog2P[3] = {-1.8503833400518310E-06f, 1.4287160470083755E+00f, 7.4245873327820566E-01f};
constexpr float kLog2Q[3] = {9.9032814277590719E-01f, 1.0096718572241148E+00f, 1.7409343003366853E-01f};
constexpr int kTwoThirdsBits = 0x3f2aaaab;

// ---- The split into frequency bands ----

constexpr float kLfXScale = static_cast<float>(33.832837186260);
constexpr float kLfYScale = static_cast<float>(14.458268100570);
constexpr float kLfBScale = static_cast<float>(49.87984651440);
constexpr float kLfYToB = static_cast<float>(-0.362267051518);

constexpr float kRemoveMfRange = static_cast<float>(0.29);
constexpr float kAddMfRange = static_cast<float>(0.1);
constexpr float kSuppress = 46.0f;
constexpr float kSuppressLeast = static_cast<float>(0.653020556257);
constexpr float kSuppressRest = static_cast<float>(1.0 - 0.653020556257);

constexpr float kRemoveHfRange = 1.5f;
constexpr float kAddHfRange = static_cast<float>(0.132);
constexpr float kRemoveUhfRange = static_cast<float>(0.04);
constexpr float kMaxClampHf = static_cast<float>(28.4691806922);
constexpr float kMaxClampUhf = static_cast<float>(5.19175294647);
constexpr float kPastClamp = static_cast<float>(0.724216145665);
constexpr float kHfYScale = static_cast<float>(2.155);
constexpr float kUhfYScale = static_cast<float>(2.69313763794);

constexpr float kMaskingX = 2.5f;
constexpr float kMaskingY = 0.4f;
constexpr float kMaskingScale = static_cast<float>(6.19424080439);
constexpr float kMaskingBias = kMaskingScale * static_cast<float>(12.61050594197);

// ---- The comparison ----

// Malta and L2DiffAsymmetric: how far below and above the source's size a value may be at no extra cost.
constexpr double kMaltaTooSmall = 0.55;
constexpr double kMaltaTooBig = 1.05;
constexpr float kAsymmetricTooSmall = static_cast<float>(0.4);

constexpr float kMaskingDifferenceScale = 10.0f;
constexpr float kErosionWeights[3] = {0.45f, 0.3f, 0.25f};  // of the smallest value, the second and the third
constexpr std::ptrdiff_t kErosionStep = 3;

// MaskY and MaskDcY: (kGlobalScale * (1 + multiplier / (scaler * delta + offset)))^2.
struct Mask {
    double offset, scaler, multiplier;
};
constexpr Mask kMaskY{0.829591754942, 0.451936922203, 2.5485944793};
constexpr Mask kMaskDcY{0.20025578522, 3.87449418804, 0.505054525019};
constexpr double kGlobalScale = static_cast<float>(1.0 / (17.83f * 0.79079917404f));

// Malta's lines. Each runs through the pixel and is symmetric about it: a line is given by its pixels on one side, the
// farthest first, and its others are the same with both signs turned.
struct Offset {
    int y, x;
};
constexpr int kMaltaReach = 4;  // the largest of the offsets
// MaltaUnit's lines of nine pixels and of seven. Its 16 lines are, in its order: kLongLines 0 and 1, kShortLines 0 and
// 1, kLongLines 2 to 5, kShortLines 2 to 5, and kLongLines 5 down to 2 a second time.
constexpr Offset kLongLines[6][4] = {{{0, -4}, {0, -3}, {0, -2}, {0, -1}},    {{-4, 0}, {-3, 0}, {-2, 0}, {-1, 0}},
                                     {{-4, 1}, {-3, 1}, {-2, 1}, {-1, 0}},    {{-4, -1}, {-3, -1}, {-2, -1}, {-1, 0}},
                                     {{-1, -4}, {-1, -3}, {-1, -2}, {0, -1}}, {{1, -4}, {1, -3}, {1, -2}, {0, -1}}};
constexpr Offset kShortLines[6][3] = {{{-3, -3}, {-2, -2}, {-1, -1}}, {{-3, 3}, {-2, 2}, {-1, 1}},
                                      {{-3, -2}, {-2, -1}, {-1, -1}}, {{-3, 2}, {-2, 1}, {-1, 1}},
                                      {{-2, -3}, {-1, -2}, {-1, -1}}, {{-2, 3}, {-1, 2}, {-1, 1}}};
// MaltaUnitLF's 16 lines of five pixels, in its order.
constexpr int kLfLineCount = 16;
constexpr Offset kLfLines[kLfLineCount][2] = {
    {{0, -4}, {0, -2}},   {{-4, 0}, {-2, 0}},   {{-3, -3}, {-2, -2}}, {{-3, 3}, {-2, 2}},
    {{-4, 1}, {-2, 1}},   {{-4, -1}, {-2, -1}}, {{-1, -4}, {-1, -2}}, {{1, -4}, {1, -2}},
    {{-3, -2}, {-2, -1}}, {{-3, 2}, {-2, 1}},   {{-2, -3}, {-1, -2}}, {{-2, 3}, {-1, 2}},
    {{2, -4}, {1, -2}},   {{-2, -4}, {-1, -2}}, {{-4, -2}, {-2, -1}}, {{-4, 2}, {-2, 1}}};

// ---- The Gaussian blurs ----

// libjxl adds the pairs of taps as far from the middle on both sides in four sums, the pairs k, k + 4, k + 8, ... each;
// this is the last pair of the sum that starts with pair k (0 is the farthest).
constexpr int last_pair(int radius, int k) { return radius - 1 - (radius - 1 - k) % 4; }

// One pixel, for rows shorter than a vector.
template <int kRadius>
float blur_pixel(const float* first, std::ptrdiff_t step, const float* weights) {
    float sums[4] = {};
    for (int k = 0; k < kRadius; ++k) {
        const float pair = (first[k * step] + first[(2 * kRadius - k) * step]) * weights[k];
        sums[k % 4] = k < 4 ? pair : sums[k % 4] + pair;
    }
    const float sum = first[kRadius * step] * weights[kRadius] + sums[0] + sums[1] + sums[2];
    return kRadius > 3 ? sum + sums[3] : sum;
}

// ---- The sum of cubes ----

// A cube rounded once from its exact value is almost always what the C library's pow gives. Where the two differed, over
// every float, the exact cube lay more than 0.495 of a unit in the last place from the rounded one, close to the middle
// between two doubles. Beyond the distance here, pow itself is asked. Relative to the cube's power of two.
constexpr double kCubeUnsure = 0.48 / 4503599627370496.0;  // 2^52: a unit in the last place of 1.0

// Adds up a block as NumPy does: `sums` of every eighth value, then the values from `begin` on.
inline double join_block(const double (&sums)[8], const float* values, std::size_t begin, std::size_t count) {
    double sum = ((sums[0] + sums[1]) + (sums[2] + sums[3])) + ((sums[4] + sums[5]) + (sums[6] + sums[7]));
    for (std::size_t i = begin; i < count; ++i)
        sum += cube_by_pow(values[i]);
    return sum;
}

// ---- The 5x5 blur's ends of a row ----

constexpr std::size_t mirrored(std::ptrdiff_t x, std::ptrdiff_t width) {
    return static_cast<std::size_t>(x < 0 ? -x - 1 : x >= width ? 2 * width - 1 - x : x);
}

// Pixels [begin, end), the 25 taps added one by one. `multiply_add(a, b, c)` is a * b + c as this file's CPU rounds it.
template <class MultiplyAdd>
void blur_5x5_pixels(const float* const rows[5], const float weights[3], std::size_t width, std::size_t begin,
                     std::size_t end, float* out, const MultiplyAdd& multiply_add) {
    constexpr int distance[5] = {2, 1, 0, 1, 2};
    for (std::size_t x = begin; x < end; ++x) {
        float sum = 0.0f;
        for (int y = 0; y < 5; ++y) {
            for (int tap = 0; tap < 5; ++tap) {
                const std::size_t at =
                    mirrored(static_cast<std::ptrdiff_t>(x) + tap - 2, static_cast<std::ptrdiff_t>(width));
                sum = multiply_add(rows[y][at] * weights[distance[tap]], weights[distance[y]], sum);
            }
        }
        out[x] = sum;
    }
}

// The whole row: `blur_vector(rows, out)` makes the kLanes pixels at rows[0..4], reading 2 more on both sides. As in
// libjxl, the last width % kLanes pixels are made by blur_5x5_pixels, whose sums round differently.
template <std::size_t kLanes, class BlurVector, class MultiplyAdd>
void blur_5x5_row(const float* const rows[5], const float weights[3], std::size_t width, float* out,
                  const BlurVector& blur_vector, const MultiplyAdd& multiply_add) {
    // The vector at x, where its taps leave the row at either end: of a copy with the pixels mirrored there.
    const auto blur_at_end = [&](std::size_t x) {
        float copies[5][kLanes + 4];
        const float* at[5];
        for (int y = 0; y < 5; ++y) {
            for (std::size_t i = 0; i < kLanes + 4; ++i) {
                copies[y][i] =
                    rows[y][mirrored(static_cast<std::ptrdiff_t>(x + i) - 2, static_cast<std::ptrdiff_t>(width))];
            }
            at[y] = copies[y] + 2;
        }
        blur_vector(at, out + x);
    };
    blur_at_end(0);
    // Copies, for the compiler to keep the pointers and the weights in registers.
    const float* const row[5] = {rows[0], rows[1], rows[2], rows[3], rows[4]};
    const BlurVector blur_inside = blur_vector;
    std::size_t x = kLanes;
    for (; x + kLanes + 2 <= width; x += kLanes) {
        const float* const at[5] = {row[0] + x, row[1] + x, row[2] + x, row[3] + x, row[4] + x};
        blur_inside(at, out + x);
    }
    if (x + kLanes <= width) {
        blur_at_end(x);
        x += kLanes;
    }
    blur_5x5_pixels(rows, weights, width, x, width, out, multiply_add);
}

}  // namespace
}  // namespace vml::butteraugli
