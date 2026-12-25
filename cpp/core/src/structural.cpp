// Li & Bovik three-component SSIM and PU21 luminance metrics.
// RGB values are nonlinear and full range. In particular PQ must be
// inverted on each channel BEFORE taking a weighted sum for luminance.
#include "vml/structural.h"
#include "structural_tables.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <utility>
#if defined(__x86_64__) && (defined(__clang__) || defined(__GNUC__))
#include <immintrin.h>
#elif defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
#include <arm_neon.h>
#endif

namespace vml {
namespace {
namespace scalar {
#define VML_WIDTH 0
#include "structural_kernel.inc"
#undef VML_WIDTH
}  // namespace scalar
#if defined(__x86_64__) && (defined(__clang__) || defined(__GNUC__))
namespace sse2 {
#define VML_WIDTH 16
#include "structural_kernel.inc"
#undef VML_WIDTH
}  // namespace sse2
namespace avx2 {
#ifdef __clang__
#pragma clang attribute push(__attribute__((target("avx2,fma"))), apply_to = function)
#else
#pragma GCC push_options
#pragma GCC target("avx2,fma")
#endif
#define VML_WIDTH 32
#include "structural_kernel.inc"
#undef VML_WIDTH
#ifdef __clang__
#pragma clang attribute pop
#else
#pragma GCC pop_options
#endif
}  // namespace avx2
namespace avx512 {
#ifdef __clang__
#pragma clang attribute push(__attribute__((target("avx512f,avx512bw,fma"))), apply_to = function)
#else
#pragma GCC push_options
#pragma GCC target("avx512f,avx512bw,fma")
#endif
#define VML_WIDTH 64
#include "structural_kernel.inc"
#undef VML_WIDTH
#ifdef __clang__
#pragma clang attribute pop
#else
#pragma GCC pop_options
#endif
}  // namespace avx512
#elif defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
namespace neon {
#define VML_WIDTH 16
#include "structural_kernel.inc"
#undef VML_WIDTH
}  // namespace neon
#endif
struct Engine {
    decltype(&scalar::score) run;
    const char* name;
};
Engine select_engine() {
#if defined(__x86_64__) && (defined(__clang__) || defined(__GNUC__))
    // CPUID alone cannot tell whether the OS saves extended registers.
    unsigned a, b, c, d;
    __asm__("cpuid" : "=a"(a), "=b"(b), "=c"(c), "=d"(d) : "a"(0), "c"(0));
    if (a < 7)
        return {sse2::score, "SSE2"};
    __asm__("cpuid" : "=a"(a), "=b"(b), "=c"(c), "=d"(d) : "a"(1), "c"(0));
    if ((c & 0x18001000) == 0x18001000) {
        unsigned state;
        __asm__("xgetbv" : "=a"(state), "=d"(d) : "c"(0));
        __asm__("cpuid" : "=a"(a), "=b"(b), "=c"(c), "=d"(d) : "a"(7), "c"(0));
        if ((state & 6) == 6 && (b & 32)) {
            if ((state & 0xe6) == 0xe6 && (b & 0x40010000) == 0x40010000)
                return {avx512::score, "AVX-512"};
            return {avx2::score, "AVX2"};
        }
    }
    return {sse2::score, "SSE2"};
#elif defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
    return {neon::score, "NEON"};
#endif
    return {scalar::score, "scalar"};
}
const Engine& engine() {
    static const Engine e = select_engine();
    return e;
}
}  // namespace
const char* structural_target() { return engine().name; }
float pu21_luminance(float nits) {
    // PU21 banding_glare, Mantiuk & Azimi (2021), gfxdisp/pu21.
    const double y = std::pow(std::clamp<double>(nits, .005, 10000), .9062562627);
    return static_cast<float>(std::max(
        0., 596.3148142 *
                (std::pow((.353487901 + .3734658629 * y) / (1 + 8.277049286e-5 * y), .09150303166) - .9099517204)));
}
StructuralScores structural_scores(const StructuralOptions& o, const std::uint16_t* a, const std::uint16_t* b,
                                   std::size_t w, std::size_t h, StructuralScratch& s, bool scalar) {
    return structural_rgb48(o, reinterpret_cast<const std::uint8_t*>(a), reinterpret_cast<const std::uint8_t*>(b), w, h,
                            s, scalar);
}
StructuralScores structural_rgb48(const StructuralOptions& o, const std::uint8_t* a, const std::uint8_t* b,
                                  std::size_t w, std::size_t h, StructuralScratch& s, bool scalar) {
    const unsigned minimum = o.multi ? 176u : o.three || o.ssim ? 11u : 1u;
    if (w < minimum || h < minimum || (o.yuv && (w % 8 || h % 2 || h < 16)))
        throw std::invalid_argument("Picture too small for structural metric");
    if (o.gray16 && (!o.luma_only() || o.yuv))
        throw std::invalid_argument("Gray input requires standalone 3-SSIM");
    return (scalar ? scalar::score : engine().run)(o, a, b, w, h, s);
}
}  // namespace vml
