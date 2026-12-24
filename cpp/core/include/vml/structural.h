#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace vml {
// Native planar 4:2:0, 8-bit bytes or low-aligned 10-bit words. Pitches in bytes.
struct StructuralYuv {
    std::array<const std::uint8_t*, 3> data{};
    std::array<std::ptrdiff_t, 3> pitch{};
    bool wide = false, full = false;
    int matrix = 1;
    bool gray16 = false;  // Full-range standalone luma pipe.
};
struct StructuralOptions {
    bool three = false;
    bool psnr = false;
    bool ssim = false;
    bool multi = false;
    int primaries = 9;
    int matrix = 1;
    int test_matrix = 0;  // 0 means the same matrix as the reference.
    const std::array<StructuralYuv, 2>* yuv = nullptr;
    bool gray16 = false;
    bool luma_only() const { return three && !psnr && !ssim && !multi; }
};
struct StructuralScores {
    double three = 0, psnr = 0, ssim = 0, multi = 0;
};
// Each worker reduces one strip in place and keeps a moment ring per scale.
inline constexpr std::size_t structural_strip_rows = 128;
struct StructuralScratch {
    std::vector<float> a, b;
    std::vector<double> rows;
};
StructuralScores structural_scores(const StructuralOptions& options, const std::uint16_t* source,
                                   const std::uint16_t* test, std::size_t width, std::size_t height,
                                   StructuralScratch& scratch, bool scalar = false);
StructuralScores structural_rgb48(const StructuralOptions& options, const std::uint8_t* source,
                                  const std::uint8_t* test, std::size_t width, std::size_t height,
                                  StructuralScratch& scratch, bool scalar = false);
inline StructuralScores structural_yuv420(StructuralOptions options, const std::array<StructuralYuv, 2>& planes,
                                          std::size_t width, std::size_t height, StructuralScratch& scratch,
                                          bool scalar = false) {
    options.yuv = &planes;
    return structural_rgb48(options, nullptr, nullptr, width, height, scratch, scalar);
}
float pu21_luminance(float nits);
const char* structural_target();
}  // namespace vml
