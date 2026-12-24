#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace vml {
struct StructuralOptions {
    bool three = false;
    bool psnr = false;
    bool ssim = false;
    bool multi = false;
    int primaries = 9;
    int matrix = 1;
    int test_matrix = 0;  // 0 means the same matrix as the reference.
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
float pu21_luminance(float nits);
const char* structural_target();
}  // namespace vml
