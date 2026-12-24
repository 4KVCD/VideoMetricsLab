// Bit-exact reproduction of libjxl 0.12's 16-bit PNG-to-linear-sRGB conversion
// for VideoMetricsLab's CPU SSIMULACRA2 and Butteraugli engines.
//
// Precomputes per-sample transfer curves into a 65536-entry float LUT (matching
// libjxl's fused and skcms's separate rounding), leaving only the HLG OOTF and
// 3x3 primaries matrix per pixel.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace vml {

class JxlLinearRgb {
public:
    // Builds a converter for the given H.273 transfer and primaries codes
    // (matching how the app tagged PNGs for libjxl), or std::nullopt if
    // unsupported. `fused_multiply_add`: whether libjxl's vector code rounds a
    // multiply-add once on this CPU (true on AVX2/AVX-512/NEON, false on SSE2).
    static std::optional<JxlLinearRgb> make(int transfer, int primaries, bool fused_multiply_add);

    // Peak luminance target in nits (10000 for PQ, 1000 for HLG, 255 otherwise).
    float intensity_target() const { return intensity_target_; }

    // Converts one row of interleaved rgb48 samples into planar linear sRGB floats.
    void convert_row(const std::uint16_t* rgb48, std::size_t width, float* red, float* green, float* blue) const;

private:
    struct HlgOotf {
        std::array<float, 3> luminances;  // primaries luminance weights
        float exponent;                   // gamma - 1
    };

    JxlLinearRgb() = default;

    std::shared_ptr<const std::vector<float>> curve_;  // 65536-entry sample LUT
    std::optional<HlgOotf> hlg_;
    bool linear_profile_after_hlg_ = false;  // apply skcms linear source curve after OOTF
    std::optional<std::array<float, 9>> matrix_;  // row-major source -> linear sRGB matrix
    float intensity_target_ = 255.f;
};

}  // namespace vml
