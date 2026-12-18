// Built-in CPU SSIMULACRA2 engine bit-exact with libjxl 0.12's ssimulacra2 tool,
// without intermediate PNGs and at a fraction of the memory (~10 MB single-threaded
// or ~30 MB multi-threaded at 4K vs ~1 GB for whole-frame planes).
//
// Streams frames top-to-bottom in row strips distributed across threads, keeping
// only active filter ring buffers while preserving libjxl's operation and summation
// order (ssimulacra2_kernels.h) so scores are bit-identical at any thread count.
// Zero-weighted terms (~1/3 of the work) are skipped by default.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "vml/jxl_linear.h"

namespace vml {

class Ssimulacra2 {
public:
    // Per-scale 18 averages matching libjxl's MsssimScale: per channel (X, Y, B)
    // SSIM mean & 4-norm, then edge ringing mean & 4-norm and blurring mean & 4-norm.
    struct ScaleAverages {
        std::array<double, 6> ssim{};
        std::array<double, 12> edge{};
    };

    // `weighted` skips zero-weight terms; `all` computes every average (for verification).
    enum class Terms { weighted, all };

    // Constructs an engine for `width` x `height` frames using `source_reading`
    // and `test_reading` (built with fused_multiply_add()), running across
    // `threads` threads (including the caller).
    Ssimulacra2(const JxlLinearRgb& source_reading, const JxlLinearRgb& test_reading, std::size_t width,
                std::size_t height, Terms terms = Terms::weighted, std::size_t threads = 1);
    ~Ssimulacra2();
    Ssimulacra2(Ssimulacra2&&) noexcept;
    Ssimulacra2& operator=(Ssimulacra2&&) noexcept;

    std::size_t width() const;
    std::size_t height() const;

    // Estimates memory footprint (bytes) of a Terms::weighted engine for concurrency sizing.
    static std::size_t memory_bytes(std::size_t width, std::size_t height, std::size_t threads);

    // Scores `test` against `source` (interleaved rgb48, `stride` uint16 samples per row).
    double score(const std::uint16_t* source, const std::uint16_t* test, std::size_t stride);

    // Per-scale averages from the last score() call (skipped terms are 0).
    const std::vector<ScaleAverages>& averages() const;

    // True if this CPU build uses FMA instructions, matching libjxl on this host.
    static bool fused_multiply_add();

private:
    class Engine;
    std::unique_ptr<Engine> engine_;
};

}  // namespace vml
