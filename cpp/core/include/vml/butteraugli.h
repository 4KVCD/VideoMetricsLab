// In-process CPU Butteraugli engine bit-exact with libjxl 0.12's
// `butteraugli_main --rawdistmap`, eliminating temp PNGs and per-frame spawns.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "vml/jxl_linear.h"

namespace vml {

class Butteraugli {
public:
    // Constructs an engine for `width`x`height` frames with color conversions
    // `source_reading`/`test_reading`, `intensity_target` nits, and `threads` workers.
    Butteraugli(const JxlLinearRgb& source_reading, const JxlLinearRgb& test_reading, std::size_t width,
                std::size_t height, float intensity_target, std::size_t threads = 1);
    ~Butteraugli();
    Butteraugli(Butteraugli&&) noexcept;
    Butteraugli& operator=(Butteraugli&&) noexcept;

    std::size_t width() const;
    std::size_t height() const;

    // Estimates working memory (map, ring buffers, and per-thread scratch) for
    // concurrency sizing without instantiating an engine.
    static std::size_t memory_bytes(std::size_t width, std::size_t height, std::size_t threads);

    // Computes the top-row-first float distortion map for interleaved rgb48
    // `source` and `test` (`stride` in uint16 samples). Valid until next call.
    const std::vector<float>& distortion_map(const std::uint16_t* source, const std::uint16_t* test,
                                             std::size_t stride);

    // Executes `fn(0..count-1)` across the engine's worker threads (must not throw).
    void run_each(std::size_t count, const std::function<void(std::size_t)>& fn);

private:
    class Engine;
    std::unique_ptr<Engine> engine_;
};

// The sum of |value|^3 over at most 128 values, every cube to the last bit what the C library's pow gives and added as
// NumPy adds a block (detail::pairwise_sum in stats.h).
double sum_of_cubes(const float* values, std::size_t count);

}  // namespace vml
