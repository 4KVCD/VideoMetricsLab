// In-process CPU scoring for SSIMULACRA2 and Butteraugli using VideoMetricsLab's
// own engines (vml/ssimulacra2.h, vml/butteraugli.h). Matches libjxl 0.12 CLI
// tool output bit-for-bit without temporary image files or per-frame subprocesses.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "vml/colour.h"

namespace vml {

// Provenance version string for scores produced by the built-in CPU engines.
inline constexpr std::string_view in_app_scoring_version = "libjxl 0.12.0 scores, VideoMetricsLab's engines";

// Returns the display peak luminance (nits) for Butteraugli, matching libjxl's
// butteraugli_main: butteraugli_intensity_nits for SDR pairs; for HDR pairs,
// the source's peak (10000 for PQ, 1000 for HLG, or 80 otherwise).
float butteraugli_intensity_of(const VideoColour& source, const VideoColour& test);

// Rounds an SSIMULACRA2 score to 8 decimal places to match the CLI tool's output.
// Throws PerceptualRunError if `score` is not finite.
double as_printed_by_ssimulacra2(double score);

// Reusable per-worker CPU scorer for `width` x `height` frame pairs.
// Evaluates requested `keys` ("ssimulacra2", "butteraugli") sequentially using
// all `threads` per metric (running both concurrently on split threads was
// slower due to LLC contention and straggler wait). Throws PerceptualRunError
// on allocation failure.
class CpuPairScorer {
public:
    CpuPairScorer(const std::vector<std::string>& keys, const VideoColour& source_colour,
                  const VideoColour& test_colour, int width, int height, std::size_t threads);
    ~CpuPairScorer();
    CpuPairScorer(const CpuPairScorer&) = delete;
    CpuPairScorer& operator=(const CpuPairScorer&) = delete;

    // Caller-writable frame buffers: packed 16-bit RGB (FFmpeg rgb48le),
    // top row first, `width * 3` samples per row.
    std::uint16_t* source_samples();
    std::uint16_t* test_samples();

    // Scores the loaded pair and returns results in `keys` order: SSIMULACRA2
    // rounded to CLI precision, Butteraugli as the 3-norm of the distortion map
    // (butteraugli_norm3_top_row_first).
    std::vector<double> score();

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace vml
