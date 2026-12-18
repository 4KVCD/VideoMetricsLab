// Clean-room implementation of HandBrake's black-bar detection rule (libhb/scan.c
// behavior; no GPL code): detects dark, uniform border lines per sampled luma
// frame and takes the median across frames. Pure logic; crop_sampling.cpp feeds frames.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "vml/video.h"

namespace vml {

// 8-bit row-major luma plane.
struct LumaPicture {
    int width = 0;
    int height = 0;
    std::vector<std::uint8_t> luma;
};

// Detected black-bar thickness in pixels on each edge.
struct BarEdges {
    int top = 0;
    int bottom = 0;
    int left = 0;
    int right = 0;
    bool operator==(const BarEdges&) const = default;
};

// Detects black bars on one frame (mean luma < 32 with floor 16 and max
// deviation <= 16, up to 25% per edge; skips top/bottom 1% margin unless bars
// extend past it). Returns nullopt for fades/credits (>= 25% dark on an edge).
// Optionally outputs skipped dark top/bottom margin lines in `passed_over`.
std::optional<BarEdges> picture_edges(const LumaPicture& picture, BarEdges* passed_over = nullptr);

// Minimum valid sampled pictures required to trust a crop decision.
inline constexpr std::size_t fewest_judged = 3;

// Diagnostic breakdown of how handbrake_box() chose a crop box.
struct BarFindings {
    std::size_t decoded = 0;     // total sampled pictures
    std::size_t judged = 0;      // pictures accepted by picture_edges()
    BarEdges median;             // per-edge median before even rounding
    BarEdges taken;              // chosen edges (median, or min if `shape_changes`)
    bool shape_changes = false;  // >= 4 samples at least 10 px thinner than median
    bool too_few = false;        // < fewest_judged valid samples (falls back to full frame)
    // Median of `passed_over` dark margin lines, if recorded.
    std::optional<BarEdges> passed_over;
    bool operator==(const BarFindings&) const = default;
};

// Computes the even-aligned CropBox from `counted` per-frame edges (taking
// median per edge, or minimum when aspect ratio varies across scenes). Falls
// back to the full `width`x`height` frame if fewer than `fewest_judged` samples succeeded.
CropBox handbrake_box(const std::vector<BarEdges>& counted, std::size_t decoded, int width, int height,
                      BarFindings* findings = nullptr, const std::vector<BarEdges>* passed_over = nullptr);

// Streaming reader for FFmpeg monochrome yuv4mpegpipe (Cmono/9/10/12/16),
// downshifting deeper luma samples to 8-bit LumaPicture frames.
class Y4mLumaReader {
public:
    explicit Y4mLumaReader(std::function<std::size_t(void*, std::size_t)> read);
    // Reads the next frame, or nullopt at EOF (throws std::runtime_error on invalid/truncated Y4M).
    std::optional<LumaPicture> next();

private:
    std::string line(bool at_start);
    void read_all(std::uint8_t* into, std::size_t bytes);
    std::function<std::size_t(void*, std::size_t)> read_;
    std::vector<std::uint8_t> words_;  // scratch buffer for >8-bit luma samples
    int width_ = 0;
    int height_ = 0;
    int depth_ = 0;
    bool header_read_ = false;
};

}  // namespace vml
