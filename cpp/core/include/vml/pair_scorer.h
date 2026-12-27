// Common PairScorer interface and frame-plane helpers for non-FFmpeg scorers
// (Vulkan VMAF, CUDA VMAF, in-app CPU libvmaf, and HDR VMAF).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace vml {

// Per-frame scoring results returned by PairScorer::finish().
struct PairScores {
    std::vector<unsigned> frames;
    std::vector<std::pair<std::string, std::vector<double>>> by_metric;
    // Metrics whose features ran on GPU when decided at scoring time (e.g., HDR VMAF).
    std::vector<std::string> features_on_gpu;
    // Unrounded per-frame values for keeps_exact() metrics, keyed by metric key.
    std::map<std::string, std::vector<double>> exact;
};

// Non-owning pointer and row stride for a single image plane.
struct Plane {
    const std::uint8_t* data = nullptr;
    std::ptrdiff_t stride = 0;
};

// Copies `rows` rows of `row_bytes` from `from` into destination buffer `to` with `stride`.
inline void copy_rows(const Plane& from, std::size_t row_bytes, std::size_t rows, std::uint8_t* to,
                      std::ptrdiff_t stride) {
    for (std::size_t row = 0; row < rows; ++row) {
        std::memcpy(to + static_cast<std::ptrdiff_t>(row) * stride,
                    from.data + static_cast<std::ptrdiff_t>(row) * from.stride, row_bytes);
    }
}

// Y, U, and V planes of a 4:2:0 frame.
using FramePlanes = std::array<Plane, 3>;

// Sample storage size in bytes (1 for <= 8-bit, 2 for > 8-bit).
inline std::size_t bytes_per_sample(int bit_depth) { return bit_depth <= 8 ? 1 : 2; }

// Layout helper for tightly packed 4:2:0 rawvideo frames (16-bit LE when > 8-bit).
class PackedFrame {
public:
    PackedFrame() = default;
    PackedFrame(int width, int height, int bit_depth) {
        const std::size_t sample = bytes_per_sample(bit_depth);
        const auto columns = static_cast<std::size_t>(width), rows = static_cast<std::size_t>(height);
        const std::size_t chroma_bytes = ((columns + 1) / 2) * ((rows + 1) / 2) * sample;
        offsets_ = {0, columns * rows * sample, columns * rows * sample + chroma_bytes};
        strides_ = {static_cast<std::ptrdiff_t>(columns * sample),
                    static_cast<std::ptrdiff_t>((columns + 1) / 2 * sample),
                    static_cast<std::ptrdiff_t>((columns + 1) / 2 * sample)};
        rows_ = {rows, (rows + 1) / 2, (rows + 1) / 2};
        bytes_ = offsets_[2] + chroma_bytes;
    }

    std::size_t bytes(bool luma_only = false) const { return luma_only ? offsets_[1] : bytes_; }

    // Luma plane view into `frame`.
    Plane luma(const std::uint8_t* frame) const { return Plane{frame, strides_[0]}; }

    // Y/U/V plane views into `frame`.
    FramePlanes planes(const std::uint8_t* frame, bool luma_only = false) const {
        // A luma download has no chroma storage to form pointers into.
        if (luma_only) return {luma(frame)};
        return {Plane{frame + offsets_[0], strides_[0]}, Plane{frame + offsets_[1], strides_[1]},
                Plane{frame + offsets_[2], strides_[2]}};
    }

    // Packs strided `planes` tightly into `frame`, the luma alone where `luma_only`.
    void pack(const FramePlanes& planes, std::uint8_t* frame, bool luma_only = false) const {
        for (std::size_t plane = 0; plane < (luma_only ? 1 : planes.size()); ++plane) {
            copy_rows(planes[plane], static_cast<std::size_t>(strides_[plane]), rows_[plane],
                      frame + offsets_[plane], strides_[plane]);
        }
    }

private:
    std::array<std::size_t, 3> offsets_{};
    std::array<std::ptrdiff_t, 3> strides_{};
    std::array<std::size_t, 3> rows_{};
    std::size_t bytes_ = 0;
};

class PairScorer {
public:
    virtual ~PairScorer() = default;

    // Byte size expected per packed frame in add().
    virtual std::size_t frame_bytes() const = 0;

    // Scores the next packed frame pair (0-based sequential index).
    virtual void add(std::span<const std::uint8_t> reference, std::span<const std::uint8_t> distorted) = 0;

    // Scores the next strided frame pair; copies needed planes before returning.
    virtual void add_planes(const FramePlanes& reference, const FramePlanes& distorted) = 0;

    // Supplies decoder slot indices for the next add_planes() call (used by
    // VshipBeside to fetch native 4:2:2/4:4:4 chroma).
    virtual void next_slots(int /*reference_slot*/, int /*distorted_slot*/) {}

    // Flushes pending work and returns all collected per-frame scores.
    virtual PairScores finish() = 0;
};

}  // namespace vml
