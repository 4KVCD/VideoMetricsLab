// What scores frame pairs outside FFmpeg, whichever library does it: the Vulkan engine for VMAF and NEG
// (vmaf_vulkan.h), libvmaf's own CPU extractors for PSNR, SSIM and XPSNR (libvmaf_cpu.h). The pipe route
// (gpu_attempt.h's GpuAttempt) feeds either the frames each video's FFmpeg writes.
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

// The numbers of the frames scored, and each metric's scores for them, in
// the order the metrics were given.
struct PairScores {
    std::vector<unsigned> frames;
    std::vector<std::pair<std::string, std::vector<double>>> by_metric;
    // Those of the metrics whose features the GPU calculated where that is
    // only known once they are scored: HDR VMAF, whose scorer falls back to
    // the CPU where VMAF v1's engine cannot take its model (vmaf_hdr.h).
    std::vector<std::string> features_on_gpu;
    // The metrics' scores before they were rounded, for those kept so
    // (keeps_exact, libvmaf_cpu.h), by key.
    std::map<std::string, std::vector<double>> exact;
};

// A plane of a picture where it is: its first sample, and the bytes from one
// row to the next.
struct Plane {
    const std::uint8_t* data = nullptr;
    std::ptrdiff_t stride = 0;
};

// Copies `rows` rows of `row_bytes` bytes from `from` to `to`, whose rows are
// `stride` bytes apart.
inline void copy_rows(const Plane& from, std::size_t row_bytes, std::size_t rows, std::uint8_t* to,
                      std::ptrdiff_t stride) {
    for (std::size_t row = 0; row < rows; ++row) {
        std::memcpy(to + static_cast<std::ptrdiff_t>(row) * stride,
                    from.data + static_cast<std::ptrdiff_t>(row) * from.stride, row_bytes);
    }
}

// A 4:2:0 frame's Y, U and V planes, wherever each one is.
using FramePlanes = std::array<Plane, 3>;

// The bytes of a sample at `bit_depth`: 16 bits hold everything above 8.
inline std::size_t bytes_per_sample(int bit_depth) { return bit_depth <= 8 ? 1 : 2; }

// Where the planes of a packed frame are: 4:2:0, as FFmpeg's rawvideo writes
// it, 16-bit little-endian samples above 8 bits, each plane's rows packed and
// the planes one after the other.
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

    // The bytes of the whole frame.
    std::size_t bytes() const { return bytes_; }

    // The luma of such a frame at `frame`, or of its luma alone.
    Plane luma(const std::uint8_t* frame) const { return Plane{frame, strides_[0]}; }

    // The planes of such a frame at `frame`.
    FramePlanes planes(const std::uint8_t* frame) const {
        return {Plane{frame + offsets_[0], strides_[0]}, Plane{frame + offsets_[1], strides_[1]},
                Plane{frame + offsets_[2], strides_[2]}};
    }

    // Writes the picture `planes` to `frame` as such a frame.
    void pack(const FramePlanes& planes, std::uint8_t* frame) const {
        for (std::size_t plane = 0; plane < planes.size(); ++plane) {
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

    // The bytes of one packed frame (PackedFrame).
    virtual std::size_t frame_bytes() const = 0;

    // Scores one more pair of packed frames. Its frame number is the number
    // of pairs given before it.
    virtual void add(std::span<const std::uint8_t> reference, std::span<const std::uint8_t> distorted) = 0;

    // As add, for frames whose planes are wherever a decoder left them. Only
    // the planes the metrics read are read (the luma, but VMAF v1's chroma
    // too), and they are copied before this returns, so they can then be
    // given back.
    virtual void add_planes(const FramePlanes& reference, const FramePlanes& distorted) = 0;

    // The decoders' slots of the pair add_planes is given next, for a scorer that reads more of it there (Vship beside
    // VMAF: a 4:2:2 or 4:4:4 video's own chroma).
    virtual void next_slots(int /*reference_slot*/, int /*distorted_slot*/) {}

    // The scores, once every pair has been given.
    virtual PairScores finish() = 0;
};

}  // namespace vml
