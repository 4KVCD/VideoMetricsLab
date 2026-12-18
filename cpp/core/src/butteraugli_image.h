// Shared types and ring-buffer layout for the row-banded Butteraugli engine
// (butteraugli.cpp drives the schedule; butteraugli_kernels.cpp holds SIMD kernels).
// Rows are 64-byte aligned and padded to whole vectors so SIMD loops can safely
// over-read past the last pixel.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace vml::butteraugli {

// Row stride alignment in floats (64 bytes = one AVX-512 vector), plus one
// extra vector of right padding for unaligned tail loads.
inline constexpr std::size_t kRowAlign = 16;

inline std::size_t row_floats(std::size_t xsize) { return ((xsize + kRowAlign - 1) / kRowAlign + 1) * kRowAlign; }

struct ButteraugliParams {
    float hf_asymmetry = 1.0f;     // multiplier for new HF artifacts against blurred-away features
    float xmul = 1.0f;             // multiplier for the X channel's difference
    float intensity_target = 80.0f;  // nits of an input value of 1.0
};

// 5x5 separable blur weights (matches libjxl's WeightsSeparable5: distances 0, 1, 2 repeated 4x).
struct WeightsSeparable5 {
    float horz[3 * 4];
    float vert[3 * 4];
};

// Symmetric Gaussian blur kernel (up to 33 taps) and its pre-normalized left half + center.
struct BlurKernel {
    float taps[33];
    float sk[17];
};

// Reflects out-of-range coordinates with repeated border pixels (-1 -> 0, xsize -> xsize - 1).
inline std::int64_t Mirror(std::int64_t x, const std::int64_t xsize) {
    while (x < 0 || x >= xsize) {
        x = x < 0 ? -x - 1 : 2 * xsize - 1 - x;
    }
    return x;
}

// Zero-padding margins around Malta difference planes so MaltaUnit can run
// vectorized on border pixels without bounds checks (kMaltaLeft keeps row
// start 64-byte aligned).
inline constexpr std::size_t kMaltaLeft = 16;
inline constexpr std::size_t kMaltaMargin = 4;

// Circular row buffer for one plane (row y stored at y % rows). Windowed rings
// mirror their first `copied` slots at offset `rows` so any vertical filter
// window (plus one row for 2-row unrolling) is contiguous in memory.
struct Ring {
    float* data = nullptr;
    std::size_t stride = 0;  // floats per row slot
    std::size_t rows = 0;
    std::size_t copied = 0;

    float* row(std::size_t y) const { return data + y % rows * stride; }
    // Mirrors row y into the trailing shadow area if its slot wraps within `copied`.
    void copy_second(std::size_t y) const {
        if (y % rows < copied) {
            float* const slot = row(y);
            std::memcpy(slot + rows * stride, slot, stride * sizeof(float));
        }
    }
};

// Pipeline stages per resolution level, in dependency order.
enum StageKind : std::uint8_t {
    kStageRgb,         // linear RGB (2x2 downsampled at half-res)
    kStageOpsin,       // OpsinDynamicsImage + LF horizontal blur
    kStageLf,          // SeparateLFAndMF + MF horizontal blur
    kStageMf,          // SeparateMFAndHF + HF horizontal blur
    kStageHf,          // SeparateHFAndUHF + masking horizontal blur
    kStageMaskBlur,    // masking vertical blur
    kStageMaltaDiffs,  // Malta difference planes for both pictures
    kStageCompare,     // DiffmapPsychoImage
    kStageKinds,
};

// Ring groups produced by each stage (per-picture or per-pair).
enum Group : std::uint8_t {
    kRgb, kXyb, kLfh, kLf, kMfRaw, kMfh, kMf, kHfRaw, kHfh, kHf, kUhf, kMh, kBm, kMalta, kMap, kGroups,
};
struct GroupInfo {
    std::uint8_t planes;
    bool per_picture;
    bool windowed;  // read through windows of consecutive rows (Ring::copied)
    StageKind producer;
};
inline constexpr GroupInfo kGroupInfo[kGroups] = {
    {3, true, false, kStageRgb},         // kRgb: linear rgb
    {3, true, false, kStageOpsin},       // kXyb: XYB
    {3, true, true, kStageOpsin},        // kLfh: XYB blurred horizontally for the low frequencies
    {3, true, false, kStageLf},          // kLf: the low frequencies, as vals
    {2, true, false, kStageLf},          // kMfRaw: X and Y less the low frequencies
    {3, true, true, kStageLf},           // kMfh: that blurred horizontally
    {3, true, false, kStageMf},          // kMf: the medium frequencies
    {2, true, false, kStageMf},          // kHfRaw: X and Y less the medium frequencies
    {2, true, true, kStageMf},           // kHfh: that blurred horizontally
    {2, true, false, kStageHf},          // kHf: the high frequencies
    {2, true, false, kStageHf},          // kUhf: the ultra-high frequencies
    {1, true, true, kStageHf},           // kMh: the masking's differences blurred horizontally
    {1, true, false, kStageMaskBlur},    // kBm: the masking's blurred differences
    {6, false, true, kStageMaltaDiffs},  // kMalta: the six Malta differences, with their margins
    {1, false, false, kStageCompare},    // kMap: the half resolution's map
};

// Rings for one resolution level, indexed by [group][picture][plane] (pair groups use picture 0).
// Malta rows are shifted by kMaltaMargin to include the top zero margin.
struct LevelRings {
    std::size_t xsize = 0;
    std::size_t ysize = 0;
    Ring ring[kGroups][2][6];

    const Ring& at(Group group, std::size_t picture, std::size_t plane) const { return ring[group][picture][plane]; }
};

// Shared frame state passed to all stage kernels.
struct StreamFrame {
    LevelRings level[2];  // [0] full-res, [1] half-res
    WeightsSeparable5 opsin_blur;
    BlurKernel lf_blur, mf_blur, hf_blur, mask_blur;  // 33, 15, 7, and 13 taps
    ButteraugliParams params;
    float* map = nullptr;  // full-res output map (`xsize` floats per row)
};

// Max rows processed together by vertical-blur stages (kStageLf..kStageMaskBlur)
// so column strips reuse L1-cached input rows across output rows.
inline constexpr std::size_t kStageChunkRows = 8;

// Returns true for stages that process rows in chunks of up to kStageChunkRows.
constexpr bool stage_in_chunks(StageKind kind) { return kind >= kStageLf && kind <= kStageMaskBlur; }

// Dispatches rows [first, end) of stage `kind` at `level` for `picture` (0 for pair stages)
// to the best available SIMD target in butteraugli_kernels.cpp.
void run_stage_rows(const StreamFrame& frame, StageKind kind, std::size_t level, std::size_t picture,
                    std::size_t first, std::size_t end);

// Scalar fallback for Separable5 when xsize is too narrow for SIMD (butteraugli.cpp).
void slow_separable5_row(const float* const rows[5], std::size_t xsize, const WeightsSeparable5& weights,
                         float* row_out);

}  // namespace vml::butteraugli
