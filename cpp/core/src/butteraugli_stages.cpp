// The stages of the Butteraugli engine (butteraugli_image.h), a row or a few rows at a time: which rows and weights
// each one takes, and the pixels next to the picture's borders. The pixels in between are made by the vector code of
// the CPU's instruction set (butteraugli_kernels.h). Ported from libjxl 0.12's butteraugli.cc (BSD license,
// docs/THIRD_PARTY.md).
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <new>

#include "butteraugli_image.h"
#include "butteraugli_kernels.h"

namespace vml::butteraugli {

const Kernels& kernels_for(SimdLevel level) {
#if defined(_M_X64) || defined(__x86_64__)
    return level == SimdLevel::avx512 ? avx512_kernels : level == SimdLevel::avx2 ? avx2_kernels : sse2_kernels;
#else
    static_cast<void>(level);
    return neon_kernels;
#endif
}

double cube_by_pow(float value) { return std::pow(std::abs(static_cast<double>(value)), 3.0); }

namespace {

// `xsize` rounded up to the longest vectors: the columns the vertical blurs make.
std::size_t vector_columns(std::size_t xsize) { return (xsize + kRowAlign - 1) / kRowAlign * kRowAlign; }

// Thread-local scratch rows, 64-byte aligned.
float* scratch_rows(std::size_t count, std::size_t stride) {
    struct Scratch {
        float* data = nullptr;
        std::size_t floats = 0;
        ~Scratch() { ::operator delete[](data, std::align_val_t{64}); }
    };
    thread_local Scratch scratch;
    const std::size_t floats = count * stride;
    if (scratch.floats < floats) {
        // The new rows before the old ones go: if they cannot be had, the thread
        // keeps a valid block (its destructor frees it) and the error goes up.
        float* const grown = static_cast<float*>(::operator new[](floats * sizeof(float), std::align_val_t{64}));
        std::fill_n(grown, floats, 0.0f);  // the padding never holds NaNs
        ::operator delete[](scratch.data, std::align_val_t{64});
        scratch.data = grown;
        scratch.floats = floats;
    }
    return scratch.data;
}

// The planes one picture's stages read and write at one resolution.
struct PictureRows {
    const LevelRings& level;
    std::size_t picture;
    const Ring& at(Group group, std::size_t plane) const { return level.at(group, picture, plane); }
    float* row(Group group, std::size_t plane, std::size_t y) const { return at(group, plane).row(y); }
};

// ---- The Gaussian blurs: a horizontal pass into rings, then a vertical one across their rows ----

Kernels::Blur blur_of(const Kernels& kernels, std::size_t radius) {
    switch (radius) {
    case 16:
        return kernels.blur_16;
    case 7:
        return kernels.blur_7;
    case 6:
        return kernels.blur_6;
    default:
        return kernels.blur_3;
    }
}

// The taps of a pixel near a border that lie inside [0, size), and the scale that makes up for those outside
// (libjxl's ConvolveBorderColumn): 1 / the sum, in order, of the weights inside.
struct BorderTaps {
    std::size_t first, last;
    const float* weights;  // of the tap at `first`
    float scale;

    BorderTaps(const BlurKernel& kernel, std::size_t at, std::size_t size)
        : first(at < kernel.radius ? 0 : at - kernel.radius),
          last(std::min(size - 1, at + kernel.radius)),
          weights(kernel.taps + (first + kernel.radius - at)) {
        float sum = 0.0f;
        for (std::size_t i = 0; i < count(); ++i)
            sum += weights[i];
        scale = 1.0f / sum;
    }
    std::size_t count() const { return last - first + 1; }
};

// The horizontal pass of row y (`row`) into its slot of `ring`, with zeros in the padding the vertical pass reads.
void blur_horizontally(const Kernels& kernels, const BlurKernel& kernel, const float* row, std::size_t xsize,
                       const Ring& ring, std::size_t y) {
    float* const out = ring.row(y);
    const auto border_pixels = [&](std::size_t begin, std::size_t end) {
        for (std::size_t x = begin; x < end; ++x) {
            const BorderTaps taps(kernel, x, xsize);
            float sum = 0.0f;
            for (std::size_t i = 0; i < taps.count(); ++i)
                sum += row[taps.first + i] * taps.weights[i];
            out[x] = sum * taps.scale;
        }
    };
    // In a row narrower than the kernel every pixel is near a border.
    const std::size_t radius = kernel.radius;
    const std::size_t middle_begin = std::min(radius, xsize);
    const std::size_t middle_end = std::max(middle_begin, xsize > radius ? xsize - radius : 0);
    border_pixels(0, middle_begin);
    if (middle_begin < middle_end) {
        blur_of(kernels, radius).row(row, 1, kernel.sk, middle_end - middle_begin, out + middle_begin);
    }
    border_pixels(middle_end, xsize);
    std::fill(out + xsize, out + vector_columns(xsize), 0.0f);
    ring.copy_second(y);
}

// Rows [y0, y1) of a chunk of a stage.
struct ChunkRows {
    float* rows[kStageChunkRows];

    ChunkRows(const Ring& ring, std::size_t y0, std::size_t y1) {
        for (std::size_t y = y0; y < y1; ++y)
            rows[y - y0] = ring.row(y);
    }
    // Rows `stride` apart from `first` instead (a thread's scratch rows).
    ChunkRows(float* first, std::size_t stride, std::size_t count) {
        for (std::size_t i = 0; i < count; ++i)
            rows[i] = first + i * stride;
    }
};

// The vertical pass of rows [y0, y1) from `ring`'s rows y - radius to y + radius of the horizontal pass.
void blur_vertically(const Kernels& kernels, const BlurKernel& kernel, const Ring& ring, std::size_t y0, std::size_t y1,
                     const LevelRings& level, const ChunkRows& outs) {
    const std::size_t columns = vector_columns(level.xsize);
    const std::size_t ysize = level.ysize;
    const std::size_t radius = kernel.radius;
    const auto border_row = [&](std::size_t y) {
        const BorderTaps taps(kernel, y, ysize);
        const float* rows[kMaxTaps];
        for (std::size_t i = 0; i < taps.count(); ++i)
            rows[i] = ring.row(taps.first + i);
        kernels.weighted_rows(rows, taps.weights, taps.count(), taps.scale, columns, outs.rows[y - y0]);
    };
    const std::size_t middle_y0 = std::clamp(radius, y0, y1);
    const std::size_t middle_y1 = std::clamp(ysize > radius ? ysize - radius : 0, middle_y0, y1);
    for (std::size_t y = y0; y < middle_y0; ++y)
        border_row(y);
    // In strips, so that the input rows of one output row are still in the L1 cache for the next one. Away from the
    // borders those rows lie one stride apart (Ring).
    constexpr std::size_t strip = 128;  // 512 bytes of each row
    const Kernels::Blur blur = blur_of(kernels, radius);
    const auto stride = static_cast<std::ptrdiff_t>(ring.stride);
    for (std::size_t x = 0; x < columns; x += strip) {
        const std::size_t width = std::min(strip, columns - x);
        std::size_t y = middle_y0;
        for (; y + 2 <= middle_y1; y += 2) {
            blur.two_rows(ring.row(y - radius) + x, stride, kernel.sk, width, outs.rows[y - y0] + x,
                          outs.rows[y + 1 - y0] + x);
        }
        if (y < middle_y1)
            blur.row(ring.row(y - radius) + x, stride, kernel.sk, width, outs.rows[y - y0] + x);
    }
    for (std::size_t y = middle_y1; y < y1; ++y)
        border_row(y);
}

// ---- The stages of one picture ----

// kStageOpsin: libjxl's OpsinDynamicsImage of row y (its 5x5 blur of each
// rgb plane, then the conversion), then the horizontal pass of the low
// frequencies' blur of each XYB plane.
void opsin_row(const StreamFrame& frame, const PictureRows& p, std::size_t y) {
    const std::size_t xsize = p.level.xsize;
    const auto ysize = static_cast<std::int64_t>(p.level.ysize);
    const std::size_t stride = p.at(kRgb, 0).stride;
    float* const scratch = scratch_rows(3, stride);
    float* const blurred[3] = {scratch, scratch + stride, scratch + 2 * stride};
    for (std::size_t c = 0; c < 3; ++c) {
        const float* rows[5];
        for (std::int64_t dy = -2; dy <= 2; ++dy) {
            rows[dy + 2] = p.row(kRgb, c, static_cast<std::size_t>(Mirror(static_cast<std::int64_t>(y) + dy, ysize)));
        }
        frame.kernels->blur_5x5(rows, frame.opsin_blur.data(), xsize, blurred[c]);
    }
    const float* const rgb[3] = {p.row(kRgb, 0, y), p.row(kRgb, 1, y), p.row(kRgb, 2, y)};
    float* const xyb[3] = {p.row(kXyb, 0, y), p.row(kXyb, 1, y), p.row(kXyb, 2, y)};
    frame.kernels->opsin(rgb, blurred, frame.params.intensity_target, xsize, xyb);
    for (std::size_t c = 0; c < 3; ++c) {
        blur_horizontally(*frame.kernels, frame.lf_blur, xyb[c], xsize, p.at(kLfh, c), y);
    }
}

// The next three stages first blur all their rows vertically, then do the rest row by row.

// kStageLf: libjxl's SeparateLFAndMF for rows [y0, y1), then the horizontal pass of mf's blur. The blue mf is needed
// only by that pass.
void lf_rows(const StreamFrame& frame, const PictureRows& p, std::size_t y0, std::size_t y1) {
    for (std::size_t c = 0; c < 3; ++c) {
        blur_vertically(*frame.kernels, frame.lf_blur, p.at(kLfh, c), y0, y1, p.level, ChunkRows(p.at(kLf, c), y0, y1));
    }
    float* const blue_mf = scratch_rows(1, p.at(kLf, 0).stride);
    for (std::size_t y = y0; y < y1; ++y) {
        const float* const xyb[3] = {p.row(kXyb, 0, y), p.row(kXyb, 1, y), p.row(kXyb, 2, y)};
        float* const lf[3] = {p.row(kLf, 0, y), p.row(kLf, 1, y), p.row(kLf, 2, y)};
        float* const mf[3] = {p.row(kMfRaw, 0, y), p.row(kMfRaw, 1, y), blue_mf};
        frame.kernels->split_low(xyb, lf, mf, p.level.xsize);
        for (std::size_t c = 0; c < 3; ++c) {
            blur_horizontally(*frame.kernels, frame.mf_blur, mf[c], p.level.xsize, p.at(kMfh, c), y);
        }
    }
}

// kStageMf: libjxl's SeparateMFAndHF for rows [y0, y1) (the blue mf is just the blurred one), then the horizontal pass
// of hf's blur.
void mf_rows(const StreamFrame& frame, const PictureRows& p, std::size_t y0, std::size_t y1) {
    const std::size_t stride = p.at(kMf, 0).stride;
    const std::size_t count = y1 - y0;
    float* const scratch = scratch_rows(2 * count, stride);
    const ChunkRows blurred[2] = {{scratch, stride, count}, {scratch + count * stride, stride, count}};
    for (std::size_t c = 0; c < 3; ++c) {
        blur_vertically(*frame.kernels, frame.mf_blur, p.at(kMfh, c), y0, y1, p.level,
                        c < 2 ? blurred[c] : ChunkRows(p.at(kMf, 2), y0, y1));
    }
    for (std::size_t y = y0; y < y1; ++y) {
        const float* const raw[2] = {p.row(kMfRaw, 0, y), p.row(kMfRaw, 1, y)};
        const float* const smooth[2] = {blurred[0].rows[y - y0], blurred[1].rows[y - y0]};
        float* const mf[2] = {p.row(kMf, 0, y), p.row(kMf, 1, y)};
        float* const hf[2] = {p.row(kHfRaw, 0, y), p.row(kHfRaw, 1, y)};
        frame.kernels->split_medium(raw, smooth, mf, hf, p.level.xsize);
        for (std::size_t c = 0; c < 2; ++c) {
            blur_horizontally(*frame.kernels, frame.hf_blur, hf[c], p.level.xsize, p.at(kHfh, c), y);
        }
    }
}

// kStageHf: libjxl's SeparateHFAndUHF for rows [y0, y1), then the masking's input and the horizontal pass of its blur.
// Only X and Y take part in the masking: blue counts little at high frequencies.
void hf_rows(const StreamFrame& frame, const PictureRows& p, std::size_t y0, std::size_t y1) {
    const std::size_t stride = p.at(kHf, 0).stride;
    const std::size_t count = y1 - y0;
    float* const scratch = scratch_rows(2 * count, stride);
    const ChunkRows blurred[2] = {{scratch, stride, count}, {scratch + count * stride, stride, count}};
    for (std::size_t c = 0; c < 2; ++c) {
        blur_vertically(*frame.kernels, frame.hf_blur, p.at(kHfh, c), y0, y1, p.level, blurred[c]);
    }
    for (std::size_t y = y0; y < y1; ++y) {
        const float* const raw[2] = {p.row(kHfRaw, 0, y), p.row(kHfRaw, 1, y)};
        const float* const smooth[2] = {blurred[0].rows[y - y0], blurred[1].rows[y - y0]};
        float* const hf[2] = {p.row(kHf, 0, y), p.row(kHf, 1, y)};
        float* const uhf[2] = {p.row(kUhf, 0, y), p.row(kUhf, 1, y)};
        float* const masking = blurred[0].rows[y - y0];  // over the blurred X, as it is read
        frame.kernels->split_high(raw, smooth, hf, uhf, masking, p.level.xsize);
        blur_horizontally(*frame.kernels, frame.mask_blur, masking, p.level.xsize, p.at(kMh, 0), y);
    }
}

// kStageMaskBlur: the vertical pass of the masking's blur, rows [y0, y1).
void mask_blur_rows(const StreamFrame& frame, const PictureRows& p, std::size_t y0, std::size_t y1) {
    blur_vertically(*frame.kernels, frame.mask_blur, p.at(kMh, 0), y0, y1, p.level, ChunkRows(p.at(kBm, 0), y0, y1));
}

// ---- The comparison of the two pictures ----

// The weights of the per-band differences (libjxl's, as it names them).
constexpr double wMfMalta = 37.0819870399;
constexpr double norm1Mf = 130262059.556;
constexpr double wMfMaltaX = 8246.75321353;
constexpr double norm1MfX = 1009002.70582;
constexpr double wHfMalta = 18.7237414387;
constexpr double norm1Hf = 4498534.45232;
constexpr double wHfMaltaX = 6923.99476109;
constexpr double norm1HfX = 8051.15833247;
constexpr double wUhfMalta = 1.10039032555;
constexpr double norm1Uhf = 71.7800275169;
constexpr double wUhfMaltaX = 173.5;
constexpr double norm1UhfX = 5.0;
constexpr double wmul[9] = {
    400.0, 1.50815703118, 0, 2150.0, 10.6195433239, 16.2176043152, 29.2353797994, 0.844626970982, 0.703646627719,
};

// The six Malta differences, in the order their sums are added to the AC
// differences: the band and channel compared, the kernel, and the AC plane
// they go to.
struct MaltaBand {
    Group group;
    std::size_t channel;
    bool lf;  // MaltaUnitLF, else MaltaUnit
    std::size_t ac;
};
constexpr MaltaBand kMaltaBands[6] = {
    {kUhf, 1, false, 1}, {kUhf, 0, false, 0}, {kHf, 1, true, 1},
    {kHf, 0, true, 0},   {kMf, 1, true, 1},   {kMf, 0, true, 0},
};

// libjxl's weights of the Malta difference `band` (DiffmapPsychoImage, MaltaDiffMapT).
struct MaltaWeights {
    float norm1, norm2_0gt1, norm2_0lt1;

    MaltaWeights(std::size_t band, float hf_asymmetry) {
        double w_0gt1 = 0.0, w_0lt1 = 0.0, norm = 0.0;
        const auto set = [&](double weight, double asymmetry, double norm_of_band) {
            w_0gt1 = weight * asymmetry;
            w_0lt1 = weight / asymmetry;
            norm = norm_of_band;
        };
        switch (band) {
        case 0:
            set(wUhfMalta, hf_asymmetry, norm1Uhf);
            break;
        case 1:
            set(wUhfMaltaX, hf_asymmetry, norm1UhfX);
            break;
        case 2:
            set(wHfMalta, std::sqrt(hf_asymmetry), norm1Hf);
            break;
        case 3:
            set(wHfMaltaX, std::sqrt(hf_asymmetry), norm1HfX);
            break;
        case 4:
            set(wMfMalta, 1.0, norm1Mf);
            break;
        default:
            set(wMfMaltaX, 1.0, norm1MfX);
            break;
        }
        constexpr float kWeight0 = 0.5f;
        constexpr float kWeight1 = 0.33f;
        constexpr double len = 3.75;
        const double mulli = kMaltaBands[band].lf ? 0.611612573796 : 0.39905817637;
        const double w_pre0gt1 = mulli * std::sqrt(kWeight0 * w_0gt1) / (len * 2 + 1);
        const double w_pre0lt1 = mulli * std::sqrt(kWeight1 * w_0lt1) / (len * 2 + 1);
        norm1 = static_cast<float>(norm);
        norm2_0gt1 = static_cast<float>(w_pre0gt1 * norm);
        norm2_0lt1 = static_cast<float>(w_pre0lt1 * norm);
    }
};

// kStageMaltaDiffs: row `at` of the six Malta difference rings (libjxl's MaltaDiffMapT). The rows of the margin above
// and below the picture are zeros, as are the columns of the margin beside it.
void malta_differences_row(const StreamFrame& frame, const LevelRings& level, std::size_t at) {
    const std::size_t xsize = level.xsize;
    const bool in_picture = at >= kMaltaMargin && at < level.ysize + kMaltaMargin;
    for (std::size_t band = 0; band < std::size(kMaltaBands); ++band) {
        const Ring& ring = level.at(kMalta, 0, band);
        if (in_picture) {
            const MaltaBand& b = kMaltaBands[band];
            const MaltaWeights weights(band, frame.params.hf_asymmetry);
            const std::size_t y = at - kMaltaMargin;
            float* const out = ring.row(at) + kMaltaLeft;
            frame.kernels->malta_differences(level.at(b.group, 0, b.channel).row(y),
                                             level.at(b.group, 1, b.channel).row(y), weights.norm1, weights.norm2_0gt1,
                                             weights.norm2_0lt1, xsize, out);
            std::fill_n(out - kMaltaMargin, kMaltaMargin, 0.0f);
            std::fill_n(out + xsize, kMaltaMargin, 0.0f);
        } else {
            std::fill_n(ring.row(at), ring.stride, 0.0f);
        }
        ring.copy_second(at);
    }
}

// libjxl's FuzzyErosion for row y of `ring`. `outside`: a row of infinity, which is never among the smallest values.
void fuzzy_erosion_row(const Kernels& kernels, const Ring& ring, std::size_t y, const LevelRings& level,
                       const float* outside, float* out) {
    constexpr std::size_t step = 3;  // from a pixel to its neighbours
    const std::size_t xsize = level.xsize;
    const float* const rows[3] = {y >= step ? ring.row(y - step) : outside, ring.row(y),
                                  y + step < level.ysize ? ring.row(y + step) : outside};
    kernels.fuzzy_erosion(rows[0] + step, rows[1] + step, rows[2] + step, xsize - 2 * step, out + step);
    // The first and last pixels, whose neighbours on one side are outside: from copies with infinity there.
    for (const std::size_t begin : {std::size_t{0}, xsize - step}) {
        float copies[3][step + kRowAlign + step];
        float made[kRowAlign];
        for (std::size_t r = 0; r < 3; ++r) {
            std::fill(std::begin(copies[r]), std::end(copies[r]), std::numeric_limits<float>::infinity());
            for (std::size_t i = 0; i < 3 * step; ++i) {
                if (begin + i >= step && begin + i - step < xsize)
                    copies[r][i] = rows[r][begin + i - step];
            }
        }
        kernels.fuzzy_erosion(copies[0] + step, copies[1] + step, copies[2] + step, step, made);
        std::copy_n(made, step, out + begin);
    }
}

// kStageCompare: libjxl's DiffmapPsychoImage for row y. Every difference
// lands in each pixel in libjxl's order: the DC differences (set), then per
// AC plane the Malta sums, the L2 differences and, for Y, the mask's; then
// the mask (libjxl's Mask: FuzzyErosion of the reference's blurred masking
// differences) and the combination into the map's row.
void compare_row(const StreamFrame& frame, std::size_t level_index, std::size_t y) {
    const Kernels& kernels = *frame.kernels;
    const LevelRings& level = frame.level[level_index];
    const std::size_t xsize = level.xsize;
    const std::size_t stride = level.at(kLf, 0, 0).stride;
    const double hf_asymmetry = frame.params.hf_asymmetry;
    float* const scratch = scratch_rows(8, stride);
    float* const dc[3] = {scratch, scratch + stride, scratch + 2 * stride};
    float* const ac[3] = {scratch + 3 * stride, scratch + 4 * stride, scratch + 5 * stride};
    float* const mask = scratch + 6 * stride;
    float* const outside = scratch + 7 * stride;
    const auto row = [&](Group group, std::size_t picture, std::size_t plane) {
        return level.at(group, picture, plane).row(y);
    };

    for (std::size_t c = 0; c < 3; ++c) {
        kernels.set_squared_difference(row(kLf, 0, c), row(kLf, 1, c), static_cast<float>(wmul[6 + c]), xsize, dc[c]);
        std::fill_n(ac[c], stride, 0.0f);
    }
    for (std::size_t band = 0; band < std::size(kMaltaBands); ++band) {
        const Ring& ring = level.at(kMalta, 0, band);
        // Rows y to y + 2 * kMaltaMargin of the margined differences, around the
        // picture's row y.
        const float* const center = ring.row(y) + kMaltaMargin * ring.stride + kMaltaLeft;
        const Kernels::Malta add_malta = kMaltaBands[band].lf ? kernels.add_malta_lf : kernels.add_malta;
        add_malta(center, static_cast<std::ptrdiff_t>(ring.stride), xsize, ac[kMaltaBands[band].ac]);
    }
    for (std::size_t c = 0; c < 3; ++c) {
        if (c < 2) {  // no blue-channel error at high frequencies
            const auto weight_0gt1 = static_cast<float>(wmul[c] * hf_asymmetry);
            const auto weight_0lt1 = static_cast<float>(wmul[c] / hf_asymmetry);
            kernels.add_asymmetric_difference(row(kHf, 0, c), row(kHf, 1, c), static_cast<float>(weight_0gt1 * 0.8),
                                              static_cast<float>(weight_0lt1 * 0.8), xsize, ac[c]);
        }
        kernels.add_squared_difference(row(kMf, 0, c), row(kMf, 1, c), static_cast<float>(wmul[3 + c]), xsize, ac[c]);
    }

    std::fill_n(outside, stride, std::numeric_limits<float>::infinity());
    fuzzy_erosion_row(kernels, level.at(kBm, 0, 0), y, level, outside, mask);
    kernels.add_masking_difference(row(kBm, 0, 0), row(kBm, 1, 0), xsize, ac[1]);
    float* const out = level_index == 0 ? frame.map + y * xsize : row(kMap, 0, 0);
    kernels.combine(mask, dc, ac, frame.params.xmul, xsize, out);
}

}  // namespace

void run_stage_rows(const StreamFrame& frame, StageKind kind, std::size_t level, std::size_t picture, std::size_t first,
                    std::size_t end) {
    const PictureRows p{frame.level[level], picture};
    switch (kind) {
    case kStageLf:
        lf_rows(frame, p, first, end);
        return;
    case kStageMf:
        mf_rows(frame, p, first, end);
        return;
    case kStageHf:
        hf_rows(frame, p, first, end);
        return;
    case kStageMaskBlur:
        mask_blur_rows(frame, p, first, end);
        return;
    default:
        break;
    }
    for (std::size_t y = first; y < end; ++y) {
        switch (kind) {
        case kStageOpsin:
            opsin_row(frame, p, y);
            break;
        case kStageMaltaDiffs:
            malta_differences_row(frame, frame.level[level], y);
            break;
        case kStageCompare:
            compare_row(frame, level, y);
            break;
        default:
            break;  // the rgb rows are the engine's
        }
    }
}

}  // namespace vml::butteraugli
