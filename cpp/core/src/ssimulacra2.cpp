// Streaming SSIMULACRA2 engine (ssimulacra2.h), ported from libjxl 0.12's
// tools/ssimulacra2.cc (BSD license, docs/THIRD_PARTY.md).
//
// libjxl evaluates up to 6 halving scales (downsampled in linear sRGB). At each scale it
// converts both images to XYB, applies a recursive Gaussian blur to five planes per channel
// (the two images, their squares, and their product), and accumulates an SSIM map and two
// edge maps.
//
// Like Butteraugli (butteraugli.cpp), this engine streams all scales top-to-bottom in row
// bands across worker threads. Each scale has three stages:
//   1. Row stage: linear RGB (or 2x2 downsample), XYB, products, and horizontal blurs.
//   2. Column stage: vertical blur in column strips (row n depends on rows n - 6 and n + 4).
//   3. Sum stage: SSIM and edge map accumulation.
// Every stage in step k reads only rows produced in earlier steps, so tasks within a step
// run in any order on any thread while ring buffers retain only live rows. Each sum task
// walks its rows sequentially so floating-point addition matches libjxl's pixel order and
// scores are thread-count independent.
#include "vml/ssimulacra2.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <new>
#include <utility>

#include "row_pool.h"
#include "ssimulacra2_kernels.h"

namespace vml {

const ssimulacra2_kernels::Kernels& ssimulacra2_kernels::kernels_for(SimdLevel level) {
#if defined(_M_X64) || defined(__x86_64__)
    return level == SimdLevel::sse2 ? sse2_kernels : avx2_kernels;
#else
    static_cast<void>(level);
    return neon_kernels;
#endif
}

namespace {

constexpr std::size_t kMaxScales = 6;
constexpr std::size_t kChannels = 3;
constexpr std::size_t kPictures = 2;  // 0 = source, 1 = test
// Vertical blur output row n reads horizontally blurred rows n - 6 and n + 4 (radius 5).
constexpr std::int64_t kBlurAbove = 6;
constexpr std::int64_t kBlurBelow = 4;
constexpr std::size_t kColumnStateRows = 6;  // State rows for blur_column_steps

// Blurred planes per channel (libjxl's mu1, mu2, sigma1_sq, sigma2_sq, sigma12):
// edge maps use the first two; the SSIM map uses all five.
enum Quantity { kMu1, kMu2, kSigma11, kSigma22, kSigma12, kQuantities };

constexpr float kC2 = 0.0009f;

// Final score weights (Msssim::Score): indexed by channel, scale, norm (mean, 4-norm),
// and term (SSIM, ringing, blurring).
constexpr double kWeights[108] = {
    0.0, 0.0007376606707406586, 0.0, 0.0, 0.0007793481682867309, 0.0,
    0.0, 0.0004371155730107379, 0.0, 1.1041726426657346, 0.00066284834129271, 0.00015231632783718752,
    0.0, 0.0016406437456599754, 0.0, 1.8422455520539298, 11.441172603757666, 0.0,
    0.0007989109436015163, 0.000176816438078653, 0.0, 1.8787594979546387, 10.94906990605142, 0.0,
    0.0007289346991508072, 0.9677937080626833, 0.0, 0.00014003424285435884, 0.9981766977854967, 0.00031949755934435053,
    0.0004550992113792063, 0.0, 0.0, 0.0013648766163243398, 0.0, 0.0,
    0.0, 0.0, 0.0, 7.466890328078848, 0.0, 17.445833984131262,
    0.0006235601634041466, 0.0, 0.0, 6.683678146179332, 0.00037724407979611296, 1.027889937768264,
    225.20515300849274, 0.0, 0.0, 19.213238186143016, 0.0011401524586618361, 0.001237755635509985,
    176.39317598450694, 0.0, 0.0, 24.43300999870476, 0.28520802612117757, 0.0004485436923833408,
    0.0, 0.0, 0.0, 34.77906344483772, 44.835625328877896, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0008680556573291698, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0005313191874358747, 0.0, 0.00016533814161379112, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0004179171803251336, 0.0017290828234722833, 0.0,
    0.0020827005846636437, 0.0, 0.0, 8.826982764996862, 23.19243343998926, 0.0,
    95.1080498811086, 0.9863978034400682, 0.9834382792465353, 0.0012286405048278493, 171.2667255897307, 0.9807858872435379,
    0.0, 0.0, 0.0, 0.0005130064588990679, 0.0, 0.00010854057858411537,
};

// libjxl's opsin absorbance matrix and bias (lib/jxl/cms/opsin_params.h), kept in float.
constexpr float kM02 = 0.078f;
constexpr float kM00 = 0.30f;
constexpr float kM01 = 1.0f - kM02 - kM00;
constexpr float kM12 = 0.078f;
constexpr float kM10 = 0.23f;
constexpr float kM11 = 1.0f - kM12 - kM10;
constexpr float kM20 = 0.24342268924547819f;
constexpr float kM21 = 0.20476744424496821f;
constexpr float kM22 = 1.0f - kM20 - kM21;
constexpr float kOpsinMatrix[9] = {kM00, kM01, kM02, kM10, kM11, kM12, kM20, kM21, kM22};
constexpr float kOpsinBias = 0.0037930732552754493f;
// -cbrtf(kOpsinBias), matching libjxl's tools.
constexpr float kNegCbrtOpsinBias = -0x1.3f64ecp-3f;

// Matches libjxl's ComputePremulAbsorb: scales the opsin matrix by intensity_target.
std::array<float, 11> opsin_constants(float intensity_target) {
    const float scale = intensity_target / 255.0f;
    std::array<float, 11> constants{};
    for (std::size_t i = 0; i < 9; ++i) constants[i] = kOpsinMatrix[i] * scale;
    constants[9] = kOpsinBias;
    constants[10] = kNegCbrtOpsinBias;
    return constants;
}

// Pads row widths to multiples of 16 floats (1 AVX-512 / 4 NEON vectors, 64-byte aligned).
std::size_t padded_width(std::size_t width) { return (width + 15) / 16 * 16; }

struct AlignedDelete {
    void operator()(float* rows) const { ::operator delete[](rows, std::align_val_t{64}); }
};
using AlignedRows = std::unique_ptr<float[], AlignedDelete>;

// Allocates `count` zero-initialized, 64-byte-aligned floats so row padding stays zero.
AlignedRows allocate_floats(std::size_t count) {
    auto* rows = static_cast<float*>(::operator new[](count * sizeof(float), std::align_val_t{64}));
    std::fill_n(rows, count, 0.0f);
    return AlignedRows(rows);
}

// Matches libjxl's Downsample(in, 2, 2) for one output row, summing the 2x2 block in the
// same order from 0 and duplicating the last row or column on odd dimensions.
void downsample_row(const float* upper, const float* lower, std::size_t in_width, float* out,
                    std::size_t out_width) {
    for (std::size_t ox = 0; ox < out_width; ++ox) {
        const std::size_t x0 = 2 * ox;
        const std::size_t x1 = std::min(2 * ox + 1, in_width - 1);
        float sum = 0.0f;
        sum += upper[x0];
        sum += upper[x1];
        sum += lower[x0];
        sum += lower[x1];
        out[ox] = sum * 0.25f;
    }
}

// ---- Schedule ----

// Per-scale stages: row processing (linear, XYB, products, horizontal blur),
// vertical blur in column strips, and map summation.
enum StageKind { kRowStage, kColumnStage, kSumStage, kStageKinds };
constexpr std::size_t kStages = kMaxScales * kStageKinds;
constexpr std::size_t stage_of(std::size_t scale, StageKind kind) { return scale * kStageKinds + kind; }

// The vertical blur runs height + 4 steps: step m produces output row m - 4 (the first 4
// steps only warm up the recursive filter) from horizontally blurred rows m (zeros past
// the bottom edge) and m - 10 (starting at output row 6).
constexpr std::int64_t kWarmUpSteps = kBlurBelow;
constexpr std::int64_t kTopBehind = kBlurAbove + kBlurBelow;

// Ring buffers written by each scale's stages: linear RGB (read by the next scale),
// XYB, horizontal blur, and vertical blur.
enum Group { kLinear, kXyb, kHorizontal, kVertical, kGroups };

// Dependency pattern from a consumer row to its producer rows.
enum class Reach : std::uint8_t {
    kSame,       // Row y reads row y.
    kSubsample,  // Next scale's row y reads rows 2y and 2y + 1 (clamped).
    kColumn,     // Vertical blur step m reads rows m - 10 and m (clamped).
    kBlurred,    // Sum row n reads vertical blur step n + 4.
};

struct Edge {
    std::size_t consumer;
    std::size_t producer;
    Reach reach;
    Group group;  // Producer ring buffer read by this edge
};

// Returns the highest producer row index read by consumer row y.
std::int64_t last_read(Reach reach, std::int64_t y, std::int64_t producer_rows) {
    switch (reach) {
    case Reach::kSame: return y;
    case Reach::kSubsample: return std::min(2 * y + 1, producer_rows - 1);
    case Reach::kColumn: return std::min(y, producer_rows - 1);
    case Reach::kBlurred: return y + kWarmUpSteps;
    }
    return y;
}

// Returns the highest consumer row index that reads producer row j.
std::int64_t last_reader(Reach reach, std::int64_t j, std::int64_t consumer_rows) {
    switch (reach) {
    case Reach::kSame: return std::min(j, consumer_rows - 1);
    case Reach::kSubsample: return std::min(j / 2, consumer_rows - 1);
    case Reach::kColumn: return std::min(j + kTopBehind, consumer_rows - 1);
    case Reach::kBlurred: return std::clamp<std::int64_t>(j - kWarmUpSteps, 0, consumer_rows - 1);
    }
    return j;
}

// Number of producer rows read simultaneously by one consumer row (minimum ring slots).
std::int64_t window_rows(Reach reach) {
    switch (reach) {
    case Reach::kSubsample: return 2;
    case Reach::kColumn: return kTopBehind + 1;
    default: return 1;
    }
}

// Ceiling division n / d for d > 0 and any signed n.
std::int64_t ceil_div(std::int64_t n, std::int64_t d) { return n >= 0 ? (n + d - 1) / d : -(-n / d); }

// Step schedule matching Butteraugli (butteraugli.cpp): every row produced in step k reads
// only rows from steps < k, allowing lock-free parallel execution within a step, and each
// ring retains a row until after its last reader's step. Rows are mapped to full-res coordinates
// (scale s has pitch 2^s); stage s runs rows in [k * band - lag, (k + 1) * band - lag) at step k.
struct Schedule {
    std::size_t scales = 0;
    std::int64_t band = 1;
    std::int64_t rows[kStages] = {};
    std::int64_t pitch[kStages] = {};
    std::int64_t lag[kStages] = {};
    std::int64_t steps = 0;
    std::size_t ring_rows[kMaxScales][kGroups] = {};

    std::int64_t step_of(std::size_t stage, std::int64_t row) const {
        return (row * pitch[stage] + lag[stage]) / band;
    }
    // First row produced by `stage` in step k or later.
    std::int64_t first_row(std::size_t stage, std::int64_t k) const {
        return std::clamp<std::int64_t>(ceil_div(k * band - lag[stage], pitch[stage]), 0, rows[stage]);
    }
};

// Chooses full-res rows per step for `threads` and `width` (coarser scales scale down
// proportionally). Single-threaded runs use 1 row/step to stay L1/L2-resident (~25% faster
// than 64 rows). Multi-threaded runs target ~16 rows of 4K pixels to fit in LLC (on 12
// threads of a Core Ultra 9 285K, 4K took 2.0x CPU time at 64 rows and 1.2x at 32 or 8;
// 12-24 matched 16; 1080p plateaued at 16-64). Builds with VML_SSIMULACRA2_BAND_FROM_ENV
// allow overriding via VML_SSIMULACRA2_BAND to verify score invariance.
std::int64_t band_rows(std::size_t threads, std::size_t width) {
    constexpr std::size_t kBandPixels = 16 * 3840;
    const auto rows_for_width = static_cast<std::int64_t>(kBandPixels / std::max<std::size_t>(width, 1));
    const std::int64_t kBandRows = threads > 1 ? std::clamp<std::int64_t>(rows_for_width, 8, 64) : 1;
#if defined(VML_SSIMULACRA2_BAND_FROM_ENV) && defined(_WIN32)
    char* text = nullptr;
    std::size_t length = 0;
    if (_dupenv_s(&text, &length, "VML_SSIMULACRA2_BAND") == 0 && text != nullptr) {
        const long value = std::strtol(text, nullptr, 10);
        std::free(text);
        if (value >= 1 && value <= 1024) return value;
    }
#endif
    return kBandRows;
}

// ---- Scales ----

// Circular buffer of rows; row y is stored in slot y % rows.
struct Ring {
    float* data = nullptr;
    std::size_t rows = 0;
    std::size_t stride = 0;

    float* row(std::int64_t y) const { return data + static_cast<std::size_t>(y) % rows * stride; }
};

// Ring buffers and accumulated sums for one pyramid scale.
struct Scale {
    std::size_t width = 0;
    std::size_t height = 0;
    std::size_t stride = 0;  // Floats per row (padded)
    bool ssim_map[kChannels] = {};
    bool edge_maps[kChannels] = {};

    Ring linear[kPictures][kChannels];
    Ring xyb[kPictures][kChannels];
    Ring horizontal[kChannels][kQuantities];  // Horizontally blurred planes
    Ring vertical[kChannels][kQuantities];    // Vertically blurred planes, indexed by blur step
    float* column_state[kChannels][kQuantities] = {};  // 6 state rows per column strip for blur_column_steps
    float* zeros = nullptr;

    double ssim_sums[kChannels][2] = {};
    double edge_sums[kChannels][4] = {};

    bool uses(std::size_t c, std::size_t q) const {
        return q <= kMu2 ? ssim_map[c] || edge_maps[c] : ssim_map[c];
    }
    bool blurs(std::size_t c) const { return uses(c, kMu1); }
    bool any_edge_maps() const { return edge_maps[0] || edge_maps[1] || edge_maps[2]; }
    bool any_blurs() const { return blurs(0) || blurs(1) || blurs(2); }
};

// Builds the pyramid scales libjxl evaluates (halving while the previous scale is at least
// 8x8), enabling only the maps required by `terms`.
std::vector<Scale> scales_for(std::size_t width, std::size_t height, Ssimulacra2::Terms terms) {
    std::vector<Scale> scales;
    std::size_t checked_width = width, checked_height = height;
    for (std::size_t s = 0; s < kMaxScales; ++s) {
        if (checked_width < 8 || checked_height < 8) break;
        Scale scale;
        scale.width = width;
        scale.height = height;
        scale.stride = padded_width(width);
        scales.push_back(scale);
        checked_width = width;
        checked_height = height;
        width = (width + 1) / 2;
        height = (height + 1) / 2;
    }
    // Match Msssim::Score weight order: channel, then computed scale, then norm.
    for (std::size_t s = 0; s < scales.size(); ++s) {
        for (std::size_t c = 0; c < kChannels; ++c) {
            const double* weight = &kWeights[(c * scales.size() + s) * 6];
            scales[s].ssim_map[c] = terms == Ssimulacra2::Terms::all || weight[0] != 0.0 || weight[3] != 0.0;
            scales[s].edge_maps[c] = terms == Ssimulacra2::Terms::all || weight[1] != 0.0 || weight[2] != 0.0 ||
                                     weight[4] != 0.0 || weight[5] != 0.0;
        }
    }
    return scales;
}

std::vector<Edge> make_edges(const std::vector<Scale>& scales) {
    std::vector<Edge> edges;
    for (std::size_t s = 0; s < scales.size(); ++s) {
        const std::size_t rows = stage_of(s, kRowStage);
        if (s > 0) edges.push_back({rows, stage_of(s - 1, kRowStage), Reach::kSubsample, kLinear});
        if (!scales[s].any_blurs()) continue;
        const std::size_t columns = stage_of(s, kColumnStage);
        const std::size_t sums = stage_of(s, kSumStage);
        edges.push_back({columns, rows, Reach::kColumn, kHorizontal});
        edges.push_back({sums, columns, Reach::kBlurred, kVertical});
        if (scales[s].any_edge_maps()) edges.push_back({sums, rows, Reach::kSame, kXyb});
    }
    return edges;
}

Schedule make_schedule(const std::vector<Scale>& scales, std::int64_t band) {
    Schedule schedule;
    schedule.scales = scales.size();
    for (std::size_t s = 0; s < scales.size(); ++s) {
        const auto height = static_cast<std::int64_t>(scales[s].height);
        const std::int64_t rows[kStageKinds] = {height, height + kWarmUpSteps, height};
        for (std::size_t kind = 0; kind < kStageKinds; ++kind) {
            const std::size_t stage = stage_of(s, static_cast<StageKind>(kind));
            schedule.rows[stage] = rows[kind];
            schedule.pitch[stage] = std::int64_t{1} << s;
        }
    }
    schedule.band = band;
    const std::vector<Edge> edges = make_edges(scales);
    const std::size_t stages = scales.size() * kStageKinds;

    // Compute stage lags in topological order (producers precede consumers) so every
    // input row a consumer reads is produced in an earlier step.
    for (std::size_t c = 0; c < stages; ++c) {
        std::int64_t lag = 0;
        for (const Edge& e : edges) {
            if (e.consumer != c) continue;
            for (std::int64_t y = 0; y < schedule.rows[c]; ++y) {
                const std::int64_t made =
                    schedule.step_of(e.producer, last_read(e.reach, y, schedule.rows[e.producer]));
                lag = std::max(lag, (made + 1) * band - y * schedule.pitch[c]);
            }
        }
        schedule.lag[c] = lag;
    }
    for (std::size_t stage = 0; stage < stages; ++stage) {
        schedule.steps = std::max(schedule.steps, schedule.step_of(stage, schedule.rows[stage] - 1) + 1);
    }

    // Size each ring so row j is never overwritten until after its last consumer step,
    // while holding at least one step's output and any simultaneous consumer window.
    const StageKind producer_of[kGroups] = {kRowStage, kRowStage, kRowStage, kColumnStage};
    for (std::size_t s = 0; s < scales.size(); ++s) {
        for (std::size_t g = 0; g < kGroups; ++g) {
            const std::size_t p = stage_of(s, producer_of[g]);
            std::int64_t ring = ceil_div(band, schedule.pitch[p]);
            for (const Edge& e : edges) {
                if (e.producer != p || e.group != g) continue;
                ring = std::max(ring, window_rows(e.reach));
                for (std::int64_t j = 0; j < schedule.rows[p]; ++j) {
                    const std::int64_t read =
                        schedule.step_of(e.consumer, last_reader(e.reach, j, schedule.rows[e.consumer]));
                    ring = std::max(ring, ceil_div((read + 1) * band - schedule.lag[p], schedule.pitch[p]) - j);
                }
            }
            schedule.ring_rows[s][g] = static_cast<std::size_t>(std::min(ring, schedule.rows[p]));
        }
    }
    return schedule;
}

// Column strip width for multi-threaded vertical blur (multiple of 16 floats for full
// SIMD vectors; the final strip may be narrower). Single-threaded runs process whole rows.
constexpr std::size_t kStripFloats = 256;

std::size_t strip_floats(std::size_t threads) {
    constexpr std::size_t kWholeRow = std::numeric_limits<std::size_t>::max() / 2;  // Wider than any row.
    return threads > 1 ? kStripFloats : kWholeRow;
}
std::size_t strips_of(const Scale& scale, std::size_t strip) { return (scale.stride + strip - 1) / strip; }

// Assigns ring, filter-state, and zero-row pointers for scale s into `block` (or just
// counts required floats when `block` is null). Returns total floats used.
std::size_t lay_out(Scale& scale, const Schedule& schedule, std::size_t s, float* block) {
    std::size_t used = 0;
    const auto take = [&](std::size_t rows) {
        float* taken = block ? block + used : nullptr;
        used += rows * scale.stride;
        return taken;
    };
    const auto ring = [&](Ring& r, Group g) {
        r.rows = schedule.ring_rows[s][g];
        r.stride = scale.stride;
        r.data = take(r.rows);
    };
    for (std::size_t i = 0; i < kPictures; ++i) {
        for (std::size_t c = 0; c < kChannels; ++c) {
            ring(scale.linear[i][c], kLinear);
            ring(scale.xyb[i][c], kXyb);
        }
    }
    for (std::size_t c = 0; c < kChannels; ++c) {
        for (std::size_t q = 0; q < kQuantities; ++q) {
            if (!scale.uses(c, q)) continue;
            ring(scale.horizontal[c][q], kHorizontal);
            ring(scale.vertical[c][q], kVertical);
            scale.column_state[c][q] = take(kColumnStateRows);
        }
    }
    scale.zeros = take(1);
    return used;
}

// Thread-local scratch space for two product rows fed into the horizontal blur.
constexpr std::size_t kProductRows = 2;
float* product_rows(std::size_t stride) {
    thread_local AlignedRows rows;
    thread_local std::size_t size = 0;
    if (size < stride) {
        rows = allocate_floats(kProductRows * stride);
        size = stride;
    }
    return rows.get();
}

// Single unit of work in a step: one row, one vertical-blur column strip, or one channel's
// SSIM/edge summation over the step's rows.
struct Task {
    std::uint8_t scale;
    std::uint8_t kind;    // StageKind
    std::uint16_t index;  // Column task: channel * strips + strip; sum task: channel * 2 + is_edge
    std::uint32_t first;  // Row range [first, end)
    std::uint32_t end;
};

}  // namespace

class Ssimulacra2::Engine {
public:
    Engine(const JxlLinearRgb& source_reading, const JxlLinearRgb& test_reading, std::size_t width,
           std::size_t height, Terms terms, std::size_t threads)
        : pool_(threads), strip_(strip_floats(threads)), readings_{source_reading, test_reading}, width_(width),
          height_(height),
          opsin_{opsin_constants(source_reading.intensity_target()),
                 opsin_constants(test_reading.intensity_target())},
          scales_(scales_for(width, height, terms)) {
        if (scales_.empty()) return;
        const Schedule schedule = make_schedule(scales_, band_rows(threads, width));
        allocate(schedule);
        make_tasks(schedule);
    }

    std::size_t width() const { return width_; }
    std::size_t height() const { return height_; }
    const std::vector<ScaleAverages>& averages() const { return averages_; }

    double score(const std::uint16_t* source, const std::uint16_t* test, std::size_t stride) {
        pictures_[0] = source;
        pictures_[1] = test;
        stride_ = stride;
        for (Scale& scale : scales_) start(scale);
        run_steps();
        averages_.clear();
        for (const Scale& scale : scales_) averages_.push_back(averages_of(scale));
        return score_of(averages_);
    }

private:
    // Allocates all scales' rings in one contiguous block. When VML_SSIMULACRA2_POISON is
    // defined, fills it with NaNs (leaving zero rows at 0) to catch any read-before-write.
    void allocate(const Schedule& schedule) {
        std::size_t total = 0;
        for (std::size_t s = 0; s < scales_.size(); ++s) total += lay_out(scales_[s], schedule, s, nullptr);
        memory_ = allocate_floats(total);
#ifdef VML_SSIMULACRA2_POISON
        std::fill_n(memory_.get(), total, std::numeric_limits<float>::quiet_NaN());
#endif
        float* next = memory_.get();
        for (std::size_t s = 0; s < scales_.size(); ++s) {
            next += lay_out(scales_[s], schedule, s, next);
            std::fill_n(scales_[s].zeros, scales_[s].stride, 0.0f);
        }
    }

    // Builds the task list per step: sums first (longest sequential tasks), then column
    // strips, then individual rows to fill tail latency; largest scale first within each stage.
    void make_tasks(const Schedule& schedule) {
        for (std::int64_t k = 0; k < schedule.steps; ++k) {
            step_begin_.push_back(tasks_.size());
            for (const StageKind kind : {kSumStage, kColumnStage, kRowStage}) {
                for (std::size_t s = 0; s < scales_.size(); ++s) {
                    const std::size_t stage = stage_of(s, kind);
                    const std::int64_t first = schedule.first_row(stage, k);
                    const std::int64_t end = schedule.first_row(stage, k + 1);
                    if (first < end) add_tasks(s, kind, first, end);
                }
            }
        }
        step_begin_.push_back(tasks_.size());
    }

    void add_tasks(std::size_t s, StageKind kind, std::int64_t first, std::int64_t end) {
        const Scale& scale = scales_[s];
        const auto add = [&](std::size_t index, std::int64_t from, std::int64_t to) {
            tasks_.push_back({static_cast<std::uint8_t>(s), static_cast<std::uint8_t>(kind),
                              static_cast<std::uint16_t>(index), static_cast<std::uint32_t>(from),
                              static_cast<std::uint32_t>(to)});
        };
        switch (kind) {
        case kRowStage:
            for (std::int64_t y = first; y < end; ++y) add(0, y, y + 1);
            break;
        case kColumnStage:
            for (std::size_t c = 0; c < kChannels; ++c) {
                if (!scale.blurs(c)) continue;
                const std::size_t strips = strips_of(scale, strip_);
                for (std::size_t strip = 0; strip < strips; ++strip) add(c * strips + strip, first, end);
            }
            break;
        case kSumStage:
            for (std::size_t c = 0; c < kChannels; ++c) {
                if (scale.ssim_map[c]) add(c * 2, first, end);
                if (scale.edge_maps[c]) add(c * 2 + 1, first, end);
            }
            break;
        default: break;
        }
    }

    // Resets per-frame state: zeroes vertical filter states (matching libjxl) and map sums.
    static void start(Scale& scale) {
        for (std::size_t c = 0; c < kChannels; ++c) {
            for (std::size_t q = 0; q < kQuantities; ++q) {
                if (scale.uses(c, q)) std::fill_n(scale.column_state[c][q], kColumnStateRows * scale.stride, 0.0f);
            }
            std::fill(std::begin(scale.ssim_sums[c]), std::end(scale.ssim_sums[c]), 0.0);
            std::fill(std::begin(scale.edge_sums[c]), std::end(scale.edge_sums[c]), 0.0);
        }
    }

    // Captures any task exception (e.g., first thread-local allocation failing) so it never
    // escapes the pool worker; skips remaining tasks and rethrows on the calling thread.
    // Subsequent score() calls remain valid because start() resets all state.
    void run_steps() {
        std::mutex failure_mutex;
        std::exception_ptr failure;
        std::atomic<bool> failed{false};
        for (std::size_t k = 0; k + 1 < step_begin_.size(); ++k) {
            const std::size_t begin = step_begin_[k];
            pool_.run_each(step_begin_[k + 1] - begin, [&](std::size_t i) {
                if (failed.load(std::memory_order_relaxed)) return;
                try {
                    run_task(tasks_[begin + i]);
                } catch (...) {
                    const std::lock_guard lock(failure_mutex);
                    if (!failure) failure = std::current_exception();
                    failed.store(true, std::memory_order_relaxed);
                }
            });
            if (failed.load(std::memory_order_relaxed)) std::rethrow_exception(failure);
        }
    }

    void run_task(const Task& task) {
        Scale& scale = scales_[task.scale];
        switch (task.kind) {
        case kRowStage: make_row(task.scale, task.first); break;
        case kColumnStage:
            blur_columns(scale, task.index / strips_of(scale, strip_), task.index % strips_of(scale, strip_),
                         task.first, task.end);
            break;
        case kSumStage: add_map_rows(scale, task.index / 2, task.index % 2 != 0, task.first, task.end); break;
        default: break;
        }
    }

    // Computes row y of scale s: linear RGB (from input at scale 0, else 2x2 downsampled
    // with odd last row duplicated), XYB, products, and horizontal blurs.
    void make_row(std::size_t s, std::size_t y) {
        Scale& scale = scales_[s];
        float* linear[kPictures][kChannels];
        for (std::size_t i = 0; i < kPictures; ++i) {
            for (std::size_t c = 0; c < kChannels; ++c) linear[i][c] = scale.linear[i][c].row(y);
            if (s == 0) {
                readings_[i].convert_row(pictures_[i] + y * stride_, width_, linear[i][0], linear[i][1], linear[i][2]);
                continue;
            }
            const Scale& above = scales_[s - 1];
            const std::size_t upper = 2 * y;
            const std::size_t lower = std::min(2 * y + 1, above.height - 1);
            for (std::size_t c = 0; c < kChannels; ++c) {
                downsample_row(above.linear[i][c].row(upper), above.linear[i][c].row(lower), above.width,
                               linear[i][c], scale.width);
            }
        }
        float* xyb[kPictures][kChannels];
        for (std::size_t i = 0; i < kPictures; ++i) {
            for (std::size_t c = 0; c < kChannels; ++c) xyb[i][c] = scale.xyb[i][c].row(y);
            kernels_.positive_xyb_row(linear[i][0], linear[i][1], linear[i][2], opsin_[i].data(), xyb[i][0],
                                      xyb[i][1], xyb[i][2], scale.stride);
        }
        for (std::size_t c = 0; c < kChannels; ++c) {
            if (!scale.blurs(c)) continue;
            const float* img1 = xyb[0][c];
            const float* img2 = xyb[1][c];
            // Two rows at a time, in little more time than one: the means, then the squares.
            kernels_.blur_rows2(img1, scale.horizontal[c][kMu1].row(y), img2, scale.horizontal[c][kMu2].row(y),
                                scale.width);
            if (!scale.ssim_map[c]) continue;
            float* products = product_rows(scale.stride);
            float* const squares[2] = {products, products + scale.stride};
            kernels_.multiply_row(img1, img1, squares[0], scale.stride);
            kernels_.multiply_row(img2, img2, squares[1], scale.stride);
            kernels_.blur_rows2(squares[0], scale.horizontal[c][kSigma11].row(y), squares[1],
                                scale.horizontal[c][kSigma22].row(y), scale.width);
        }
        // Then the cross-products of the channels, two at a time as well.
        float* const products = product_rows(scale.stride);
        float* blurred[kProductRows];
        std::size_t waiting = 0;
        for (std::size_t c = 0; c < kChannels; ++c) {
            if (!scale.ssim_map[c]) continue;
            kernels_.multiply_row(xyb[0][c], xyb[1][c], products + waiting * scale.stride, scale.stride);
            blurred[waiting++] = scale.horizontal[c][kSigma12].row(y);
            if (waiting < kProductRows) continue;
            kernels_.blur_rows2(products, blurred[0], products + scale.stride, blurred[1], scale.width);
            waiting = 0;
        }
        if (waiting != 0) kernels_.blur_row(products, blurred[0], scale.width);
    }

    // Runs vertical blur steps [first, end) for one column strip of channel c. Matching
    // FastGaussianVertical, output row n = m - 4 takes row m (zeros past bottom) plus row
    // m - 10 (from output row 6 onward). Batching up to kColumnStepsAtOnce steps keeps
    // filter state in registers across rows.
    static constexpr std::int64_t kColumnStepsAtOnce = 64;
    void blur_columns(Scale& scale, std::size_t c, std::size_t strip, std::int64_t first, std::int64_t end) const {
        const std::size_t x0 = strip * strip_;
        const std::size_t count = std::min(strip_, scale.stride - x0);
        const auto height = static_cast<std::int64_t>(scale.height);
        const float* tops[kColumnStepsAtOnce];
        const float* bottoms[kColumnStepsAtOnce];
        float* outs[kColumnStepsAtOnce];
        for (std::size_t q = 0; q < kQuantities; ++q) {
            if (!scale.uses(c, q)) continue;
            const Ring& horizontal = scale.horizontal[c][q];
            const Ring& vertical = scale.vertical[c][q];
            float* state = scale.column_state[c][q] + kColumnStateRows * x0;
            for (std::int64_t from = first; from < end; from += kColumnStepsAtOnce) {
                const std::int64_t steps = std::min(kColumnStepsAtOnce, end - from);
                for (std::int64_t k = 0; k < steps; ++k) {
                    const std::int64_t m = from + k;
                    bottoms[k] = (m < height ? horizontal.row(m) : scale.zeros) + x0;
                    tops[k] = m >= kTopBehind ? horizontal.row(m - kTopBehind) + x0 : nullptr;
                    outs[k] = m >= kWarmUpSteps ? vertical.row(m) + x0 : nullptr;
                }
                kernels_.blur_column_steps(tops, bottoms, state, outs, static_cast<std::size_t>(steps), count);
            }
        }
    }

    // Accumulates SSIM or edge map rows [first, end) for channel c in row order.
    void add_map_rows(Scale& scale, std::size_t c, bool edge, std::int64_t first, std::int64_t end) const {
        const Ring* blurred = scale.vertical[c];
        for (std::int64_t n = first; n < end; ++n) {
            const std::int64_t m = n + kWarmUpSteps;
            if (edge) {
                kernels_.add_edge_row(scale.xyb[0][c].row(n), blurred[kMu1].row(m), scale.xyb[1][c].row(n),
                                      blurred[kMu2].row(m), scale.width, scale.edge_sums[c]);
            } else {
                kernels_.add_ssim_row(blurred[kMu1].row(m), blurred[kMu2].row(m), blurred[kSigma11].row(m),
                                      blurred[kSigma22].row(m), blurred[kSigma12].row(m), scale.width, kC2,
                                      scale.ssim_sums[c]);
            }
        }
    }

    static ScaleAverages averages_of(const Scale& scale) {
        ScaleAverages averages;
        const double one_per_pixels = 1.0 / static_cast<double>(scale.height * scale.width);
        for (std::size_t c = 0; c < kChannels; ++c) {
            averages.ssim[c * 2] = one_per_pixels * scale.ssim_sums[c][0];
            averages.ssim[c * 2 + 1] = std::sqrt(std::sqrt(one_per_pixels * scale.ssim_sums[c][1]));
            for (std::size_t k = 0; k < 4; k += 2) {
                averages.edge[c * 4 + k] = one_per_pixels * scale.edge_sums[c][k];
                averages.edge[c * 4 + k + 1] = std::sqrt(std::sqrt(one_per_pixels * scale.edge_sums[c][k + 1]));
            }
        }
        return averages;
    }

    // Matches libjxl's Msssim::Score.
    static double score_of(const std::vector<ScaleAverages>& scales) {
        double ssim = 0.0;
        std::size_t i = 0;
        for (std::size_t c = 0; c < kChannels; ++c) {
            for (const ScaleAverages& scale : scales) {
                for (std::size_t n = 0; n < 2; ++n) {
                    ssim += kWeights[i++] * std::abs(scale.ssim[c * 2 + n]);
                    ssim += kWeights[i++] * std::abs(scale.edge[c * 4 + n]);
                    ssim += kWeights[i++] * std::abs(scale.edge[c * 4 + n + 2]);
                }
            }
        }
        ssim = ssim * 0.9562382616834844;
        ssim = 2.326765642916932 * ssim - 0.020884521182843837 * ssim * ssim +
               6.248496625763138e-05 * ssim * ssim * ssim;
        return ssim > 0 ? 100.0 - 10.0 * std::pow(ssim, 0.6276336467831387) : 100.0;
    }

    const ssimulacra2_kernels::Kernels& kernels_ = ssimulacra2_kernels::kernels_for(best_simd_level());
    RowPool pool_;
    std::size_t strip_;  // Column strip width in floats (from strip_floats)
    std::array<JxlLinearRgb, kPictures> readings_;  // [0] source, [1] test
    std::size_t width_;
    std::size_t height_;
    std::array<std::array<float, 11>, kPictures> opsin_;  // Pre-scaled opsin constants per image
    std::vector<Scale> scales_;
    AlignedRows memory_;
    std::vector<Task> tasks_;
    std::vector<std::size_t> step_begin_;  // Start index in tasks_ for each step, plus sentinel tasks_.size()
    const std::uint16_t* pictures_[kPictures] = {};
    std::size_t stride_ = 0;
    std::vector<ScaleAverages> averages_;
};

Ssimulacra2::Ssimulacra2(const JxlLinearRgb& source_reading, const JxlLinearRgb& test_reading, std::size_t width,
                         std::size_t height, Terms terms, std::size_t threads)
    : engine_(std::make_unique<Engine>(source_reading, test_reading, width, height, terms, threads)) {}
Ssimulacra2::~Ssimulacra2() = default;
Ssimulacra2::Ssimulacra2(Ssimulacra2&&) noexcept = default;
Ssimulacra2& Ssimulacra2::operator=(Ssimulacra2&&) noexcept = default;

std::size_t Ssimulacra2::width() const { return engine_->width(); }
std::size_t Ssimulacra2::height() const { return engine_->height(); }

std::size_t Ssimulacra2::memory_bytes(std::size_t width, std::size_t height, std::size_t threads) {
    std::vector<Scale> scales = scales_for(width, height, Terms::weighted);
    if (scales.empty()) return 0;
    const Schedule schedule = make_schedule(scales, band_rows(threads, width));
    std::size_t floats = threads * kProductRows * scales[0].stride;  // Per-thread product scratch rows
    for (std::size_t s = 0; s < scales.size(); ++s) floats += lay_out(scales[s], schedule, s, nullptr);
    return floats * sizeof(float);
}

double Ssimulacra2::score(const std::uint16_t* source, const std::uint16_t* test, std::size_t stride) {
    return engine_->score(source, test, stride);
}

const std::vector<Ssimulacra2::ScaleAverages>& Ssimulacra2::averages() const { return engine_->averages(); }

bool Ssimulacra2::fused_multiply_add() { return fuses_multiply_adds(best_simd_level()); }

}  // namespace vml
