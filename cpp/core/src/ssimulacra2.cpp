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
// run in any order on any thread while ring buffers retain only live rows. There is no common
// barrier after a step (stage_run.h). Each sum task walks its rows sequentially so
// floating-point addition matches libjxl's pixel order and scores are thread-count independent.
#include "vml/ssimulacra2.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <utility>
#include <vector>

#include "row_pool.h"
#include "ssimulacra2_kernel_parts.h"
#include "ssimulacra2_kernels.h"
#include "stage_run.h"

namespace vml {

const ssimulacra2_kernels::Kernels& ssimulacra2_kernels::kernels_for(SimdLevel level) {
#if defined(_M_X64) || defined(__x86_64__)
    return level == SimdLevel::sse2 ? sse2_kernels : avx2_kernels;
#else
    static_cast<void>(level);
    return neon_kernels;
#endif
}

#if defined(_M_X64) || defined(__x86_64__)
namespace ssimulacra2_kernels {
namespace {

constexpr BlurWeights make_blur_weights() {
    BlurWeights weights{};
    const auto fill = [](BlurWeights::Lanes& lanes, float weight) {
        for (float& lane : lanes) lane = weight;
    };
    for (int k = 0; k < kFilters; ++k) {
        for (int i = 0; i < 4; ++i) {
            fill(weights.row_input[k][i], kInput[k][0][i]);
            fill(weights.row_previous[k][i], kPrevious[k][i]);
            fill(weights.row_before_previous[k][i], kBeforePrevious[k][i]);
        }
        for (int j = 0; j < 2; ++j) {
            fill(weights.column_input[j][k], kColumnInput[k]);
            fill(weights.column_previous[j][k], -kColumnPrevious[k]);
        }
    }
    return weights;
}

}  // namespace

constinit const BlurWeights blur_weights = make_blur_weights();
}  // namespace ssimulacra2_kernels
#endif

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

// Ring buffers written by each scale's stages: linear RGB (read by the next scale), XYB, and the blurred planes.
// Step m of the vertical blur is the last to read horizontally blurred row m - 10, and puts its output there: that
// row is in the cache already, and a second set of rings would have to be fetched as well. So the blurred row n is
// in the place of row n - 6; the first 6 are in the free places before row 0.
enum Group { kLinear, kXyb, kBlurredPlanes, kGroups };

// Dependency pattern from a consumer row to its producer rows.
enum class Reach : std::uint8_t {
    kSame,       // Row y reads row y.
    kSubsample,  // Next scale's row y reads rows 2y and 2y + 1 (clamped).
    kSubsampleTwice,  // Row y is made of rows 4y to 4y + 3 (clamped).
    kColumn,     // Vertical blur step m reads rows m - 10 and m (clamped).
    kBlurred,    // Sum row n reads vertical blur step n + 4.
    kInPlace,    // Sum row n reads that step's output in the place of row n - 6.
};

struct Edge {
    std::size_t consumer;
    std::size_t producer;
    Reach reach;
    // The ring read, which the producer writes, and which of its rows.
    Group group;
    std::size_t ring_scale;
    Reach ring_reach;
};

// Returns the highest producer row index read by consumer row y.
std::int64_t last_read(Reach reach, std::int64_t y, std::int64_t producer_rows) {
    switch (reach) {
    case Reach::kSame: return y;
    case Reach::kSubsample: return std::min(2 * y + 1, producer_rows - 1);
    case Reach::kSubsampleTwice: return std::min(4 * y + 3, producer_rows - 1);
    case Reach::kColumn: return std::min(y, producer_rows - 1);
    case Reach::kBlurred: return y + kWarmUpSteps;
    case Reach::kInPlace: return std::max<std::int64_t>(y - kBlurAbove, 0);
    }
    return y;
}

// Returns the highest consumer row index that reads producer row j.
std::int64_t last_reader(Reach reach, std::int64_t j, std::int64_t consumer_rows) {
    switch (reach) {
    case Reach::kSame: return std::min(j, consumer_rows - 1);
    case Reach::kSubsample: return std::min(j / 2, consumer_rows - 1);
    case Reach::kSubsampleTwice: return std::min(j / 4, consumer_rows - 1);
    case Reach::kColumn: return std::min(j + kTopBehind, consumer_rows - 1);
    case Reach::kBlurred: return std::clamp<std::int64_t>(j - kWarmUpSteps, 0, consumer_rows - 1);
    case Reach::kInPlace: return std::min(j + kBlurAbove, consumer_rows - 1);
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

// Which rows each stage makes in which step. Rows are counted in rows of the full-size picture (scale s has pitch 2^s):
// a stage makes rows [k * band - lag, (k + 1) * band - lag) in step k. What a step reads was made in earlier steps. The
// stages run side by side (stage_run.h): a stage waits until those it reads from and those that read from it have
// finished the steps before its own. A ring keeps a row until the step after its last reader's.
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
// proportionally). Single-threaded runs use 8: with fewer, the vertical blur loads and stores its
// filters' states more often than it blurs. Multi-threaded runs use 24 rows of 4K pixels: with fewer,
// 16 threads run out of tasks, and more need rings larger than most PCs' last-level cache. Always even:
// the rows of scale 0 are halved in pairs. Builds with VML_SSIMULACRA2_BAND_FROM_ENV read it from there.
std::int64_t band_rows(std::size_t threads, std::size_t width) {
    constexpr std::size_t kBandPixels = 24 * 3840;
    const auto rows_for_width = static_cast<std::int64_t>(kBandPixels / std::max<std::size_t>(width, 1) / 2 * 2);
    const std::int64_t kBandRows = threads > 1 ? std::clamp<std::int64_t>(rows_for_width, 8, 48) : 8;
#if defined(VML_SSIMULACRA2_BAND_FROM_ENV) && defined(_WIN32)
    char* text = nullptr;
    std::size_t length = 0;
    if (_dupenv_s(&text, &length, "VML_SSIMULACRA2_BAND") == 0 && text != nullptr) {
        const long value = std::strtol(text, nullptr, 10);
        std::free(text);
        if (value >= 2 && value <= 128) return value / 2 * 2;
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
    Ring blurred[kChannels][kQuantities];  // Blurred along the rows, then down the columns (Group)
    float* column_state[kChannels][kQuantities] = {};  // 6 state rows per column strip for blur_column_steps
    float* zeros = nullptr;

    double ssim_sums[kChannels][2] = {};
    double edge_sums[kChannels][4] = {};

    // The output of the vertical blur's step m: in the place of row m - 10.
    static float* step_row(const Ring& ring, std::int64_t m) {
        return ring.row(m - kTopBehind + static_cast<std::int64_t>(ring.rows));
    }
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
        const auto add = [&](std::size_t consumer, std::size_t producer, Reach reach, Group group) {
            edges.push_back({consumer, producer, reach, group, s, reach});
        };
        // The linear rows of scale 1 are made along with those of scale 0. Every other scale makes its own out of the
        // scale above.
        if (s == 1) edges.push_back({rows, stage_of(0, kRowStage), Reach::kSubsample, kLinear, 1, Reach::kSame});
        if (s == 2) edges.push_back({rows, stage_of(0, kRowStage), Reach::kSubsampleTwice, kLinear, 1, Reach::kSubsample});
        if (s > 2) edges.push_back({rows, stage_of(s - 1, kRowStage), Reach::kSubsample, kLinear, s - 1, Reach::kSubsample});
        if (!scales[s].any_blurs()) continue;
        const std::size_t columns = stage_of(s, kColumnStage);
        const std::size_t sums = stage_of(s, kSumStage);
        add(columns, rows, Reach::kColumn, kBlurredPlanes);
        add(sums, columns, Reach::kBlurred, kBlurredPlanes);
        add(sums, rows, Reach::kInPlace, kBlurredPlanes);
        if (scales[s].any_edge_maps()) add(sums, rows, Reach::kSame, kXyb);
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
    for (std::size_t s = 0; s < scales.size(); ++s) {
        const std::int64_t rows = schedule.rows[stage_of(s, kRowStage)];
        const std::int64_t pitch = schedule.pitch[stage_of(s, kRowStage)];
        for (std::size_t g = 0; g < kGroups; ++g) {
            const std::int64_t before_first = g == kBlurredPlanes ? kBlurAbove : 0;  // places in use before row 0
            std::int64_t ring = ceil_div(band, pitch);
            for (const Edge& e : edges) {
                // A place is written by the row stage first; the vertical blur's output there is read by the sums.
                if (e.ring_scale != s || e.group != g || e.reach == Reach::kBlurred) continue;
                ring = std::max(ring, window_rows(e.ring_reach));
                for (std::int64_t j = -before_first; j < rows; ++j) {
                    const std::int64_t read =
                        schedule.step_of(e.consumer, last_reader(e.ring_reach, j, schedule.rows[e.consumer]));
                    ring = std::max(ring, ceil_div((read + 1) * band - schedule.lag[e.producer], pitch) - j);
                }
            }
            schedule.ring_rows[s][g] = static_cast<std::size_t>(std::min(ring, rows + before_first));
        }
    }
    schedule.ring_rows[0][kLinear] = 0;  // the tasks' own rows (Engine::make_full_size_rows)
    return schedule;
}

// Column strip width for multi-threaded vertical blur (multiple of 16 floats for full
// SIMD vectors; the final strip may be narrower). Single-threaded runs process whole rows.
std::size_t strip_floats(std::size_t threads, std::size_t width) {
    constexpr std::size_t kStripFloats = 512;
    constexpr std::size_t kWholeRow = std::numeric_limits<std::size_t>::max() / 2;  // Wider than any row.
    if (threads == 1) return kWholeRow;
    // No more strips than StageRun takes, however wide the picture.
    return std::max(kStripFloats, (width / StageRun::kMostTasks / 16 + 1) * 16);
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
            ring(scale.blurred[c][q], kBlurredPlanes);
            scale.column_state[c][q] = take(kColumnStateRows);
        }
    }
    scale.zeros = take(1);
    return used;
}

// Rows for the calling thread's own use, each `stride` floats. They stay valid until the thread asks for others.
float* scratch_rows(std::size_t rows, std::size_t stride) {
    thread_local AlignedRows memory;
    thread_local std::size_t size = 0;
    if (size < rows * stride) {
        memory = allocate_floats(rows * stride);
        size = rows * stride;
    }
#ifdef VML_SSIMULACRA2_POISON
    std::fill_n(memory.get(), size, std::numeric_limits<float>::quiet_NaN());
#endif
    return memory.get();
}

// Collects rows to blur along and blurs a full set at a time, which costs the least per row. Rows of all planes go
// together. The products are made in the set's own rows.
class RowBlur {
public:
    static constexpr std::size_t kRows = ssimulacra2_kernels::kBlurRows;

    // `scratch`: kRows rows for the products.
    RowBlur(const ssimulacra2_kernels::Kernels& kernels, const Scale& scale, float* scratch)
        : kernels_(kernels), width_(scale.width), stride_(scale.stride), scratch_(scratch) {}

    void add(const float* in, float* out) {
        in_[rows_] = in;
        out_[rows_] = out;
        if (++rows_ == kRows) finish();
    }

    void add_product(const float* a, const float* b, float* out) {
        float* product = scratch_ + rows_ * stride_;
        kernels_.multiply_row(a, b, product, stride_);
        add(product, out);
    }

    // Blurs what is left.
    void finish() {
        if (rows_ > 0) kernels_.blur_rows(in_, out_, rows_, width_);
        rows_ = 0;
    }

private:
    const ssimulacra2_kernels::Kernels& kernels_;
    std::size_t width_;
    std::size_t stride_;
    float* scratch_;
    const float* in_[kRows] = {};
    float* out_[kRows] = {};
    std::size_t rows_ = 0;
};

// Rows one task of the row stage makes: enough that most of them are blurred in full sets.
constexpr std::int64_t kTaskRows = 2;
// Its scratch rows: products to blur, and at full size the linear rows.
constexpr std::size_t kScratchRows = RowBlur::kRows + kTaskRows * kPictures * kChannels;

// One of the sums of a scale's maps: a channel's edges or its SSIM.
struct MapSum {
    std::size_t channel;
    bool edges;
};
std::vector<MapSum> map_sums_of(const Scale& scale) {
    std::vector<MapSum> sums;
    for (std::size_t c = 0; c < kChannels; ++c) {
        if (scale.edge_maps[c]) sums.push_back({c, true});
        if (scale.ssim_map[c]) sums.push_back({c, false});
    }
    return sums;
}

}  // namespace

class Ssimulacra2::Engine {
public:
    Engine(const JxlLinearRgb& source_reading, const JxlLinearRgb& test_reading, std::size_t width,
           std::size_t height, Terms terms, std::size_t threads)
        : pool_(threads), strip_(strip_floats(threads, width)), readings_{source_reading, test_reading}, width_(width),
          height_(height),
          opsin_{opsin_constants(source_reading.intensity_target()),
                 opsin_constants(test_reading.intensity_target())},
          scales_(scales_for(width, height, terms)) {
        if (scales_.empty()) return;
        const Schedule schedule = make_schedule(scales_, band_rows(threads, width));
        allocate(schedule);
        make_stages(schedule);
    }

    std::size_t width() const { return width_; }
    std::size_t height() const { return height_; }
    const std::vector<ScaleAverages>& averages() const { return averages_; }

    double score(const std::uint16_t* source, const std::uint16_t* test, std::size_t stride) {
        pictures_[0] = source;
        pictures_[1] = test;
        stride_ = stride;
        for (Scale& scale : scales_) start(scale);
        if (stages_) {
            stages_->run(pool_, [this](std::size_t stage, std::size_t step, std::size_t task) { run_task(stage, step, task); });
        }
        averages_.clear();
        for (const Scale& scale : scales_) averages_.push_back(averages_of(scale));
        return score_of(averages_);
    }

private:
    // Allocates all scales' rings in one contiguous block. When VML_SSIMULACRA2_POISON is
    // defined, fills it (and scratch_rows) with NaNs, but for the zero rows, to catch any read-before-write.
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

    // The schedule's stages for stages_: the tasks of each step, and what a stage waits for. A task is kTaskRows rows, a
    // strip of columns of all planes, or one of the map sums.
    void make_stages(const Schedule& schedule) {
        std::vector<StageRun::Stage> stages(scales_.size() * kStageKinds);
        for (std::size_t s = 0; s < scales_.size(); ++s) {
            map_sums_.push_back(map_sums_of(scales_[s]));
            const std::size_t strips = scales_[s].any_blurs() ? strips_of(scales_[s], strip_) : 0;
            const auto add_step = [&](StageKind kind, std::int64_t k, const auto& tasks_of_rows) {
                const std::size_t stage = stage_of(s, kind);
                const std::int64_t rows = schedule.first_row(stage, k + 1) - schedule.first_row(stage, k);
                stages[stage].tasks.push_back(rows > 0 ? tasks_of_rows(rows) : std::size_t{0});
            };
            for (std::int64_t k = 0; k < schedule.steps; ++k) {
                add_step(kRowStage, k, [](std::int64_t rows) { return static_cast<std::size_t>(ceil_div(rows, kTaskRows)); });
                add_step(kColumnStage, k, [&](std::int64_t) { return strips; });
                add_step(kSumStage, k, [&](std::int64_t) { return map_sums_[s].size(); });
            }
        }
        for (const Edge& edge : make_edges(scales_)) {
            stages[edge.consumer].waits.push_back(edge.producer);
            stages[edge.producer].waits.push_back(edge.consumer);
        }
        stages_ = std::make_unique<StageRun>(stages);
        schedule_ = schedule;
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

    void run_task(std::size_t stage, std::size_t step, std::size_t task) {
        const std::size_t s = stage / kStageKinds;
        const std::int64_t first = schedule_.first_row(stage, static_cast<std::int64_t>(step));
        const std::int64_t end = schedule_.first_row(stage, static_cast<std::int64_t>(step) + 1);
        Scale& scale = scales_[s];
        switch (static_cast<StageKind>(stage % kStageKinds)) {
        case kRowStage: {
            const std::int64_t from = first + static_cast<std::int64_t>(task) * kTaskRows;
            make_rows(s, static_cast<std::size_t>(from), static_cast<std::size_t>(std::min(from + kTaskRows, end)));
            break;
        }
        case kColumnStage:
            for (std::size_t c = 0; c < kChannels; ++c) {
                if (scale.blurs(c)) blur_columns(scale, c, task, first, end);
            }
            break;
        case kSumStage: add_map_rows(scale, map_sums_[s][task], first, end); break;
        default: break;
        }
    }

    using LinearRow = float* [kPictures][kChannels];

    void make_rows(std::size_t s, std::size_t first, std::size_t end) {
        Scale& scale = scales_[s];
        float* const scratch = scratch_rows(kScratchRows, scale.stride);
        RowBlur blur(kernels_, scale, scratch);
        if (s == 0) {
            make_full_size_rows(first, end, scratch + RowBlur::kRows * scale.stride, blur);
        } else {
            for (std::size_t y = first; y < end; ++y) {
                LinearRow linear;
                row_of(scale.linear, y, linear);
                if (s > 1) {
                    LinearRow upper, lower;
                    row_of(scales_[s - 1].linear, 2 * y, upper);
                    row_of(scales_[s - 1].linear, std::min(2 * y + 1, scales_[s - 1].height - 1), lower);
                    halve(upper, lower, scales_[s - 1].width, linear);
                }
                blur_row(scale, y, linear, blur);
            }
        }
        blur.finish();
    }

    // Rows `first` and `first` + 1 of the pictures. Their linear RGB is needed twice, here and halved for scale 1. Both
    // are done while it is in this core's cache; it is kept nowhere else.
    void make_full_size_rows(std::size_t first, std::size_t end, float* scratch, RowBlur& blur) {
        LinearRow linear[kTaskRows];
        for (std::size_t y = first; y < end; ++y) {
            for (std::size_t i = 0; i < kPictures; ++i) {
                auto& rgb = linear[y - first][i];
                for (float*& row : rgb) {
                    row = scratch;
                    scratch += scales_[0].stride;
                }
                readings_[i].convert_row(pictures_[i] + y * stride_, width_, rgb[0], rgb[1], rgb[2]);
            }
            blur_row(scales_[0], y, linear[y - first], blur);
        }
        if (scales_.size() == 1) return;
        LinearRow halved;
        row_of(scales_[1].linear, first / 2, halved);
        halve(linear[0], linear[end - first - 1], width_, halved);
    }

    static void row_of(const Ring (&rings)[kPictures][kChannels], std::size_t y, LinearRow& row) {
        for (std::size_t i = 0; i < kPictures; ++i) {
            for (std::size_t c = 0; c < kChannels; ++c) row[i][c] = rings[i][c].row(static_cast<std::int64_t>(y));
        }
    }

    // `lower` is `upper` again at the end of an odd height.
    void halve(const LinearRow& upper, const LinearRow& lower, std::size_t in_width, const LinearRow& out) const {
        for (std::size_t i = 0; i < kPictures; ++i) {
            for (std::size_t c = 0; c < kChannels; ++c) kernels_.halve_rows(upper[i][c], lower[i][c], in_width, out[i][c]);
        }
    }

    // Row y of a scale, from linear RGB to XYB. Hands it and its products to `blur`.
    void blur_row(Scale& scale, std::size_t y, const LinearRow& linear, RowBlur& blur) const {
        float* xyb[kPictures][kChannels];
        for (std::size_t i = 0; i < kPictures; ++i) {
            for (std::size_t c = 0; c < kChannels; ++c) xyb[i][c] = scale.xyb[i][c].row(static_cast<std::int64_t>(y));
            kernels_.positive_xyb_row(linear[i][0], linear[i][1], linear[i][2], opsin_[i].data(), xyb[i][0],
                                      xyb[i][1], xyb[i][2], scale.stride);
        }
        for (std::size_t c = 0; c < kChannels; ++c) {
            if (!scale.blurs(c)) continue;
            const float* img1 = xyb[0][c];
            const float* img2 = xyb[1][c];
            const auto& blurred = scale.blurred[c];
            blur.add(img1, blurred[kMu1].row(y));
            blur.add(img2, blurred[kMu2].row(y));
            if (!scale.ssim_map[c]) continue;
            blur.add_product(img1, img1, blurred[kSigma11].row(y));
            blur.add_product(img2, img2, blurred[kSigma22].row(y));
            blur.add_product(img1, img2, blurred[kSigma12].row(y));
        }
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
            const Ring& ring = scale.blurred[c][q];
            float* state = scale.column_state[c][q] + kColumnStateRows * x0;
            for (std::int64_t from = first; from < end; from += kColumnStepsAtOnce) {
                const std::int64_t steps = std::min(kColumnStepsAtOnce, end - from);
                for (std::int64_t k = 0; k < steps; ++k) {
                    const std::int64_t m = from + k;
                    bottoms[k] = (m < height ? ring.row(m) : scale.zeros) + x0;
                    tops[k] = m >= kTopBehind ? ring.row(m - kTopBehind) + x0 : nullptr;
                    outs[k] = m >= kWarmUpSteps ? Scale::step_row(ring, m) + x0 : nullptr;
                }
                kernels_.blur_column_steps(tops, bottoms, state, outs, static_cast<std::size_t>(steps), count);
            }
        }
    }

    // Adds rows [first, end) to one of the map sums, in row order.
    void add_map_rows(Scale& scale, const MapSum& sum, std::int64_t first, std::int64_t end) const {
        const std::size_t c = sum.channel;
        const Ring* blurred = scale.blurred[c];
        for (std::int64_t n = first; n < end; ++n) {
            const std::int64_t m = n + kWarmUpSteps;
            const float* mean1 = Scale::step_row(blurred[kMu1], m);
            const float* mean2 = Scale::step_row(blurred[kMu2], m);
            if (sum.edges) {
                kernels_.add_edge_row({scale.xyb[0][c].row(n), mean1, scale.xyb[1][c].row(n), mean2, scale.edge_sums[c]},
                                      scale.width);
            } else {
                kernels_.add_ssim_row({mean1, mean2, Scale::step_row(blurred[kSigma11], m), Scale::step_row(blurred[kSigma22], m),
                                       Scale::step_row(blurred[kSigma12], m), scale.ssim_sums[c]},
                                      scale.width, kC2);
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
    Schedule schedule_;
    std::vector<std::vector<MapSum>> map_sums_;  // of each scale
    std::unique_ptr<StageRun> stages_;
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
    std::size_t floats = threads * kScratchRows * scales[0].stride;
    for (std::size_t s = 0; s < scales.size(); ++s) floats += lay_out(scales[s], schedule, s, nullptr);
    return floats * sizeof(float);
}

double Ssimulacra2::score(const std::uint16_t* source, const std::uint16_t* test, std::size_t stride) {
    return engine_->score(source, test, stride);
}

const std::vector<Ssimulacra2::ScaleAverages>& Ssimulacra2::averages() const { return engine_->averages(); }

bool Ssimulacra2::fused_multiply_add() { return fuses_multiply_adds(best_simd_level()); }

}  // namespace vml
