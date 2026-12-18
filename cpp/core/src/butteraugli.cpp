// In-process Butteraugli engine (vml/butteraugli.h). The scalar math is ported
// from libjxl 0.12 (lib/jxl/butteraugli/butteraugli.cc, lib/jxl/convolve_slow.cc;
// BSD licence, docs/THIRD_PARTY.md) with identical operation order; SIMD kernels
// live in butteraugli_kernels.cpp.
//
// Unlike libjxl's full-plane comparator (~50 full-size planes, >1 GB at 4K),
// this engine runs in row-banded steps (butteraugli_image.h). Each stage lags
// its upstream stage by its vertical filter radius so that all bands in a step
// are data-independent and can run in parallel, while ring buffers keep only
// the rows consumers still need (tens of MB, mostly cache-resident).
#include "vml/butteraugli.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <new>
#include <stdexcept>
#include <utility>

#include "butteraugli_image.h"
#include "row_pool.h"

namespace vml {
namespace butteraugli {
namespace {

// Gaussian kernel of `sigma` truncated at 2.25 * sigma (libjxl's ComputeKernel).
std::vector<float> compute_kernel(float sigma) {
    const float m = 2.25;
    const double scaler = -1.0 / (2.0 * sigma * sigma);
    const int diff = std::max<int>(1, static_cast<int>(m * std::fabs(sigma)));
    std::vector<float> kernel(2 * diff + 1);
    for (int i = -diff; i <= diff; ++i) {
        kernel[i + diff] = static_cast<float>(std::exp(scaler * i * i));
    }
    return kernel;
}

// Builds a `taps`-tap blur kernel for `sigma` with pre-normalized interior weights.
BlurKernel blur_kernel(float sigma, std::size_t taps) {
    const std::vector<float> kernel = compute_kernel(sigma);
    if (kernel.size() != taps) throw std::logic_error("butteraugli: unexpected blur kernel length");
    BlurKernel blur{};
    float weight_no_border = 0.0f;
    for (std::size_t j = 0; j < taps; ++j) {
        blur.taps[j] = kernel[j];
        weight_no_border += kernel[j];
    }
    const float scale_no_border = 1.0f / weight_no_border;
    for (std::size_t i = 0; i <= taps / 2; ++i) blur.sk[i] = kernel[i] * scale_no_border;
    return blur;
}

// 5-tap sigma=1.2 blur weights for Separable5.
WeightsSeparable5 opsin_blur_weights() {
    const std::vector<float> kernel = compute_kernel(static_cast<float>(1.2));
    float sum_weights = 0.0f;
    for (const float w : kernel) sum_weights += w;
    const float scale = 1.0f / sum_weights;
    const float w0 = kernel[2] * scale;
    const float w1 = kernel[1] * scale;
    const float w2 = kernel[0] * scale;
    return {
        {w0, w0, w0, w0, w1, w1, w1, w1, w2, w2, w2, w2},
        {w0, w0, w0, w0, w1, w1, w1, w1, w2, w2, w2, w2},
    };
}

// ---- The schedule ----

// Stages: full-res kStageRgb..kStageCompare, half-res kStageRgb..kStageCompare, then supersample blend.
constexpr std::size_t stage_id(std::size_t level, StageKind kind) { return level * kStageKinds + kind; }
constexpr std::size_t kSupersample = 2 * kStageKinds;
constexpr std::size_t kStages = kSupersample + 1;
constexpr std::size_t kNoGroup = kGroups;

// How a consumer row depends on its producer's rows.
enum class Reach : std::uint8_t {
    kWindow,       // rows [y - radius, y + radius] (clamped to image)
    kMaltaIn,      // Malta row p reads band row p - kMaltaMargin
    kMaltaOut,     // compare row y reads Malta rows [y, y + 2 * kMaltaMargin]
    kSubsample,    // half-res row y reads full-res rows 2y and 2y + 1
    kSupersample,  // full-res row y reads half-res row y / 2
};

struct Edge {
    std::size_t consumer;
    std::size_t producer;
    Reach reach;
    std::int64_t radius;      // used by kWindow
    std::size_t group;        // producer ring read by this edge, or kNoGroup
    std::size_t group_level;  // ring resolution level
};

// Returns the last producer row read by consumer row y.
std::int64_t last_read(const Edge& e, std::int64_t y, std::int64_t producer_rows) {
    switch (e.reach) {
    case Reach::kWindow: return std::min(y + e.radius, producer_rows - 1);
    case Reach::kMaltaIn:
        return std::clamp<std::int64_t>(y - static_cast<std::int64_t>(kMaltaMargin), 0, producer_rows - 1);
    case Reach::kMaltaOut: return y + 2 * static_cast<std::int64_t>(kMaltaMargin);
    case Reach::kSubsample: return std::min(2 * y + 1, producer_rows - 1);
    case Reach::kSupersample: return y / 2;
    }
    return y;
}

// Returns the last consumer row that reads producer row j.
std::int64_t last_reader(const Edge& e, std::int64_t j, std::int64_t consumer_rows) {
    switch (e.reach) {
    case Reach::kWindow: return std::min(j + e.radius, consumer_rows - 1);
    case Reach::kMaltaIn: return std::min(j + static_cast<std::int64_t>(kMaltaMargin), consumer_rows - 1);
    case Reach::kMaltaOut: return std::min(j, consumer_rows - 1);
    case Reach::kSubsample: return std::min(j / 2, consumer_rows - 1);
    case Reach::kSupersample: return std::min(2 * j + 1, consumer_rows - 1);
    }
    return j;
}

// Number of simultaneous producer rows a consumer row reads (minimum distinct ring slots).
std::int64_t window_rows(const Edge& e) {
    switch (e.reach) {
    case Reach::kWindow: return 2 * e.radius + 1;
    case Reach::kMaltaOut: return 2 * static_cast<std::int64_t>(kMaltaMargin) + 1;
    case Reach::kSubsample: return 2;
    default: return 1;
    }
}

// Row schedule: in step k, stage s computes rows [k * band - lag, (k + 1) * band - lag).
struct Schedule {
    bool used[kStages] = {};
    std::int64_t rows[kStages] = {};
    std::int64_t band[kStages] = {};
    std::int64_t lag[kStages] = {};
    std::int64_t steps = 0;
    std::size_t ring_rows[2][kGroups] = {};
    std::size_t ring_copied[2][kGroups] = {};  // Ring::copied

    std::int64_t step_of(std::size_t stage, std::int64_t row) const { return (row + lag[stage]) / band[stage]; }
};

std::vector<Edge> make_edges(bool has_half) {
    std::vector<Edge> edges;
    const auto add = [&](std::size_t level, StageKind consumer, Group group, Reach reach, std::int64_t radius) {
        edges.push_back({stage_id(level, consumer), stage_id(level, kGroupInfo[group].producer), reach, radius,
                         static_cast<std::size_t>(group), level});
    };
    for (std::size_t level = 0; level < (has_half ? 2u : 1u); ++level) {
        add(level, kStageOpsin, kRgb, Reach::kWindow, 2);
        add(level, kStageLf, kLfh, Reach::kWindow, 16);
        add(level, kStageLf, kXyb, Reach::kWindow, 0);
        add(level, kStageMf, kMfh, Reach::kWindow, 7);
        add(level, kStageMf, kMfRaw, Reach::kWindow, 0);
        add(level, kStageHf, kHfh, Reach::kWindow, 3);
        add(level, kStageHf, kHfRaw, Reach::kWindow, 0);
        add(level, kStageMaskBlur, kMh, Reach::kWindow, 6);
        add(level, kStageMaltaDiffs, kMf, Reach::kMaltaIn, 0);
        add(level, kStageMaltaDiffs, kHf, Reach::kMaltaIn, 0);
        add(level, kStageMaltaDiffs, kUhf, Reach::kMaltaIn, 0);
        add(level, kStageCompare, kMalta, Reach::kMaltaOut, 0);
        add(level, kStageCompare, kLf, Reach::kWindow, 0);
        add(level, kStageCompare, kMf, Reach::kWindow, 0);
        add(level, kStageCompare, kHf, Reach::kWindow, 0);
        add(level, kStageCompare, kBm, Reach::kWindow, 3);  // FuzzyErosion reads y - 3 .. y + 3
    }
    if (has_half) {
        edges.push_back({stage_id(1, kStageRgb), stage_id(0, kStageRgb), Reach::kSubsample, 0, kRgb, 0});
        edges.push_back({kSupersample, stage_id(1, kStageCompare), Reach::kSupersample, 0, kMap, 1});
        // Full-res map row written by level-0 kStageCompare.
        edges.push_back({kSupersample, stage_id(0, kStageCompare), Reach::kWindow, 0, kNoGroup, 0});
    }
    return edges;
}

Schedule make_schedule(std::size_t ysize, std::size_t half_ysize, bool has_half, std::int64_t band) {
    Schedule s;
    const std::vector<Edge> edges = make_edges(has_half);
    const std::size_t levels = has_half ? 2 : 1;
    for (std::size_t level = 0; level < levels; ++level) {
        const auto rows = static_cast<std::int64_t>(level == 0 ? ysize : half_ysize);
        for (std::size_t kind = 0; kind < kStageKinds; ++kind) {
            const std::size_t stage = stage_id(level, static_cast<StageKind>(kind));
            s.used[stage] = true;
            s.rows[stage] = kind == kStageMaltaDiffs ? rows + 2 * static_cast<std::int64_t>(kMaltaMargin) : rows;
            // Half-res advances at half the full-res band rate to stay in sync.
            s.band[stage] = level == 0 ? band : std::max<std::int64_t>(1, band / 2);
        }
    }
    if (has_half) {
        s.used[kSupersample] = true;
        s.rows[kSupersample] = static_cast<std::int64_t>(ysize);
        s.band[kSupersample] = band;
    }

    // Compute minimum lag per stage (topological order) so every producer row
    // is ready in an earlier step than any consumer row that reads it.
    for (std::size_t c = 0; c < kStages; ++c) {
        if (!s.used[c]) continue;
        std::int64_t lag = 0;
        for (const Edge& e : edges) {
            if (e.consumer != c) continue;
            for (std::int64_t y = 0; y < s.rows[c]; ++y) {
                const std::int64_t made = s.step_of(e.producer, last_read(e, y, s.rows[e.producer]));
                lag = std::max(lag, (made + 1) * s.band[c] - y);
            }
        }
        s.lag[c] = lag;
    }
    for (std::size_t stage = 0; stage < kStages; ++stage) {
        if (s.used[stage]) s.steps = std::max(s.steps, s.step_of(stage, s.rows[stage] - 1) + 1);
    }

    // Size each ring so producer row j is never overwritten before its last
    // consumer step completes, and at least one full read window fits.
    for (std::size_t level = 0; level < levels; ++level) {
        for (std::size_t g = 0; g < kGroups; ++g) {
            if (g == kMap && level == 0) continue;  // full-res map is stored whole
            const std::size_t p = stage_id(level, kGroupInfo[g].producer);
            std::int64_t ring = s.band[p];
            std::int64_t window = 1;
            for (const Edge& e : edges) {
                if (e.group != g || e.group_level != level) continue;
                window = std::max(window, window_rows(e));
                for (std::int64_t j = 0; j < s.rows[p]; ++j) {
                    const std::int64_t read = s.step_of(e.consumer, last_reader(e, j, s.rows[e.consumer]));
                    ring = std::max(ring, (read + 1) * s.band[p] - s.lag[p] - j);
                }
            }
            ring = std::min(std::max(ring, window), s.rows[p]);
            s.ring_rows[level][g] = static_cast<std::size_t>(ring);
            if (kGroupInfo[g].windowed && ring < s.rows[p]) {
                s.ring_copied[level][g] = static_cast<std::size_t>(window);
            }
        }
    }
    return s;
}

// Rows processed per stage per step (half as many at half resolution).
// Small bands (4) win at >=8 threads on x86 by shrinking rings and keeping data
// cache-hot; larger bands (64) win at low thread counts and on Apple Silicon by
// reducing per-step barrier tail latency. Test builds with
// VML_BUTTERAUGLI_BAND_FROM_ENV allow overriding via VML_BUTTERAUGLI_BAND.
std::int64_t band_rows(std::size_t threads) {
#if defined(__APPLE__)
    constexpr std::size_t kManyThreads = std::numeric_limits<std::size_t>::max();
#else
    constexpr std::size_t kManyThreads = 8;
#endif
    const std::int64_t band = threads >= kManyThreads ? 4 : 64;
#if defined(VML_BUTTERAUGLI_BAND_FROM_ENV) && defined(_WIN32)
    char* text = nullptr;
    std::size_t length = 0;
    if (_dupenv_s(&text, &length, "VML_BUTTERAUGLI_BAND") == 0 && text != nullptr) {
        const long value = std::strtol(text, nullptr, 10);
        std::free(text);
        if (value >= 2 && value <= 1024) return value;
    }
#endif
    return band;
}

// Visits every ring buffer in allocation order, passing its layout parameters.
template <class Fn>
void for_each_ring_shape(const Schedule& s, std::size_t width, std::size_t levels, Fn&& fn) {
    const std::size_t xsize[2] = {width, (width + 1) / 2};
    for (std::size_t level = 0; level < levels; ++level) {
        for (std::size_t g = 0; g < kGroups; ++g) {
            if (g == kMap && level == 0) continue;  // written straight into the map
            const GroupInfo& info = kGroupInfo[g];
            const std::size_t stride =
                g == kMalta ? kMaltaLeft + row_floats(xsize[level] + kMaltaMargin) : row_floats(xsize[level]);
            for (std::size_t picture = 0; picture < (info.per_picture ? 2u : 1u); ++picture) {
                for (std::size_t plane = 0; plane < info.planes; ++plane) {
                    fn(level, g, picture, plane, stride, s.ring_rows[level][g], s.ring_copied[level][g]);
                }
            }
        }
    }
}

// Total float count across all ring buffers for the given schedule.
std::size_t ring_floats(const Schedule& s, std::size_t width, std::size_t levels) {
    std::size_t total = 0;
    for_each_ring_shape(s, width, levels,
                        [&](std::size_t, std::size_t, std::size_t, std::size_t, std::size_t stride, std::size_t rows,
                            std::size_t copied) { total += stride * (rows + copied); });
    return total;
}

}  // namespace

// Work unit: rows [row, row + rows) of one stage for one picture (0 for pair stages).
struct Task {
    std::uint8_t stage;
    std::uint8_t picture;
    std::uint8_t rows;
    std::uint32_t row;
};

struct AlignedFree {
    void operator()(float* p) const { ::operator delete[](p, std::align_val_t{64}); }
};

// Scalar 5x5 separable convolution for one row (mirrored borders; rows[0..4]
// are y - 2 .. y + 2). Mirrors libjxl's SlowSeparable5.
void slow_separable5_row(const float* const rows[5], std::size_t xsize, const WeightsSeparable5& weights,
                         float* row_out) {
    const auto width = static_cast<std::int64_t>(xsize);
    for (std::int64_t x = 0; x < width; ++x) {
        float mul = 0.0f;
        for (int dy = -2; dy <= 2; ++dy) {
            const float wy = weights.vert[std::abs(dy) * 4];
            const float* row = rows[dy + 2];
            for (int dx = -2; dx <= 2; ++dx) {
                const float wx = weights.horz[std::abs(dx) * 4];
                mul += row[Mirror(x + dx, width)] * wx * wy;
            }
        }
        row_out[x] = mul;
    }
}

}  // namespace butteraugli

class Butteraugli::Engine {
public:
    Engine(const JxlLinearRgb& source_reading, const JxlLinearRgb& test_reading, std::size_t width,
           std::size_t height, float intensity_target, std::size_t threads)
        : pool_(threads),
          readings_{source_reading, test_reading},
          test_scale_(test_scale_of(source_reading, test_reading)),
          width_(width),
          height_(height),
          // Images under 8x8 produce an all-zero map; half-res is enabled only if >= 8x8.
          compares_(width >= 8 && height >= 8),
          has_half_((width + 1) / 2 >= 8 && (height + 1) / 2 >= 8),
          map_(width * height, 0.0f) {
        if (!compares_) return;
        using namespace butteraugli;
        frame_.params.intensity_target = intensity_target;
        frame_.opsin_blur = opsin_blur_weights();
        frame_.lf_blur = blur_kernel(static_cast<float>(7.15593339443), 33);
        frame_.mf_blur = blur_kernel(static_cast<float>(3.22489901262), 15);
        frame_.hf_blur = blur_kernel(static_cast<float>(1.56416327805), 7);
        frame_.mask_blur = blur_kernel(2.7f, 13);
        frame_.map = map_.data();
        frame_.level[0].xsize = width;
        frame_.level[0].ysize = height;
        frame_.level[1].xsize = (width + 1) / 2;
        frame_.level[1].ysize = (height + 1) / 2;
        const Schedule schedule = make_schedule(height, frame_.level[1].ysize, has_half_, band_rows(threads));
        allocate_rings(schedule, has_half_ ? 2 : 1);
        make_tasks(schedule);
    }

    // Rescales the test picture to the source's intensity target (matching
    // JxlButteraugliComparator::CompareWith: 10000 nits PQ, 1000 HLG, 255 SDR).
    static float test_scale_of(const JxlLinearRgb& source_reading, const JxlLinearRgb& test_reading) {
        return test_reading.intensity_target() / source_reading.intensity_target();
    }

    const std::vector<float>& distortion_map(const std::uint16_t* source, const std::uint16_t* test,
                                             std::size_t stride) {
        if (!compares_) return map_;  // all zero
        pictures_[0] = source;
        pictures_[1] = test;
        stride_ = stride;
        // Capture worker exceptions rather than letting them escape the pool;
        // remaining tasks in the step bail out and the first exception is rethrown here.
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
        return map_;
    }

    void run_each(std::size_t count, const std::function<void(std::size_t)>& fn) { pool_.run_each(count, fn); }

    std::size_t width() const { return width_; }
    std::size_t height() const { return height_; }

private:
    // Allocates all rings in one 64-byte-aligned block. Poisoned with NaNs
    // when VML_BUTTERAUGLI_POISON is defined to catch uninitialized or padding reads.
    void allocate_rings(const butteraugli::Schedule& schedule, std::size_t levels) {
        using namespace butteraugli;
        const std::size_t total = ring_floats(schedule, width_, levels);
        rings_.reset(static_cast<float*>(::operator new[](total * sizeof(float), std::align_val_t{64})));
#ifdef VML_BUTTERAUGLI_POISON
        std::fill_n(rings_.get(), total, std::numeric_limits<float>::quiet_NaN());
#else
        std::fill_n(rings_.get(), total, 0.0f);
#endif
        float* next = rings_.get();
        for_each_ring_shape(schedule, width_, levels,
                            [&](std::size_t level, std::size_t g, std::size_t picture, std::size_t plane,
                                std::size_t stride, std::size_t rows, std::size_t copied) {
            Ring& ring = frame_.level[level].ring[g][picture][plane];
            ring.data = next;
            ring.stride = stride;
            ring.rows = rows;
            ring.copied = copied;
            next += stride * (rows + copied);
        });
    }

    // Builds per-step task lists, scheduling heaviest stages first to minimize tail wait.
    void make_tasks(const butteraugli::Schedule& schedule) {
        using namespace butteraugli;
        static constexpr StageKind kOrder[kStageKinds] = {
            kStageCompare, kStageOpsin, kStageMaltaDiffs, kStageLf, kStageMf, kStageHf, kStageMaskBlur, kStageRgb,
        };
        std::vector<std::size_t> stages;
        for (std::size_t level = 0; level < 2; ++level) {
            for (const StageKind kind : kOrder) stages.push_back(stage_id(level, kind));
        }
        stages.push_back(kSupersample);
        for (std::int64_t k = 0; k < schedule.steps; ++k) {
            step_begin_.push_back(tasks_.size());
            for (const std::size_t stage : stages) {
                if (!schedule.used[stage]) continue;
                const std::int64_t first = std::max<std::int64_t>(0, k * schedule.band[stage] - schedule.lag[stage]);
                const std::int64_t end =
                    std::min(schedule.rows[stage], (k + 1) * schedule.band[stage] - schedule.lag[stage]);
                const auto kind = static_cast<StageKind>(stage % kStageKinds);
                const bool per_picture = stage != kSupersample && kind != kStageMaltaDiffs && kind != kStageCompare;
                const std::int64_t chunk =
                    stage != kSupersample && stage_in_chunks(kind) ? static_cast<std::int64_t>(kStageChunkRows) : 1;
                for (std::int64_t row = first; row < end; row += chunk) {
                    const auto rows = static_cast<std::uint8_t>(std::min(chunk, end - row));
                    for (std::size_t picture = 0; picture < (per_picture ? 2u : 1u); ++picture) {
                        tasks_.push_back({static_cast<std::uint8_t>(stage), static_cast<std::uint8_t>(picture), rows,
                                          static_cast<std::uint32_t>(row)});
                    }
                }
            }
        }
        step_begin_.push_back(tasks_.size());
    }

    void run_task(const butteraugli::Task& task) {
        using namespace butteraugli;
        if (task.stage == kSupersample) {
            supersample_row(task.row);
            return;
        }
        const std::size_t level = task.stage / kStageKinds;
        const auto kind = static_cast<StageKind>(task.stage % kStageKinds);
        if (kind != kStageRgb) {
            run_stage_rows(frame_, kind, level, task.picture, task.row, task.row + task.rows);
        } else if (level == 0) {
            rgb_row(task.picture, task.row);
        } else {
            subsample_row(task.picture, task.row);
        }
    }

    // Converts row y to linear RGB and applies test_scale_ to picture 1.
    void rgb_row(std::size_t picture, std::size_t y) {
        using namespace butteraugli;
        const LevelRings& rings = frame_.level[0];
        float* const rgb[3] = {rings.at(kRgb, picture, 0).row(y), rings.at(kRgb, picture, 1).row(y),
                               rings.at(kRgb, picture, 2).row(y)};
        readings_[picture].convert_row(pictures_[picture] + y * stride_, width_, rgb[0], rgb[1], rgb[2]);
        if (picture == 1 && test_scale_ != 1.0f) {
            for (std::size_t c = 0; c < 3; ++c) {
                for (std::size_t x = 0; x < width_; ++x) rgb[c][x] = test_scale_ * rgb[c][x];
            }
        }
    }

    // 2x2 box downsampling matching libjxl's SubSample2x (odd edge pixels doubled,
    // identical accumulation order).
    void subsample_row(std::size_t picture, std::size_t oy) {
        using namespace butteraugli;
        const LevelRings& full = frame_.level[0];
        const LevelRings& half = frame_.level[1];
        const std::size_t xs = half.xsize;
        const std::size_t pairs = full.xsize / 2;  // paired columns before any odd trailing column
        for (std::size_t c = 0; c < 3; ++c) {
            const Ring& in = full.at(kRgb, picture, c);
            const Ring& out = half.at(kRgb, picture, c);
            const float* const upper = in.row(2 * oy);
            float* const row_out = out.row(oy);
            // Start from +0.0f to match libjxl's zero-initialized sum (-0.0f + +0.0f == +0.0f).
            if (2 * oy + 1 < full.ysize) {
                const float* const lower = in.row(2 * oy + 1);
                for (std::size_t x = 0; x < pairs; ++x) {
                    row_out[x] = 0.0f + 0.25f * upper[2 * x] + 0.25f * upper[2 * x + 1] + 0.25f * lower[2 * x] +
                                 0.25f * lower[2 * x + 1];
                }
                if (pairs < xs) row_out[pairs] = (0.0f + 0.25f * upper[2 * pairs] + 0.25f * lower[2 * pairs]) * 2.0f;
            } else {
                for (std::size_t x = 0; x < pairs; ++x) {
                    row_out[x] = (0.0f + 0.25f * upper[2 * x] + 0.25f * upper[2 * x + 1]) * 2.0f;
                }
                if (pairs < xs) row_out[pairs] = (0.0f + 0.25f * upper[2 * pairs]) * 2.0f * 2.0f;
            }
            std::fill(row_out + xs, row_out + out.stride, 0.0f);
        }
    }

    // Blends half-res diffmap into full-res row y (libjxl's AddSupersampled2x, w = 0.5).
    void supersample_row(std::size_t y) {
        using namespace butteraugli;
        constexpr double kHeuristicMixingValue = 0.3;
        const float w = 0.5f;
        float* row = map_.data() + y * width_;
        const float* row_src = frame_.level[1].at(kMap, 0, 0).row(y / 2);
        for (std::size_t x = 0; x < width_; ++x) {
            row[x] = static_cast<float>(row[x] * (1.0 - kHeuristicMixingValue * w));
            row[x] += w * row_src[x / 2];
        }
    }

    RowPool pool_;
    std::array<JxlLinearRgb, 2> readings_;  // [0] source, [1] test
    float test_scale_;                      // test / source intensity target ratio
    std::size_t width_;
    std::size_t height_;
    bool compares_;
    bool has_half_;
    std::vector<float> map_;  // full-res output distortion map
    butteraugli::StreamFrame frame_;
    std::unique_ptr<float[], butteraugli::AlignedFree> rings_;
    std::vector<butteraugli::Task> tasks_;
    std::vector<std::size_t> step_begin_;  // starting index in tasks_ for each step, plus sentinel tasks_.size()
    const std::uint16_t* pictures_[2] = {};
    std::size_t stride_ = 0;
};

Butteraugli::Butteraugli(const JxlLinearRgb& source_reading, const JxlLinearRgb& test_reading, std::size_t width,
                         std::size_t height, float intensity_target, std::size_t threads)
    : engine_(std::make_unique<Engine>(source_reading, test_reading, width, height, intensity_target, threads)) {}
Butteraugli::~Butteraugli() = default;
Butteraugli::Butteraugli(Butteraugli&&) noexcept = default;
Butteraugli& Butteraugli::operator=(Butteraugli&&) noexcept = default;

std::size_t Butteraugli::memory_bytes(std::size_t width, std::size_t height, std::size_t threads) {
    using namespace butteraugli;
    const std::size_t map = width * height * sizeof(float);
    if (width < 8 || height < 8) return map;  // matches Engine: no comparison or rings
    const bool has_half = (width + 1) / 2 >= 8 && (height + 1) / 2 >= 8;
    const Schedule schedule = make_schedule(height, (height + 1) / 2, has_half, band_rows(threads));
    // Per-thread scratch peak: 7 rows for CompareRow, or 2 * kStageChunkRows for Mf/Hf.
    const std::size_t scratch = threads * std::max<std::size_t>(7, 2 * kStageChunkRows) * row_floats(width);
    return map + (ring_floats(schedule, width, has_half ? 2 : 1) + scratch) * sizeof(float);
}

std::size_t Butteraugli::width() const { return engine_->width(); }
std::size_t Butteraugli::height() const { return engine_->height(); }

const std::vector<float>& Butteraugli::distortion_map(const std::uint16_t* source, const std::uint16_t* test,
                                                      std::size_t stride) {
    return engine_->distortion_map(source, test, stride);
}

void Butteraugli::run_each(std::size_t count, const std::function<void(std::size_t)>& fn) {
    engine_->run_each(count, fn);
}

}  // namespace vml
