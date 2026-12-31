// Per-frame score statistics (compute_stats()) and metric-specific score
// aggregation (aggregate_scores()).
//
// Summations follow NumPy's exact pairwise summation order (numpy_sum()) so
// results match to the last ULP on Windows (and 12 significant digits elsewhere).
#pragma once

#include <cstddef>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "vml/metrics.h"

namespace vml {

// Count and percentage of valid frames falling within a score band (e.g. "> 95").
struct ThresholdCount {
    Threshold threshold;
    std::size_t count;
    double percentage;  // percentage of non-NaN frames
};

struct ScoreStats {
    std::size_t count = 0;      // valid (non-NaN) frame count
    std::size_t identical = 0;  // frames scoring +inf (zero distortion)
    double mean = 0.0;          // metric-specific aggregate score
    double harmonic_mean = 0.0; // Netflix libvmaf shifted harmonic mean: n / sum(1 / (max(0, x) + 1)) - 1
    double median = 0.0;
    double stdev = 0.0;         // population standard deviation over finite frames only
    double minimum = 0.0;
    double maximum = 0.0;
    // Worst-frame tail percentiles: 10th, 5th, 1st, and 0.1st percentiles for
    // higher-is-better metrics, or 90th, 95th, 99th, and 99.9th for
    // lower-is-better metrics (e.g. Butteraugli).
    double worst_10_percent = 0.0;
    double worst_5_percent = 0.0;
    double worst_1_percent = 0.0;
    double worst_0_1_percent = 0.0;
    std::vector<ThresholdCount> thresholds;
    bool worst_is_high = false;
};

// Maps a statistic name ("mean", "median", "stdev", "min", "max", "worst_10",
// "worst_5", "worst_1", "worst_0_1") to its ScoreStats member pointer, or nullptr.
double ScoreStats::* score_statistic(std::string_view name);
// Returns the tail share label for a worst-tail stat name (e.g. "0.1%" for
// "worst_0_1"), or empty if not a worst-tail stat.
std::string_view worst_tail_share(std::string_view name);

// Pairwise sum matching NumPy's np.sum() exact accumulation order (O(log n) error growth).
double numpy_sum(std::span<const double> values);

namespace detail {

// Exact port of NumPy's float64 pairwise_sum (numpy/_core/src/umath/loops_utils.h.src):
// <8 elements summed linearly; <=128 summed in 8 interleaved accumulators combined
// pairwise; >128 recursively split at a multiple of 8. Calls `value(i)` once in order.
template <typename Value>
double pairwise_sum(std::size_t begin, std::size_t end, const Value& value) {
    const std::size_t n = end - begin;
    if (n < 8) {
        double sum = 0.0;
        for (std::size_t i = begin; i < end; ++i) {
            sum += value(i);
        }
        return sum;
    }
    if (n <= 128) {
        // 8 lane accumulators: lane j sums indices j, j+8, j+16, ...
        double sums[8];
        for (std::size_t j = 0; j < 8; ++j) {
            sums[j] = value(begin + j);
        }
        std::size_t i = 8;
        for (; i < n - n % 8; i += 8) {
            for (std::size_t j = 0; j < 8; ++j) {
                sums[j] += value(begin + i + j);
            }
        }
        double sum = ((sums[0] + sums[1]) + (sums[2] + sums[3])) + ((sums[4] + sums[5]) + (sums[6] + sums[7]));
        for (; i < n; ++i) {  // remaining n % 8 elements
            sum += value(begin + i);
        }
        return sum;
    }
    std::size_t half = n / 2;
    half -= half % 8;
    return pairwise_sum(begin, begin + half, value) + pairwise_sum(begin + half, end, value);
}

// Recursively partitions [begin, end) into chunks of at most `largest` (>=128)
// matching pairwise_sum()'s exact split points, combining chunk results pairwise.
template <typename Part>
double join_pairwise_parts(std::size_t begin, std::size_t end, std::size_t largest, const Part& part) {
    const std::size_t n = end - begin;
    if (n <= largest) {
        return part(begin, end);
    }
    std::size_t half = n / 2;
    half -= half % 8;
    const double left = join_pairwise_parts(begin, begin + half, largest, part);
    return left + join_pairwise_parts(begin + half, end, largest, part);
}

}  // namespace detail

// numpy_sum() of values made block by block: `block(begin, end)` returns detail::pairwise_sum of values [begin, end), at
// most 128 of them. Larger parts of the sum run side by side through `run_each(n, fn)`, which calls fn(0) to fn(n - 1).
template <typename Block, typename RunEach>
double numpy_sum_of_blocks(std::size_t count, const Block& block, const RunEach& run_each) {
    constexpr std::size_t largest_block = 128;
    constexpr std::size_t largest_part = 65536;
    struct Part {
        std::size_t begin;
        std::size_t end;
        double sum;
    };
    std::vector<Part> parts;
    detail::join_pairwise_parts(0, count, largest_part, [&parts](std::size_t begin, std::size_t end) {
        parts.push_back({begin, end, 0.0});
        return 0.0;
    });
    run_each(parts.size(), [&parts, &block](std::size_t i) {
        parts[i].sum = detail::join_pairwise_parts(parts[i].begin, parts[i].end, largest_block, block);
    });
    std::size_t next = 0;
    // NumPy starts from the additive identity 0.0.
    return 0.0 + detail::join_pairwise_parts(0, count, largest_part, [&parts, &next](std::size_t, std::size_t) {
        return parts[next++].sum;
    });
}

// Median of a sorted span (matches np.median).
double numpy_median(std::span<const double> ordered);

// Aggregates per-frame scores using `aggregation` (ignoring NaN, preserving +inf
// for zero-error frames in XPSNR/PSNR-HVS-M). Returns nullopt if no valid scores exist.
std::optional<double> aggregate_scores(std::span<const double> values, MetricAggregation aggregation);
std::optional<double> aggregate_scores(std::span<const float> values, MetricAggregation aggregation);

// Computes full ScoreStats (excluding NaN frames) with optional score-band
// counts (`thresholds`). Returns all zeros if no valid frames remain.
ScoreStats compute_stats(std::span<const double> values, std::span<const Threshold> thresholds,
                         MetricAggregation aggregation, MetricDirection direction);

ScoreStats compute_stats(std::span<const float> values, const MetricDefinition& metric,
                         std::span<const Threshold> thresholds);
inline ScoreStats compute_stats(std::span<const float> values, const MetricDefinition& metric) {
    return compute_stats(values, metric, metric.thresholds);
}

}  // namespace vml
