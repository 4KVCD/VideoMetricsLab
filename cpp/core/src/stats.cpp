#include "vml/stats.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <limits>

namespace vml {

namespace {

constexpr double infinity = std::numeric_limits<double>::infinity();
constexpr double not_a_number = std::numeric_limits<double>::quiet_NaN();

// Apply transforms as the pairwise reduction reads each value. Keep NumPy's
// reduction order and +0.0 identity without allocating a transformed array.
template <typename Value>
double mean_of(std::size_t n, const Value& value) {
    return (0.0 + detail::pairwise_sum(0, n, value)) / static_cast<double>(n);
}

double numpy_mean(std::span<const double> values) {
    return numpy_sum(values) / static_cast<double>(values.size());
}

double deviation(std::span<const double> values, double mean) {
    return std::sqrt(mean_of(values.size(), [&](std::size_t i) {
        const double delta = values[i] - mean;
        return delta * delta;
    }));
}

// Index range for linear interpolation of the q-th percentile over `count` sorted values
// (lower == upper when position is an integer). Shared by compute_stats and percentile().
struct PercentileRanks {
    double position;
    std::size_t lower;
    std::size_t upper;
};

PercentileRanks percentile_ranks(std::size_t count, double q) {
    const double position = static_cast<double>(count - 1) * q / 100.0;
    return {position, static_cast<std::size_t>(std::floor(position)), static_cast<std::size_t>(std::ceil(position))};
}

// Linearly interpolated q-th percentile (matching numpy). Requires only the two ranks
// from percentile_ranks() to be in sorted position.
double percentile(std::span<const double> ordered, double q) {
    const PercentileRanks at = percentile_ranks(ordered.size(), q);
    const double a = ordered[at.lower];
    const double b = ordered[at.upper];
    if (at.lower == at.upper || a == b) {
        return a;
    }
    // Interpolating between a finite value and +/-inf yields that infinity; between -inf and +inf is NaN.
    if (std::isinf(a) || std::isinf(b)) {
        if (a == -infinity && b == infinity) {
            return not_a_number;
        }
        return std::isinf(a) ? a : b;
    }
    return a + (b - a) * (at.position - std::floor(at.position));
}

// Partitions `values[first, last)` so each index in `ranks` (strictly ascending, in bounds)
// holds its sorted value. Recurses on the middle rank via std::nth_element in O(n log k)
// instead of a full O(n log n) sort, since we only need ~12 order statistics over long videos.
void place_ranks(std::vector<double>& values, std::size_t first, std::size_t last,
                 std::span<const std::size_t> ranks) {
    if (ranks.empty()) {
        return;
    }
    const std::size_t middle = ranks.size() / 2;
    const auto at = [&values](std::size_t index) { return values.begin() + static_cast<std::ptrdiff_t>(index); };
    std::nth_element(at(first), at(ranks[middle]), at(last));
    place_ranks(values, first, ranks[middle], ranks.first(middle));
    place_ranks(values, ranks[middle] + 1, last, ranks.subspan(middle + 1));
}

// For XPSNR and PSNR-HVS-M average errors, with +inf contributing zero error.
template <typename Scores>
double aggregate(const Scores& data, MetricAggregation aggregation) {
    if (aggregation == MetricAggregation::arithmetic) {
        return mean_of(data.size(), [&](std::size_t i) { return static_cast<double>(data[i]); });
    }
    const double scale = aggregation == MetricAggregation::square_mean_root_db ? 20.0 : 10.0;
    const double mean = mean_of(data.size(), [&](std::size_t i) { return std::pow(10.0, -data[i] / scale); });
    return mean <= 0.0 ? infinity : -scale * std::log10(mean);
}

template <typename T>
std::vector<double> without_nan(std::span<const T> values) {
    std::vector<double> kept;
    kept.reserve(values.size());
    std::copy_if(values.begin(), values.end(), std::back_inserter(kept), [](double v) { return !std::isnan(v); });
    return kept;
}

template <typename T>
std::optional<double> valid_mean(std::span<const T> values, MetricAggregation aggregation) {
    if (values.empty()) return std::nullopt;
    // A finite arithmetic sum (or a single sign of infinity) rules out a NaN input.
    // Screen dB values first, so we never repeat their expensive power conversions.
    if (aggregation == MetricAggregation::arithmetic) {
        const double mean = aggregate(values, aggregation);
        if (!std::isnan(mean)) return mean;
    } else if (std::ranges::none_of(values, [](double value) { return std::isnan(value); })) {
        return aggregate(values, aggregation);
    }
    const auto kept = without_nan(values);
    if (kept.empty()) return std::nullopt;
    return aggregate(kept, aggregation);
}

// Maps a CLI/API statistic name to its ScoreStats member and optional worst-tail percentage label.
struct NamedStatistic {
    std::string_view name;
    double ScoreStats::*value;
    std::string_view tail_share = {};
};
constexpr NamedStatistic named_statistics[] = {{"mean", &ScoreStats::mean},
                                               {"harmonic_mean", &ScoreStats::harmonic_mean},
                                               {"median", &ScoreStats::median},
                                               {"stdev", &ScoreStats::stdev},
                                               {"min", &ScoreStats::minimum},
                                               {"max", &ScoreStats::maximum},
                                               {"worst_10", &ScoreStats::worst_10_percent, "10%"},
                                               {"worst_5", &ScoreStats::worst_5_percent, "5%"},
                                               {"worst_1", &ScoreStats::worst_1_percent, "1%"},
                                               {"worst_0_1", &ScoreStats::worst_0_1_percent, "0.1%"}};

const NamedStatistic* named_statistic(std::string_view name) {
    const auto* const found = std::find_if(std::begin(named_statistics), std::end(named_statistics),
                                           [name](const NamedStatistic& statistic) { return statistic.name == name; });
    return found != std::end(named_statistics) ? found : nullptr;
}

}  // namespace

double ScoreStats::* score_statistic(std::string_view name) {
    const NamedStatistic* const statistic = named_statistic(name);
    return statistic != nullptr ? statistic->value : nullptr;
}

std::string_view worst_tail_share(std::string_view name) {
    const NamedStatistic* const statistic = named_statistic(name);
    return statistic != nullptr ? statistic->tail_share : std::string_view();
}

double numpy_median(std::span<const double> ordered) {
    const std::size_t middle = ordered.size() / 2;
    return ordered.size() % 2 == 1 ? numpy_mean(ordered.subspan(middle, 1)) : numpy_mean(ordered.subspan(middle - 1, 2));
}

double numpy_sum(std::span<const double> values) {
    // Start from +0.0 to match numpy's reduction identity (preserving +0.0 on empty/all -0.0).
    return 0.0 + detail::pairwise_sum(0, values.size(), [values](std::size_t i) { return values[i]; });
}

std::optional<double> aggregate_scores(std::span<const double> values, MetricAggregation aggregation) {
    return valid_mean(values, aggregation);
}

std::optional<double> aggregate_scores(std::span<const float> values, MetricAggregation aggregation) {
    return valid_mean(values, aggregation);
}

namespace {

ScoreStats statistics(std::vector<double> data, std::span<const Threshold> thresholds,
                      MetricAggregation aggregation, MetricDirection direction) {
    ScoreStats stats;
    stats.worst_is_high = direction == MetricDirection::lower_is_better;
    const std::size_t n = data.size();
    if (n == 0) {
        return stats;
    }
    stats.count = n;

    // Preserve input order for reductions before selecting ranks in place.
    stats.mean = aggregate(data, aggregation);
    // Shifted harmonic mean matching Netflix libvmaf's harmonic_mean pooling:
    // n / sum(1 / (max(0, x_i) + 1)) - 1 (avoids collapsing to 0 on a single 0-score frame).
    const double mean_reciprocal = mean_of(n, [&](std::size_t i) { return 1.0 / (std::max(0.0, data[i]) + 1.0); });
    stats.harmonic_mean = mean_reciprocal <= 0.0 ? infinity : (1.0 / mean_reciprocal) - 1.0;
    if (std::ranges::all_of(data, [](double value) { return std::isfinite(value); })) {
        stats.stdev = deviation(data, aggregation == MetricAggregation::arithmetic ? stats.mean : numpy_mean(data));
    } else {
        // Both infinities count toward ranks and bands. Only +inf means identical.
        std::vector<double> finite;
        finite.reserve(n);
        for (double value : data) {
            if (std::isfinite(value)) finite.push_back(value);
            else if (value == infinity) ++stats.identical;
        }
        stats.stdev = finite.empty() ? not_a_number : deviation(finite, numpy_mean(finite));
    }

    // Partition only the ranks needed for min, max, median, and worst-tail percentiles
    // (order statistics remain well-defined when infinities are present).
    const auto tail_percentile = [&stats](double percent_of_frames) {
        return stats.worst_is_high ? 100.0 - percent_of_frames : percent_of_frames;
    };
    constexpr std::array<double, 4> tails{10.0, 5.0, 1.0, 0.1};
    std::array<std::size_t, 4 + 2 * tails.size()> ranks{0, (n - 1) / 2, n / 2, n - 1};
    auto next = ranks.begin() + 4;
    for (const double tail : tails) {
        const PercentileRanks at = percentile_ranks(n, tail_percentile(tail));
        *next++ = at.lower;
        *next++ = at.upper;
    }
    std::sort(ranks.begin(), ranks.end());
    const auto end = std::unique(ranks.begin(), ranks.end());
    place_ranks(data, 0, n, std::span(ranks.begin(), end));
    const auto worst_tail = [&](double percent_of_frames) {
        return percentile(data, tail_percentile(percent_of_frames));
    };
    stats.worst_10_percent = worst_tail(10.0);
    stats.worst_5_percent = worst_tail(5.0);
    stats.worst_1_percent = worst_tail(1.0);
    stats.worst_0_1_percent = worst_tail(0.1);

    for (const Threshold& threshold : thresholds) {
        const auto count = static_cast<std::size_t>(std::count_if(data.begin(), data.end(), [&threshold](double v) {
            return threshold.comparison == '>' ? v > threshold.value : v < threshold.value;
        }));
        stats.thresholds.push_back({threshold, count, 100.0 * static_cast<double>(count) / static_cast<double>(n)});
    }

    stats.median = numpy_median(data);
    stats.minimum = data.front();
    stats.maximum = data.back();
    return stats;
}

}  // namespace

ScoreStats compute_stats(std::span<const double> values, std::span<const Threshold> thresholds,
                         MetricAggregation aggregation, MetricDirection direction) {
    return statistics(without_nan(values), thresholds, aggregation, direction);
}

ScoreStats compute_stats(std::span<const float> values, const MetricDefinition& metric,
                         std::span<const Threshold> thresholds) {
    return statistics(without_nan(values), thresholds, metric.aggregation, metric.direction);
}

}  // namespace vml
