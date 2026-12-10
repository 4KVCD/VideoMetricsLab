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

double pairwise_sum(std::span<const double> values) {
    return detail::pairwise_sum(0, values.size(), [values](std::size_t i) { return values[i]; });
}

// np.mean.
double numpy_mean(std::span<const double> values) {
    return numpy_sum(values) / static_cast<double>(values.size());
}

// np.std: the population standard deviation, in numpy's two passes.
double numpy_std(std::span<const double> values) {
    const double mean = numpy_mean(values);
    std::vector<double> squares(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        const double deviation = values[i] - mean;
        squares[i] = deviation * deviation;
    }
    return std::sqrt(numpy_mean(squares));
}

// Where the q-th percentile of `count` sorted values lies: its position, and
// the ranks of the two values it falls between (one rank twice where it
// lands on one). The ranks compute_stats puts in place and the ones
// percentile reads, so one calculation.
struct PercentileRanks {
    double position;
    std::size_t lower;
    std::size_t upper;
};

PercentileRanks percentile_ranks(std::size_t count, double q) {
    const double position = static_cast<double>(count - 1) * q / 100.0;
    return {position, static_cast<std::size_t>(std::floor(position)), static_cast<std::size_t>(std::ceil(position))};
}

// The q-th percentile of values, interpolated linearly as numpy does. Only
// the two ranks percentile_ranks names need be where a sort would put them.
double percentile(std::span<const double> ordered, double q) {
    const PercentileRanks at = percentile_ranks(ordered.size(), q);
    const double a = ordered[at.lower];
    const double b = ordered[at.upper];
    if (at.lower == at.upper || a == b) {
        return a;
    }
    // Between a finite value and an infinity, every point in between is
    // infinite. Between opposite infinities, it is undefined.
    if (std::isinf(a) || std::isinf(b)) {
        if (a == -infinity && b == infinity) {
            return not_a_number;
        }
        return std::isinf(a) ? a : b;
    }
    return a + (b - a) * (at.position - std::floor(at.position));
}

// Puts the values at `ranks` (ascending, no repeats, each in [first, last))
// of values[first, last) where a sort would put them; the rest stay in some
// order. The middle rank's goes in place by nth_element, which leaves the
// values not above it before it and those not below after it, then each
// side's ranks within that side: O(n log k) for k ranks, where a sort is
// O(n log n). The statistics read a dozen ranks of hours of frames.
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

// The frames' errors averaged, in decibels: -scale * log10(mean(10^(-dB /
// scale))). An identical frame (+inf) adds 0 to the sum and 1 to the count.
double error_mean_db(std::span<const double> decibels, double scale) {
    std::vector<double> distortion(decibels.size());
    for (std::size_t i = 0; i < decibels.size(); ++i) {
        distortion[i] = std::pow(10.0, -decibels[i] / scale);
    }
    const double mean = numpy_mean(distortion);
    // With every frame identical there is no error to average, and infinity
    // is FFmpeg's answer too.
    return mean <= 0.0 ? infinity : -scale * std::log10(mean);
}

// aggregate_scores of scores that have no NaN, at least one of them. XPSNR's
// is FFmpeg's own average written in the per-frame values (stats.py explains
// the derivation); PSNR-HVS-M's averages its error as Daala's tool does.
double aggregate(std::span<const double> data, MetricAggregation aggregation) {
    switch (aggregation) {
    case MetricAggregation::square_mean_root_db:
        return error_mean_db(data, 20.0);
    case MetricAggregation::mean_error_db:
        return error_mean_db(data, 10.0);
    case MetricAggregation::arithmetic:
        break;
    }
    return numpy_mean(data);
}

std::vector<double> without_nan(std::span<const double> values) {
    std::vector<double> kept;
    kept.reserve(values.size());
    std::copy_if(values.begin(), values.end(), std::back_inserter(kept), [](double v) { return !std::isnan(v); });
    return kept;
}

// A statistic's name, and the share of the frames a worst frames' tail is of.
struct NamedStatistic {
    std::string_view name;
    double ScoreStats::*value;
    std::string_view tail_share = {};
};
constexpr NamedStatistic named_statistics[] = {{"mean", &ScoreStats::mean},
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
    // numpy's reduction starts from addition's identity, 0.0.
    return 0.0 + pairwise_sum(values);
}

std::optional<double> aggregate_scores(std::span<const double> values, MetricAggregation aggregation) {
    const std::vector<double> data = without_nan(values);
    if (data.empty()) {
        return std::nullopt;
    }
    return aggregate(data, aggregation);
}

ScoreStats compute_stats(std::span<const double> values, std::span<const Threshold> thresholds,
                         MetricAggregation aggregation, MetricDirection direction) {
    ScoreStats stats;
    stats.worst_is_high = direction == MetricDirection::lower_is_better;
    const std::vector<double> data = without_nan(values);
    const std::size_t n = data.size();
    if (n == 0) {
        return stats;
    }
    stats.count = n;

    // A frame identical to the source scores +inf, which XPSNR reports as it
    // is. Such frames are counted, the mean handles them by the metric's way
    // of averaging, and the bands below include them: "better than 38 dB" is
    // exactly what a perfect frame is.
    stats.identical = static_cast<std::size_t>(std::count(data.begin(), data.end(), infinity));
    std::vector<double> finite;
    finite.reserve(n);
    std::copy_if(data.begin(), data.end(), std::back_inserter(finite), [](double v) { return std::isfinite(v); });

    // The values every order statistic below reads, put where a sort would
    // put them (place_ranks): the first, the last, the median's and each
    // worst tail's two. Order statistics are well defined with infinities
    // present.
    const auto tail_percentile = [&stats](double percent_of_frames) {
        return stats.worst_is_high ? 100.0 - percent_of_frames : percent_of_frames;
    };
    constexpr std::array<double, 4> tails{10.0, 5.0, 1.0, 0.1};
    std::vector<std::size_t> ranks{0, (n - 1) / 2, n / 2, n - 1};
    for (const double tail : tails) {
        const PercentileRanks at = percentile_ranks(n, tail_percentile(tail));
        ranks.push_back(at.lower);
        ranks.push_back(at.upper);
    }
    std::sort(ranks.begin(), ranks.end());
    ranks.erase(std::unique(ranks.begin(), ranks.end()), ranks.end());
    std::vector<double> ordered = data;
    place_ranks(ordered, 0, n, ranks);
    // When every frame is +inf (or every one -inf), so is every percentile.
    const bool all_one_infinity = std::isinf(ordered.front()) && ordered.front() == ordered.back();
    const auto worst_tail = [&](double percent_of_frames) {
        if (all_one_infinity) {
            return ordered.front();
        }
        return percentile(ordered, tail_percentile(percent_of_frames));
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

    stats.mean = aggregate(data, aggregation);
    // The standard deviation is over the finite frames only: a spread of NaN
    // whenever one frame happens to be identical says less than the spread
    // of the frames that do differ.
    stats.stdev = finite.empty() ? not_a_number : numpy_std(finite);
    stats.median = numpy_median(ordered);
    stats.minimum = ordered.front();
    stats.maximum = ordered.back();
    return stats;
}

}  // namespace vml
