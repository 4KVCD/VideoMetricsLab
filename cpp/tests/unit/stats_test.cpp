#include "vml/stats.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "reference.h"

namespace vml {
namespace {

using Json = nlohmann::json;
using test::reference_number;

struct Statistic {
    const char* field;
    const char* name;
    double ScoreStats::*member;
    const char* tail = "";
};
constexpr Statistic statistics[] = {
    {"mean", "mean", &ScoreStats::mean},
    {"median", "median", &ScoreStats::median},
    {"stdev", "stdev", &ScoreStats::stdev},
    {"minimum", "min", &ScoreStats::minimum},
    {"maximum", "max", &ScoreStats::maximum},
    {"worst_10_percent", "worst_10", &ScoreStats::worst_10_percent, "10%"},
    {"worst_5_percent", "worst_5", &ScoreStats::worst_5_percent, "5%"},
    {"worst_1_percent", "worst_1", &ScoreStats::worst_1_percent, "1%"},
    {"worst_0_1_percent", "worst_0_1", &ScoreStats::worst_0_1_percent, "0.1%"},
};

TEST(Stats, TimelineAndStandaloneMeansAgreeWhenSamplesAreMissingOrIdentical) {
    const auto& metric = metric_definition("xpsnr");
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    std::vector<float> samples(257, 33.5F);
    samples[0] = nan;
    samples[128] = inf;
    samples.back() = 14.25F;
    const auto stats = compute_stats(samples, metric);
    EXPECT_EQ(stats.count, 256U);
    EXPECT_EQ(stats.identical, 1U);
    EXPECT_EQ(stats.mean, aggregate_scores(samples, metric.aggregation));
    std::vector<double> reference(254, 33.5);
    reference.push_back(14.25);
    EXPECT_EQ(stats.stdev, compute_stats(reference, {}, metric.aggregation, metric.direction).stdev);
    EXPECT_FALSE(aggregate_scores(std::vector<float>{nan, nan}, metric.aggregation));
}

// An identical frame contributes zero error but still counts toward the mean.
TEST(Stats, PsnrHvsAveragesTheFramesError) {
    const double infinity = std::numeric_limits<double>::infinity();
    const auto mean = [](const std::vector<double>& scores) {
        return compute_stats(scores, {}, MetricAggregation::mean_error_db, MetricDirection::higher_is_better).mean;
    };
    EXPECT_NEAR(mean({30.0, infinity, 40.0}), -10.0 * std::log10((1e-3 + 1e-4) / 3), 1e-12);
    EXPECT_EQ(mean({infinity, infinity}), infinity);
}

void expect_same(const Json& expected, double actual, const char* field) {
    EXPECT_TRUE(test::same_number(reference_number(expected), actual)) << field << ": " << expected << " vs " << actual;
}

TEST(Stats, ComputeStatsGivesThePythonAppsStatistics) {
    const std::map<std::string, MetricAggregation> aggregations{
        {"arithmetic", MetricAggregation::arithmetic}, {"square_mean_root", MetricAggregation::square_mean_root_db},
        {"mean_error_db", MetricAggregation::mean_error_db}};
    const std::map<std::string, MetricDirection> directions{
        {"higher_is_better", MetricDirection::higher_is_better}, {"lower_is_better", MetricDirection::lower_is_better}};
    const auto reference = test::load_reference("stats.json");
    std::map<std::string, std::vector<double>> shapes;
    for (const auto& [name, values] : reference.at("shapes").items()) {
        SCOPED_TRACE(name);
        shapes.emplace(name, test::reference_numbers(values));
    }

    const auto check = [&](const Json& item) {
        const auto& values = shapes.at(item.at("shape").get<std::string>());
        const auto aggregation = aggregations.at(item.at("aggregation").get<std::string>());
        const auto direction = directions.at(item.at("direction").get<std::string>());
        std::vector<Threshold> thresholds;
        for (const auto& band : item.at("thresholds").get_ref<const Json::array_t&>()) {
            const auto op = band.at(0).get<std::string>();
            ASSERT_TRUE(op == "<" || op == ">") << op;
            thresholds.push_back({op.front(), reference_number(band.at(1))});
        }
        const auto stats = compute_stats(values, thresholds, aggregation, direction);
        const auto& expected = item.at("expected");
        EXPECT_EQ(expected.at("count"), stats.count);
        EXPECT_EQ(expected.at("identical"), stats.identical);
        EXPECT_EQ(expected.at("worst_is_high"), stats.worst_is_high);
        for (const auto& stat : statistics) expect_same(expected.at(stat.field), stats.*stat.member, stat.field);

        const auto aggregate = aggregate_scores(values, aggregation);
        ASSERT_EQ(aggregate.has_value(), !item.at("aggregate").is_null());
        if (aggregate) expect_same(item.at("aggregate"), *aggregate, "aggregate");

        const auto& bands = expected.at("thresholds").get_ref<const Json::array_t&>();
        ASSERT_EQ(stats.thresholds.size(), bands.size());
        ASSERT_EQ(bands.size(), stats.count ? thresholds.size() : 0U);
        for (std::size_t i = 0; i < bands.size(); ++i) {
            SCOPED_TRACE(i);
            const auto& actual = stats.thresholds[i];
            EXPECT_EQ(actual.threshold.comparison, thresholds[i].comparison);
            EXPECT_EQ(actual.threshold.value, thresholds[i].value);
            EXPECT_EQ(bands[i].at("count"), actual.count);
            expect_same(bands[i].at("percentage"), actual.percentage, "percentage");
        }
    };
    const auto& cases = reference.at("cases");
    EXPECT_EQ(cases.size(), 224U);
    for (const auto& item : cases) {
        SCOPED_TRACE(item.at("name").get<std::string>());
        EXPECT_NO_THROW(check(item));
    }
}

TEST(Stats, OrderStatisticsDoNotDependOnTheScoresOrder) {
    const double infinity = std::numeric_limits<double>::infinity();
    const auto order = [](const std::vector<double>& scores, MetricDirection direction) {
        return compute_stats(scores, {}, MetricAggregation::arithmetic, direction);
    };
    // Interpolation between opposite infinities gives NaN.
    const auto extremes = order({-infinity, infinity}, MetricDirection::higher_is_better);
    EXPECT_TRUE(std::isnan(extremes.median));
    for (const auto& stat : statistics) {
        if (!*stat.tail) continue;
        EXPECT_TRUE(std::isnan(extremes.*stat.member)) << stat.field;
    }

    const std::vector<double> often{0.0, -0.0, 1.5, 40.0, 40.0, 95.0, infinity, -infinity};
    std::mt19937 random(7);
    std::uniform_int_distribution<std::size_t> pick(0, often.size() * 2);
    std::uniform_real_distribution<double> any(-10.0, 100.0);
    const auto same = [](double a, double b) { return (std::isnan(a) && std::isnan(b)) || a == b; };
    for (const std::size_t count : {1, 2, 3, 10, 101, 5000}) {
        for (const MetricDirection direction : {MetricDirection::higher_is_better, MetricDirection::lower_is_better}) {
            std::vector<double> scores;
            for (std::size_t i = 0; i < count; ++i) {
                const std::size_t kind = pick(random);
                scores.push_back(kind < often.size() ? often[kind] : any(random));
            }
            std::shuffle(scores.begin(), scores.end(), random);
            std::vector<double> sorted = scores;
            std::sort(sorted.begin(), sorted.end());
            const auto shuffled = order(scores, direction);
            const auto in_order = order(sorted, direction);
            for (const auto& stat : statistics) {
                if (stat.member == &ScoreStats::mean || stat.member == &ScoreStats::stdev) continue;
                SCOPED_TRACE(stat.field);
                EXPECT_TRUE(same(shuffled.*stat.member, in_order.*stat.member))
                    << count << " scores: " << shuffled.*stat.member << " vs " << in_order.*stat.member;
            }
        }
    }
}

TEST(Stats, EachStatisticHasItsName) {
    for (const auto& stat : statistics) {
        SCOPED_TRACE(stat.name);
        EXPECT_EQ(score_statistic(stat.name), stat.member);
        EXPECT_EQ(worst_tail_share(stat.name), stat.tail);
    }
    EXPECT_EQ(score_statistic("worst_0.1"), nullptr);
    EXPECT_EQ(score_statistic("harmonic_mean"), &ScoreStats::harmonic_mean);
}

TEST(Stats, HarmonicMeanMatchesLibvmafShiftedFormula) {
    const auto run = [](const std::vector<double>& scores) {
        return compute_stats(scores, {}, MetricAggregation::arithmetic, MetricDirection::higher_is_better);
    };
    const auto vmaf = run({95.0, 95.0, 95.0, 95.0, 95.0, 95.0, 95.0, 95.0, 95.0, 30.0});
    const double expected = 10.0 / (9.0 / 96.0 + 1.0 / 31.0) - 1.0;
    EXPECT_NEAR(vmaf.harmonic_mean, expected, 1e-12);
    EXPECT_LT(vmaf.harmonic_mean, vmaf.mean);

    // A single 0.0 frame does not collapse the whole video to 0.0, and negative values clamp to 0.
    const auto with_zero = run({100.0, 0.0});
    const auto with_negative = run({100.0, -5.0});
    EXPECT_NEAR(with_zero.harmonic_mean, 2.0 / (1.0 / 101.0 + 1.0) - 1.0, 1e-12);
    EXPECT_EQ(with_negative.harmonic_mean, with_zero.harmonic_mean);

    // All +inf scores produce +inf.
    const double inf = std::numeric_limits<double>::infinity();
    const auto all_inf = run({inf, inf});
    EXPECT_TRUE(std::isinf(all_inf.harmonic_mean) && all_inf.harmonic_mean > 0.0);
}

}  // namespace
}  // namespace vml
