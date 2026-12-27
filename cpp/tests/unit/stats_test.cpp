#include "vml/stats.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "reference.h"

namespace vml {
namespace {

MetricAggregation aggregation_named(const std::string& name) {
    return name == "square_mean_root" ? MetricAggregation::square_mean_root_db
           : name == "mean_error_db"      ? MetricAggregation::mean_error_db
                                          : MetricAggregation::arithmetic;
}

MetricDirection direction_named(const std::string& name) {
    return name == "lower_is_better" ? MetricDirection::lower_is_better : MetricDirection::higher_is_better;
}

void expect_same(const nlohmann::json& expected, double actual, const char* what) {
    const double value = *test::reference_number(expected);
    EXPECT_TRUE(test::same_number(value, actual)) << what << ": Python " << expected << ", C++ " << actual;
}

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

// PSNR-HVS-M's average is the mean of the frames' error, as Daala's tool
// averages it: -10 log10(mean(10^(-dB / 10))). An identical frame (+inf)
// adds no error but counts; with every frame identical the average is +inf.
TEST(Stats, PsnrHvsAveragesTheFramesError) {
    const double infinity = std::numeric_limits<double>::infinity();
    const ScoreStats stats = compute_stats(std::vector<double>{30.0, infinity, 40.0}, {},
                                           MetricAggregation::mean_error_db, MetricDirection::higher_is_better);
    EXPECT_NEAR(stats.mean, -10.0 * std::log10((1e-3 + 0.0 + 1e-4) / 3), 1e-12);
    EXPECT_EQ(compute_stats(std::vector<double>{infinity, infinity}, {}, MetricAggregation::mean_error_db,
                            MetricDirection::higher_is_better)
                  .mean,
              infinity);
}

// Every statistic the app shows, over the shapes of data it meets, is stats.json's.
TEST(Stats, ComputeStatsGivesThePythonAppsStatistics) {
    const nlohmann::json reference = test::load_reference("stats.json");
    ASSERT_FALSE(reference["cases"].empty());
    for (const nlohmann::json& item : reference["cases"]) {
        SCOPED_TRACE(item["name"].get<std::string>());
        const std::vector<double> values = test::reference_numbers(reference["shapes"][item["shape"].get<std::string>()]);
        std::vector<Threshold> thresholds;
        for (const nlohmann::json& band : item["thresholds"]) {
            thresholds.push_back({band[0].get<std::string>()[0], *test::reference_number(band[1])});
        }
        const MetricAggregation aggregation = aggregation_named(item["aggregation"].get<std::string>());
        const ScoreStats stats =
            compute_stats(values, thresholds, aggregation, direction_named(item["direction"].get<std::string>()));

        const nlohmann::json& expected = item["expected"];
        EXPECT_EQ(stats.count, expected["count"].get<std::size_t>());
        EXPECT_EQ(stats.identical, expected["identical"].get<std::size_t>());
        EXPECT_EQ(stats.worst_is_high, expected["worst_is_high"].get<bool>());
        expect_same(expected["mean"], stats.mean, "mean");
        expect_same(expected["median"], stats.median, "median");
        expect_same(expected["stdev"], stats.stdev, "stdev");
        expect_same(expected["minimum"], stats.minimum, "minimum");
        expect_same(expected["maximum"], stats.maximum, "maximum");
        expect_same(expected["worst_10_percent"], stats.worst_10_percent, "worst 10%");
        expect_same(expected["worst_5_percent"], stats.worst_5_percent, "worst 5%");
        expect_same(expected["worst_1_percent"], stats.worst_1_percent, "worst 1%");
        expect_same(expected["worst_0_1_percent"], stats.worst_0_1_percent, "worst 0.1%");
        ASSERT_EQ(stats.thresholds.size(), expected["thresholds"].size());
        for (std::size_t t = 0; t < stats.thresholds.size(); ++t) {
            EXPECT_EQ(stats.thresholds[t].count, expected["thresholds"][t]["count"].get<std::size_t>());
            expect_same(expected["thresholds"][t]["percentage"], stats.thresholds[t].percentage, "band percentage");
        }

        const std::optional<double> aggregate = aggregate_scores(values, aggregation);
        ASSERT_EQ(aggregate.has_value(), !item["aggregate"].is_null());
        if (aggregate) {
            expect_same(item["aggregate"], *aggregate, "aggregate");
        }
    }
}

// The median, the minimum, the maximum and the worst tails are of the
// scores, not of their order: shuffled, they give what sorted scores give,
// with long runs of one score, infinities and both zeros among them.
TEST(Stats, OrderStatisticsDoNotDependOnTheScoresOrder) {
    const double infinity = std::numeric_limits<double>::infinity();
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
            const ScoreStats shuffled = compute_stats(scores, {}, MetricAggregation::arithmetic, direction);
            const ScoreStats in_order = compute_stats(sorted, {}, MetricAggregation::arithmetic, direction);
            for (const auto statistic :
                 {&ScoreStats::median, &ScoreStats::minimum, &ScoreStats::maximum, &ScoreStats::worst_10_percent,
                  &ScoreStats::worst_5_percent, &ScoreStats::worst_1_percent, &ScoreStats::worst_0_1_percent}) {
                EXPECT_TRUE(same(shuffled.*statistic, in_order.*statistic))
                    << count << " scores: " << shuffled.*statistic << " shuffled, " << in_order.*statistic;
            }
        }
    }
}

// The names a score summary's columns and a notification's fields give them.
TEST(Stats, EachStatisticHasItsName) {
    ScoreStats stats;
    const std::pair<const char*, double*> named[] = {{"mean", &stats.mean},
                                                     {"median", &stats.median},
                                                     {"stdev", &stats.stdev},
                                                     {"min", &stats.minimum},
                                                     {"max", &stats.maximum},
                                                     {"worst_10", &stats.worst_10_percent},
                                                     {"worst_5", &stats.worst_5_percent},
                                                     {"worst_1", &stats.worst_1_percent},
                                                     {"worst_0_1", &stats.worst_0_1_percent}};
    for (const auto& [name, value] : named) {
        ASSERT_NE(score_statistic(name), nullptr) << name;
        EXPECT_EQ(&(stats.*score_statistic(name)), value) << name;
    }
    EXPECT_EQ(score_statistic("worst_0.1"), nullptr);
    EXPECT_EQ(worst_tail_share("worst_0_1"), "0.1%");
    EXPECT_EQ(worst_tail_share("median"), "");
}

}  // namespace
}  // namespace vml
