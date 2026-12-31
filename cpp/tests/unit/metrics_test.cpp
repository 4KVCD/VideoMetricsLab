#include "vml/metric_presentation.h"
#include "vml/metrics.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "reference.h"
#include "vml/results.h"

namespace vml {
namespace {

using Keys = std::vector<std::string>;
using nlohmann::json;

void check_display(const MetricDefinition& metric, const json& expected) {
    for (const auto& item : expected.at("format_value")) {
        EXPECT_EQ(metric.format_value(test::optional_number(item.at("value"))), item.at("text").get<std::string>())
            << item.at("value");
    }
    for (const auto& item : expected.at("best_and_worst")) {
        std::vector<std::optional<double>> scores;
        for (const auto& score : item.at("scores")) scores.push_back(test::optional_number(score));
        auto marks = json::array();
        for (const auto mark : metric.best_and_worst(scores)) {
            if (mark == ScoreMark::none) marks.push_back(nullptr);
            else marks.push_back(mark == ScoreMark::best ? "best" : "worst");
        }
        EXPECT_EQ(marks, item.at("marks")) << item.at("scores");
    }
}

// New metrics may be inserted without changing the old keys, order, labels or scores.
TEST(Metrics, RegisteredMetricsMatchTheReference) {
    const auto reference = test::load_reference("metrics.json");
    const MetricDefinition* before = nullptr;
    for (const auto& expected : test::rows(reference, "metrics", 34)) {
        const auto key = expected.at("key").get<std::string>();
        SCOPED_TRACE(key);
        const auto& metric = metric_definition(key);
        EXPECT_TRUE(!before || before < &metric);
        before = &metric;
        const auto text = [&](const char* field) { return expected.at(field).get<std::string>(); };
        EXPECT_EQ(metric.label, text("label"));
        EXPECT_EQ(metric.short_label, text("short_label"));
        EXPECT_EQ(metric.table_header, text("table_header"));
        EXPECT_EQ(metric.axis_label, text("axis_label"));
        EXPECT_EQ("{:." + std::to_string(metric.decimals) + "f}", text("value_format"));
        EXPECT_EQ(metric.value_suffix, text("value_suffix"));
        EXPECT_EQ(metric.kind == MetricKind::frame ? "frame" : "sequence", text("kind"));
        EXPECT_EQ(metric.direction == MetricDirection::higher_is_better ? "higher_is_better" : "lower_is_better",
                  text("direction"));
        using enum MetricAggregation;
        const auto aggregation = metric.aggregation == arithmetic ? "arithmetic"
                               : metric.aggregation == square_mean_root_db ? "square_mean_root" : "mean_error_db";
        EXPECT_EQ(aggregation, text("aggregation"));
        EXPECT_EQ(metric.fixed_y_max, test::optional_number(expected.at("fixed_y_max")));
        const auto& bands = expected.at("thresholds");
        ASSERT_EQ(metric.thresholds.size(), bands.size());
        for (std::size_t i = 0; i < bands.size(); ++i) {
            EXPECT_EQ(std::string(1, metric.thresholds[i].comparison), bands.at(i).at(0).get<std::string>());
            EXPECT_EQ(metric.thresholds[i].value, test::reference_number(bands.at(i).at(1)));
        }
        EXPECT_EQ(metric.ffmpeg_binding.has_value(),
                  !expected.at("bool_option").is_null() || !expected.at("libvmaf_feature").is_null());
        if (metric.ffmpeg_binding) {
            EXPECT_EQ(metric.ffmpeg_binding->bool_option,
                      expected.at("bool_option").is_null() ? "" : text("bool_option"));
            EXPECT_EQ(metric.ffmpeg_binding->libvmaf_feature,
                      expected.at("libvmaf_feature").is_null() ? "" : text("libvmaf_feature"));
        }
        check_display(metric, expected);
    }
}

TEST(Metrics, PictureSizeLimits) {
    const Keys all{"vmaf", "vmaf_neg", "psnr", "ssim", "ssimulacra2", "butteraugli", "cvvdp"};
    EXPECT_EQ(too_small_problem(all, 6, 6),
              "The compared pictures, 6x6, are too small for VMAF v0.6.1 and VMAF NEG (at least 32x32); SSIM "
              "(at least 11x11); SSIMULACRA2 and Butteraugli (at least 8x8).");
    EXPECT_EQ(too_small_problem(all, 64, 10),
              "The compared pictures, 64x10, are too small for VMAF v0.6.1 and VMAF NEG (at least 32x32); SSIM "
              "(at least 11x11).");
    EXPECT_EQ(too_small_problem(all, 32, 32), std::nullopt);
    EXPECT_EQ(too_small_problem({"psnr", "xpsnr", "cvvdp"}, 2, 2), std::nullopt);
    EXPECT_EQ(too_small_problem({"ssimulacra2"}, 8, 7),
              "The compared pictures, 8x7, are too small for SSIMULACRA2 (at least 8x8).");
}

TEST(Metrics, RegistryAndUserOrder) {
    using Names = std::vector<std::string_view>;
    EXPECT_EQ(find_metric("vmaf_v2"), nullptr);
    EXPECT_THROW(metric_definition("vmaf_v2"), std::out_of_range);
    Names infinite;
    for (const auto& metric : metrics()) {
        if (metric.can_be_infinite()) infinite.push_back(metric.key);
    }
    EXPECT_EQ(infinite, (Names{"xpsnr", "psnr_hvs", "psnr_hvs_y", "psnr_hvs_u", "psnr_hvs_v"}));
    EXPECT_EQ(metrics_in(MetricSection::general_purpose),
              (Names{"vmaf", "vmaf_neg", "vmaf_v1", "vmaf_hdr", "psnr", "ssim", "xpsnr", "ssimulacra2",
                     "butteraugli", "cvvdp"}));
    // Settings migration tests pin the exact specialized list.
    const auto specialized = metrics_in(MetricSection::specialized);
    EXPECT_EQ(metrics_hidden_at_first(), Keys(specialized.begin(), specialized.end()));

    // Unknown keys, explicit planes and repeats do not override the parent order.
    const auto ordered = ordered_metrics({"cvvdp", "nope", "psnr_yuv_u", "psnr_yuv", "cvvdp"});
    const Names first{"cvvdp", "psnr_yuv", "psnr_yuv_y", "psnr_yuv_u", "psnr_yuv_v", "vmaf", "vmaf_neg"};
    ASSERT_EQ(ordered.size(), metrics().size());
    for (std::size_t i = 0; i < first.size(); ++i) EXPECT_EQ(ordered[i]->key, first[i]);
    EXPECT_TRUE(std::ranges::equal(ordered_metrics({}), metrics(), {}, &MetricDefinition::key, &MetricDefinition::key));
    EXPECT_EQ(in_metric_order({"newer", "xpsnr", "vmaf", "newer"}), (Keys{"vmaf", "xpsnr", "newer"}));
}

MetricResultSet scores_for(const Keys& keys) {
    MetricResultSet scores;
    for (const auto& key : keys) scores.add(FrameMetricResult{key, {0}, {0.0}, {1.0F}, {}});
    return scores;
}

TEST(Metrics, SavedScoresAndPlaneVisibility) {
    const auto old = scores_for({"vmaf", "ssim", "psnr", "xpsnr"});
    MetricResultSet fresh;
    fresh.add(FrameMetricResult{"psnr", {0}, {0.0}, {2.0F}, {}});
    fresh.add_missing_from(old, {"ssim", "psnr"});
    ASSERT_EQ(fresh.keys(), (Keys{"psnr", "vmaf", "xpsnr"}));
    ASSERT_NE(fresh.frame("psnr"), nullptr);
    EXPECT_EQ(fresh.frame("psnr")->values, std::vector<float>{2.0F});
    EXPECT_EQ(fresh.frame("vmaf"), old.frame("vmaf"));

    EXPECT_EQ(with_planes({"vmaf", "psnr_yuv", "psnr_yuv_u"}),
              (Keys{"vmaf", "psnr_yuv", "psnr_yuv_u", "psnr_yuv_y", "psnr_yuv_v"}));
    EXPECT_EQ(with_planes({"psnr", "ssim"}), (Keys{"psnr", "ssim"}));
    auto shown = scores_for({"psnr_yuv", "psnr_yuv_y", "psnr_yuv_u", "vmaf", "vmaf_yuv_v"});
    drop_planes_not_in(shown, {"psnr_yuv_u"});
    EXPECT_EQ(shown.keys(), (Keys{"psnr_yuv", "psnr_yuv_u", "vmaf"}));

    // Hide a plane saved with its parent or plain luma alias. Keep standalone planes accessible.
    auto saved = scores_for({"psnr_yuv", "psnr_yuv_y", "ssim", "ssim_yuv_y", "ssim_yuv_u", "ssim_yuv_v", "vmaf_yuv_u"});
    drop_planes_of_scored_metrics(saved);
    EXPECT_EQ(saved.keys(), (Keys{"psnr_yuv", "ssim", "ssim_yuv_u", "ssim_yuv_v", "vmaf_yuv_u"}));
    EXPECT_FALSE(saved.has("psnr_yuv_y"));
    EXPECT_FALSE(saved.has("ssim_yuv_y"));
    EXPECT_TRUE(saved.has("ssim_yuv_u"));
}

}  // namespace
}  // namespace vml
