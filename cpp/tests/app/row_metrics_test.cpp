// The rules of a row's metrics (row_metrics.h), without a window: what a run
// of the row asks for as Add/remove metrics hides metrics and shows planes.
#include <gtest/gtest.h>

#include <algorithm>
#include <limits>

#include "vml/metrics.h"
#include "row_metrics.h"

namespace vml::app {
namespace {

using Keys = std::vector<std::string>;

Keys sorted(Keys keys) {
    std::sort(keys.begin(), keys.end());
    return keys;
}

struct MetricChoices {
    RowsModel rows;
    std::set<std::string> hidden;
    Settings settings;
    RowData row;
    const RowMetrics metrics{rows, hidden, settings};

    void select(const Keys& keys) {
        row.options = row.options.with_only([](const auto&) { return false; });
        for (const auto& key : keys) row.options.set_metric_enabled(key, true);
    }

    Keys requested() const { return sorted(metrics.requested_metrics(row)); }
};

TEST(RowMetrics, AHiddenMetricIsNotRequestedAndKeepsItsTick) {
    MetricChoices choices;
    const Keys both{"psnr", "vmaf"};
    choices.select(both);
    choices.hidden.insert("psnr");
    EXPECT_EQ(choices.requested(), Keys{"vmaf"});
    EXPECT_EQ(sorted(selected_metrics(choices.row)), both);
    choices.hidden.clear();
    EXPECT_EQ(choices.requested(), both);
}

TEST(RowMetrics, APlaneIsShownWithThePlanesAndItsMetric) {
    MetricChoices choices;
    const auto expect_planes = [&](bool psnr, bool ssim) {
        for (const auto* plane : {"y", "u", "v"}) {
            SCOPED_TRACE(plane);
            EXPECT_EQ(choices.metrics.metric_shown(std::string("psnr_yuv_") + plane), psnr);
            EXPECT_EQ(choices.metrics.metric_shown(std::string("ssim_yuv_") + plane), ssim);
        }
    };
    choices.settings.show_yuv_planes = false;
    expect_planes(false, false);
    choices.settings.show_yuv_planes = true;
    expect_planes(true, true);
    choices.hidden.insert("psnr_yuv");
    expect_planes(false, true);
}

TEST(RowMetrics, HdrVmafIsUnavailableInAResolutionTest) {
    MetricChoices choices;
    const Keys both{"psnr", "vmaf_hdr"};
    choices.select(both);
    EXPECT_EQ(choices.requested(), both);
    auto& row = choices.row;
    row.options.resample_test = resample_target_of_width(1280);
    EXPECT_EQ(choices.metrics.metric_unavailable_reason(row, "vmaf_hdr"),
              QStringLiteral("HDR VMAF is not calculated in resolution tests."));
    EXPECT_EQ(choices.requested(), Keys{"psnr"});
    EXPECT_EQ(sorted(selected_metrics(row)), both);
    row.options.resample_test.reset();
    EXPECT_FALSE(choices.metrics.metric_unavailable_reason(row, "vmaf_hdr"));
    EXPECT_EQ(choices.requested(), both);
}

// A cell's note of frames that scored infinity names its metric: PSNR-HVS-M's
// were said to be in XPSNR's average.
TEST(RowMetrics, TheNoteOfInfiniteFramesNamesItsMetric) {
    constexpr float infinity = std::numeric_limits<float>::infinity();
    CompletedRun run;
    run.result.metric_results.add(FrameMetricResult{"psnr_hvs_u", {0, 1}, {0.0, 0.04}, {infinity, 50.0F}, {}});
    run.result.metric_results.add(FrameMetricResult{"xpsnr", {0, 1}, {0.0, 0.04}, {45.0F, 50.0F}, {}});
    const auto note = [&](const char* key) {
        return identical_frames_note(metric_definition(key), run.result.metric_results.summary(key));
    };
    EXPECT_EQ(note("psnr_hvs_u").toStdString(),
              "\n\n1 of 2 frames scored infinity: PSNR-HVS-M U found no difference from the reference in them. The mean "
              "counts them as frames without error.");
    EXPECT_TRUE(note("xpsnr").isEmpty());
}

}  // namespace
}  // namespace vml::app
