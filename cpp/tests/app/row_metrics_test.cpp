// The rules of a row's metrics (row_metrics.h), without a window: what a run
// of the row asks for as Add/remove metrics hides metrics and shows planes.
#include <gtest/gtest.h>

#include <algorithm>
#include <limits>

#include "vml/metrics.h"
#include "row_metrics.h"

namespace vml::app {
namespace {

bool has(const std::vector<std::string>& keys, const char* key) {
    return std::find(keys.begin(), keys.end(), key) != keys.end();
}

// A metric hidden with Add/remove metrics is not calculated, and its tick
// stays, so showing the metric again asks for it again.
TEST(RowMetrics, AHiddenMetricIsNotRequestedAndKeepsItsTick) {
    const RowsModel rows;
    std::set<std::string> hidden{"psnr"};
    const Settings settings;
    const RowMetrics metrics(rows, hidden, settings);
    RowData row;
    row.options.set_metric_enabled("psnr", true);
    row.options.set_metric_enabled("vmaf", true);
    EXPECT_FALSE(has(metrics.requested_metrics(row), "psnr"));
    EXPECT_TRUE(has(metrics.requested_metrics(row), "vmaf"));
    EXPECT_TRUE(has(selected_metrics(row), "psnr"));
    hidden.clear();  // held by reference: the window reassigns it
    EXPECT_TRUE(has(metrics.requested_metrics(row), "psnr"));
}

// A plane's column is shown with the planes, and only while its metric is.
TEST(RowMetrics, APlaneIsShownWithThePlanesAndItsMetric) {
    const RowsModel rows;
    std::set<std::string> hidden;
    Settings settings;
    const RowMetrics metrics(rows, hidden, settings);
    settings.show_yuv_planes = false;
    EXPECT_FALSE(metrics.metric_shown("psnr_yuv_y"));
    settings.show_yuv_planes = true;
    EXPECT_TRUE(metrics.metric_shown("psnr_yuv_y"));
    hidden.insert("psnr_yuv");
    EXPECT_FALSE(metrics.metric_shown("psnr_yuv_y"));
    EXPECT_TRUE(metrics.metric_shown("ssim_yuv_y"));
}

// HDR VMAF is left out of a resolution test, and the cell says why.
TEST(RowMetrics, HdrVmafIsUnavailableInAResolutionTest) {
    const RowsModel rows;
    const std::set<std::string> hidden;
    const Settings settings;
    const RowMetrics metrics(rows, hidden, settings);
    RowData row;
    row.options.set_metric_enabled("vmaf_hdr", true);
    EXPECT_TRUE(has(metrics.requested_metrics(row), "vmaf_hdr"));
    row.options.resample_test = resample_target_of_width(1280);
    EXPECT_EQ(metrics.metric_unavailable_reason(row, "vmaf_hdr"),
              QStringLiteral("HDR VMAF is not calculated in resolution tests."));
    EXPECT_FALSE(has(metrics.requested_metrics(row), "vmaf_hdr"));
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
