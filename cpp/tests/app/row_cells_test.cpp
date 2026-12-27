// What the Videos table's cells show (row_cells.h), built from a row without
// a window.
#include <gtest/gtest.h>

#include <memory>

#include "row_cells.h"
#include "row_metrics.h"
#include "vml/score_identity.h"

namespace vml::app {
namespace {

struct Cells : ::testing::Test {
    const RowsModel rows;
    const std::set<std::string> hidden;
    const Settings settings;
    const RowMetrics metrics{rows, hidden, settings};
};

// A score another Vship build made is marked, and is left out of
// Highlight best/worst scores: it is on another build's scale.
TEST_F(Cells, AnotherVshipBuildsScoreIsMarkedAndNotCompared) {
    RowData row;
    row.options.devices.set("cvvdp", MetricDevice::vship);
    row.completed_run = std::make_shared<CompletedRun>();
    SequenceMetricResult cvvdp;
    cvvdp.key = "cvvdp";
    cvvdp.score = 9.5;
    cvvdp.provenance.implementation_compatibility_id = score_identity::vship_gpu("cvvdp");  // Vship-fast's
    row.completed_run->result.metric_results.add(std::move(cvvdp));
    const MetricCellLook look = metric_cell_look(row, *metric_column_of(col_cvvdp), metrics, QString());
    EXPECT_EQ(look.kind, MetricCellLook::Kind::score);
    EXPECT_TRUE(look.text.endsWith(" [GPU]")) << look.text.toStdString();
    EXPECT_FALSE(look.score.has_value());
}

TEST_F(Cells, TicksBelongToMetricsEvenWhenImportedWithPlaneKeys) {
    RowData row;
    row.options.set_metric_enabled("vmaf", false);
    row.extra_metric_keys = {"psnr_yuv_y"};
    EXPECT_FALSE(row_metric_enabled(row, col_psnr_yuv_y));
    EXPECT_TRUE(selected_metrics(row).empty());
    EXPECT_EQ(metrics.row_state(row), RowState::no_metrics);
    EXPECT_FALSE(metrics.has_requested_results(row));
    row.extra_metric_keys = {"psnr_yuv", "cvvdp"};
    EXPECT_TRUE(row_metric_enabled(row, col_cvvdp));
    EXPECT_TRUE(row_metric_enabled(row, col_psnr_yuv_y));
    EXPECT_TRUE(row_metric_enabled(row, col_psnr_yuv));
}

// A ticked metric that failed on the last run says so, and why.
TEST_F(Cells, AFailedTickSaysFailedAndWhy) {
    RowData row;
    row.options.set_metric_enabled("psnr", true);
    row.analysis_status = RowState::failed;
    row.metric_failures["psnr"] = "the decoder stopped";
    const MetricCellLook look = metric_cell_look(row, *metric_column_of(col_psnr), metrics, QString());
    EXPECT_EQ(look.kind, MetricCellLook::Kind::tick);
    EXPECT_TRUE(look.ticked);
    EXPECT_EQ(look.text, "Failed");
    EXPECT_TRUE(look.tooltip.startsWith("Failed on the last run: the decoder stopped")) << look.tooltip.toStdString();
}

// Black bars entered by hand are quoted, both of them, before the row runs.
TEST_F(Cells, ManualBlackBarsBeforeARunQuoteBothCrops) {
    RowData row;
    row.options.crop_mode = CropMode::manual;
    row.options.manual_source_crop = CropEdges{.top = 140, .bottom = 140, .left = 0, .right = 0};
    row.options.manual_test_crop = CropEdges{.top = 0, .bottom = 0, .left = 8, .right = 8};
    const BarsLook look = black_bars_look(row, false);
    EXPECT_EQ(look.text, "Manual");
    EXPECT_TRUE(look.tooltip.contains("reference 140:140:0:0")) << look.tooltip.toStdString();
    EXPECT_TRUE(look.tooltip.contains("test video 0:0:8:8")) << look.tooltip.toStdString();
}

}  // namespace
}  // namespace vml::app
