// The Videos table (videos_table.h): its columns fitted to their contents.
#include <QCoreApplication>

#include <gtest/gtest.h>

#include <map>
#include <memory>
#include <set>
#include <string>

#include "row_cells.h"
#include "rows_model.h"
#include "table_widgets.h"
#include "videos_table.h"
#include "vml/metrics.h"

namespace vml::app {
namespace {

TEST(VideosTable, EveryMetricHasAColumnOfItsOwn) {
    EXPECT_EQ(col_psnr, 6);
    EXPECT_EQ(col_vmaf, 8);
    EXPECT_EQ(metric_column_of(-1), nullptr);
    EXPECT_EQ(metric_column_of(col_bitrate), nullptr);
    EXPECT_EQ(metric_column_of(col_remove), nullptr);
    EXPECT_EQ(metric_column_of(column_count), nullptr);
    std::map<std::string, int> columns_of;
    std::set<int> columns;
    for (const MetricColumn& item : metric_columns()) {
        ++columns_of[item.key];
        EXPECT_TRUE(columns.insert(item.column).second) << item.key << " is in another metric's column";
    }
    for (const MetricDefinition& metric : metrics()) {
        EXPECT_EQ(columns_of[std::string(metric.key)], 1)
            << metric.key << " needs a column in app/video_metric_columns.inc";
    }
    EXPECT_EQ(columns_of.size(), metrics().size());
}

// Media info's warning glyph (a length mark) comes and goes with its text
// unchanged, once the reference is read or cleared: the column makes room for
// it, and gives that room back, as it does for a new text.
TEST(VideosTable, MediaInfoRefitsWhenItsGlyphAloneChanges) {
    RowsModel rows;
    std::unique_ptr<FillColumnTable> table;  // the window's in the app: deleted after the VideosTable
    VideosTable videos({.rows = rows,
                        .removal_locked = [] { return false; },
                        .highlighted = [] { return false; },
                        .before_best_worst = [] {}});
    videos.build({}, [] {});
    table.reset(&videos.table());
    const int row = videos.append(std::make_shared<RowData>());
    const auto width_after = [&](bool warns) {
        videos.show_info(row, InfoLook{.text = QStringLiteral("1920x1080, 23.98fps, hevc  (1:30:00.0)"),
                                       .tooltip = std::nullopt,
                                       .warns = warns,
                                       .foreground = {}});
        QCoreApplication::processEvents();  // the fit runs once the window is idle
        return table->columnWidth(col_info);
    };
    const int plain = width_after(false);
    EXPECT_GT(width_after(true), plain);
    EXPECT_EQ(width_after(false), plain);
}

}  // namespace
}  // namespace vml::app
