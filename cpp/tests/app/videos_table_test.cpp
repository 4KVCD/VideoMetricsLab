// The Videos table (videos_table.h): its columns fitted to their contents.
#include <QCoreApplication>

#include <gtest/gtest.h>

#include <memory>
#include <set>
#include <string_view>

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
    const auto& table = metric_columns();
    const auto registry = metrics();
    EXPECT_EQ(table.size(), registry.size());
    std::set<int> columns;
    std::set<std::string_view> keys;
    for (std::size_t i = 0; i < table.size(); ++i) {
        SCOPED_TRACE(i);
        const auto& item = table[i];
        EXPECT_NE(item.key, nullptr);
        if (!item.key) continue;
        EXPECT_TRUE(columns.insert(item.column).second) << item.key << " is in another metric's column";
        EXPECT_TRUE(keys.insert(item.key).second) << item.key << " has more than one column";
        if (i < registry.size()) {
            EXPECT_EQ(item.key, registry[i].key);
        }
    }
    for (const auto& metric : registry) {
        EXPECT_TRUE(keys.contains(metric.key)) << metric.key << " needs a column in app/video_metric_columns.inc";
    }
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
