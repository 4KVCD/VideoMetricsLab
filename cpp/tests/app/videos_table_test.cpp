// The Videos table (videos_table.h), including both views and their shared selection.
#include <QAbstractItemDelegate>
#include <QCoreApplication>
#include <QImage>
#include <QPainter>
#include <QStyleOptionViewItem>
#include <QItemSelectionModel>
#include <QPersistentModelIndex>
#include <QSignalSpy>

#include <gtest/gtest.h>

#include <memory>
#include <optional>
#include <set>
#include <string_view>

#include "row_cells.h"
#include "rows_model.h"
#include "table_widgets.h"
#include "theme.h"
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

struct TestVideos {
    RowsModel rows;
    bool locked = false;
    bool highlight;
    std::unique_ptr<FillColumnTable> table;  // Outlives its model, as in MainWindow.
    VideosTable videos{{.rows = rows,
                        .removal_locked = [this] { return locked; },
                        .highlighted = [this] { return highlight; },
                        .before_best_worst = [] {}}};

    explicit TestVideos(bool highlighted = true) : highlight(highlighted) {
        videos.build({}, [] {});
        table.reset(&videos.table());
    }

    void append(const char* path, std::optional<double> psnr, QString text = {}) {
        auto video = std::make_shared<RowData>();
        video->path = path;
        video->options.set_metric_enabled("ssim", false);
        const int row = videos.append(video);
        videos.show_metric_cells(row, [&](const MetricColumn& column) {
            MetricCellLook look;
            if (column.column == col_psnr) {
                look.kind = MetricCellLook::Kind::score;
                look.score = psnr;
                look.text = psnr ? QString::number(*psnr) : text;
            }
            return look;
        });
    }
};

TEST(RowMarks, AreSaidAsWhatAClickDoes) {
    TestVideos data;
    auto& videos = data.videos;
    auto& table = data.table;
    data.append("first.mkv", 30.0);
    data.append("second.mkv", 40.0);
    const QPersistentModelIndex first = videos.index(0, col_remove);
    ASSERT_TRUE(videos.reorder({1, 0}));
    EXPECT_TRUE(videos.index(0, col_remove).data(Qt::AccessibleTextRole).toString().contains("second.mkv"));
    EXPECT_EQ(first.row(), 1);
    EXPECT_TRUE(first.data(Qt::AccessibleTextRole).toString().contains("first.mkv"));
    EXPECT_TRUE(first.data().toString().isEmpty());  // nothing drawn under the mark

    // Check the actual selected-cell paint after a reorder, before any timer can run.
    videos.apply_best_worst();
    const auto highlight = [&](int row) {
        const auto cell = videos.index(row, col_psnr);
        QImage image(160, 36, QImage::Format_ARGB32_Premultiplied);
        image.fill(Qt::transparent);
        QStyleOptionViewItem option;
        option.initFrom(table.get());
        option.widget = table.get();
        option.rect = image.rect();
        option.state = QStyle::State_Enabled | QStyle::State_Selected;
        QPainter painter(&image);
        table->itemDelegateForIndex(cell)->paint(&painter, option, cell);
        return image.pixelColor(image.width() - 8, image.height() / 2);
    };
    EXPECT_EQ(highlight(0), theme::color("best"));
    EXPECT_EQ(highlight(1), theme::color("worst"));
}

TEST(VideosTable, SelectedVideosKeepTheirTicksAndHighlightsAfterADrag) {
    TestVideos data;
    auto& videos = data.videos;
    auto& table = data.table;
    auto* frozen = table->findChild<QTableView*>(QStringLiteral("frozenColumns"));
    ASSERT_NE(frozen, nullptr);
    ASSERT_EQ(frozen->model(), table->model());
    auto* selected = table->selectionModel();
    ASSERT_EQ(frozen->selectionModel(), selected);
    QSignalSpy clicks(&videos, &VideosTable::metric_ticked);
    data.append("same.mkv", 37.0);
    data.append("same.mkv", 32.0);
    data.append("other.mkv", std::nullopt, QStringLiteral("40 (CPU)"));
    videos.apply_best_worst();
    const QPersistentModelIndex score = videos.index(0, col_psnr);
    selected->setCurrentIndex(score, QItemSelectionModel::ClearAndSelect | QItemSelectionModel::Rows);
    selected->select(videos.index(2, col_path), QItemSelectionModel::Select | QItemSelectionModel::Rows);
    ASSERT_TRUE(videos.setData(videos.index(0, col_check), Qt::Unchecked, Qt::CheckStateRole));
    ASSERT_TRUE(videos.move_rows({2}, 0));
    EXPECT_EQ(videos.selected_rows(), (std::set<int>{0, 1}));
    EXPECT_EQ(selected->currentIndex(), videos.index(1, col_psnr));
    EXPECT_EQ(score.row(), 1);
    EXPECT_EQ(score.data(score_role).toDouble(), 37.0);
    EXPECT_EQ(score.data(Qt::BackgroundRole).value<QColor>(), theme::color("best"));
    EXPECT_EQ(videos.index(2, col_psnr).data(Qt::BackgroundRole).value<QColor>(), theme::color("worst"));
    // Qt reuses the same role storage across cells. A missing highlight must clear it.
    QModelRoleData background(Qt::BackgroundRole);
    videos.multiData(score, background);
    EXPECT_EQ(background.data().value<QColor>(), theme::color("best"));
    videos.multiData(videos.index(0, col_psnr), background);
    EXPECT_FALSE(background.data().isValid());
    EXPECT_EQ(videos.checked_rows(), (std::vector<int>{0, 2}));
    const auto remove = frozen->model()->index(0, col_remove);
    EXPECT_TRUE(remove.data(Qt::AccessibleTextRole).toString().contains("other.mkv"));
    data.locked = true;
    EXPECT_FALSE(remove.data(Qt::AccessibleTextRole).toString().contains("other.mkv"));
    EXPECT_FALSE(videos.setData(score, Qt::Checked, Qt::CheckStateRole));
    EXPECT_EQ(clicks.size(), 0);
    ASSERT_TRUE(videos.setData(videos.index(1, col_ssim), Qt::Checked, Qt::CheckStateRole));
    ASSERT_EQ(clicks.size(), 1);
    EXPECT_EQ(clicks.front().at(0).toInt(), 1);
    EXPECT_EQ(clicks.front().at(1).toInt(), col_ssim);
    EXPECT_TRUE(clicks.front().at(2).toBool());
    data.highlight = false;
    videos.apply_best_worst();
    EXPECT_FALSE(score.data(Qt::BackgroundRole).isValid());
    videos.remove_rows({0});
    EXPECT_EQ(score.row(), 0);
    videos.append(std::make_shared<RowData>());
    // Removing a moved video selects the new occupant of its current position.
    selected->setCurrentIndex(videos.index(0, col_path),
                              QItemSelectionModel::ClearAndSelect | QItemSelectionModel::Rows);
    ASSERT_TRUE(videos.move_rows({0}, 2));
    ASSERT_EQ(score.row(), 1);
    videos.remove_rows({1});
    QCoreApplication::processEvents();
    EXPECT_EQ(videos.selected_rows(), std::set<int>{1});
    EXPECT_FALSE(score.isValid());
    const QPersistentModelIndex remaining = table->currentIndex();
    ASSERT_TRUE(remaining.isValid());
    videos.clear();
    EXPECT_FALSE(remaining.isValid());
    EXPECT_TRUE(videos.selected_rows().empty());
}

// Media info's warning glyph (a length mark) comes and goes with its text
// unchanged, once the reference is read or cleared: the column makes room for
// it, and gives that room back, as it does for a new text.
TEST(VideosTable, MediaInfoRefitsWhenItsGlyphAloneChanges) {
    TestVideos data(false);
    auto& videos = data.videos;
    auto& table = data.table;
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
