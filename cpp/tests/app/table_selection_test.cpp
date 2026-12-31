// A new test video's row is selected when no row is, so that the Options
// panel shows its settings at once (FillColumnTable::select_row_if_none_is,
// called as the window adds test videos).
#include <QApplication>
#include <QColor>
#include <QCoreApplication>
#include <QImage>
#include <QDropEvent>
#include <QFileInfo>
#include <QHeaderView>
#include <QItemSelectionModel>
#include <QMimeData>
#include <QMouseEvent>
#include <QPaintEvent>
#include <QScrollBar>
#include <QSignalSpy>
#include <QStandardItemModel>
#include <QTableWidget>
#include <QTest>
#include <QUrl>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <fstream>
#include <set>
#include <vector>

#include "main_window.h"
#include "run_controller.h"
#include "run_status.h"
#include "table_widgets.h"
#include "test_names.h"
#include "test_scopes.h"
#include "test_window.h"
#include "vml/metrics.h"

namespace vml::app {

// Finish the checked rows without launching decoders. The status and table
// signals are the window's own, including the deferred check after a sort.
void WindowTest::finish_table_run(bool cancelled) {
    auto& w = *window_;
    std::vector<std::shared_ptr<RowData>> rows;
    for (int row : w.videos_->checked_rows()) rows.push_back(w.rows_[static_cast<std::size_t>(row)]);
    w.run_controller_->book().start(rows, rows, 0, w.clock_(), {});
    w.status_->begin();
    if (cancelled) w.run_controller_->book().note_cancelled();
    for (int i = 0; i < static_cast<int>(rows.size()); ++i) w.run_controller_->book().mark_finished(i, cancelled);
    w.status_->end();
    w.run_controller_->set_summary(w.status_->end_message());
    w.show_status(w.run_controller_->summary());
}

namespace {

std::vector<int> selected_rows(const FillColumnTable& table) {
    std::vector<int> rows;
    for (const QModelIndex& index : table.selectionModel()->selectedRows()) {
        rows.push_back(index.row());
    }
    std::sort(rows.begin(), rows.end());
    return rows;
}

TEST(TableSelection, ANewRowIsSelectedOnlyWhenNoRowIs) {
    // As the Videos table: whole rows, several at a time, its first column
    // (the tick box) narrow and the second filling the space.
    QStandardItemModel model(0, 3);
    FillColumnTable table(model, 1, {0, 2});
    table.setSelectionBehavior(QAbstractItemView::SelectRows);
    table.setSelectionMode(QAbstractItemView::ExtendedSelection);
    table.setColumnHidden(0, true);
    QSignalSpy changed(table.selectionModel(), &QItemSelectionModel::selectionChanged);

    // The first video added: its row is selected, the Options panel told.
    model.setRowCount(1);
    table.select_row_if_none_is(0);
    EXPECT_EQ(selected_rows(table), std::vector<int>{0});
    EXPECT_EQ(changed.count(), 1);
    // Its current cell is in the first column shown.
    EXPECT_EQ(table.currentIndex(), table.model()->index(0, 1));

    // More videos added: the row already selected stays the one selected.
    model.setRowCount(3);
    table.select_row_if_none_is(1);
    EXPECT_EQ(selected_rows(table), std::vector<int>{0});

    // The user's own selection of several rows is left as it is.
    table.selectionModel()->select(QItemSelection(table.model()->index(1, 0), table.model()->index(2, 2)),
                                   QItemSelectionModel::ClearAndSelect);
    model.setRowCount(4);
    table.select_row_if_none_is(3);
    EXPECT_EQ(selected_rows(table), (std::vector<int>{1, 2}));

    // With nothing selected again, the next video added is.
    table.clearSelection();
    model.setRowCount(5);
    table.select_row_if_none_is(4);
    EXPECT_EQ(selected_rows(table), std::vector<int>{4});

    // A row that isn't there selects nothing.
    table.clearSelection();
    table.select_row_if_none_is(5);
    table.select_row_if_none_is(-1);
    EXPECT_TRUE(selected_rows(table).empty());
}

// While the Videos table has rows, one is selected, so that the Options panel
// is never blank (FillColumnTable::keep_a_row_selected): a click where there
// is no row does nothing, and whatever else leaves none selected selects the
// last row selected again, or the nearest.
TEST(TableSelection, ARowStaysSelectedWhileThereAreRows) {
    QStandardItemModel model(0, 3);
    FillColumnTable table(model, 1, {0, 2});
    table.setSelectionBehavior(QAbstractItemView::SelectRows);
    table.setSelectionMode(QAbstractItemView::ExtendedSelection);
    table.setColumnHidden(0, true);
    table.keep_a_row_selected();
    table.resize(400, 300);
    table.show();
    ASSERT_TRUE(QTest::qWaitForWindowExposed(&table));

    // With no rows, nothing to keep: no row is made up.
    table.clearSelection();
    QCoreApplication::processEvents();
    EXPECT_TRUE(selected_rows(table).empty());

    model.setRowCount(3);
    table.select_row_if_none_is(1);
    ASSERT_EQ(selected_rows(table), std::vector<int>{1});

    // A click below the last row: no change.
    const QPoint below(50, table.rowViewportPosition(2) + table.rowHeight(2) + 40);
    ASSERT_FALSE(table.indexAt(below).isValid());
    QTest::mouseClick(table.viewport(), Qt::LeftButton, {}, below);
    QCoreApplication::processEvents();
    EXPECT_EQ(selected_rows(table), std::vector<int>{1});

    // Ctrl+click on the only row selected: it is selected again.
    const QRect second = table.visualRect(table.model()->index(1, 1));
    QTest::mouseClick(table.viewport(), Qt::LeftButton, Qt::ControlModifier, second.center());
    QCoreApplication::processEvents();
    EXPECT_EQ(selected_rows(table), std::vector<int>{1});

    // A click on a row still selects it, and only it.
    QTest::mouseClick(table.viewport(), Qt::LeftButton, {}, table.visualRect(table.model()->index(2, 1)).center());
    QCoreApplication::processEvents();
    EXPECT_EQ(selected_rows(table), std::vector<int>{2});

    // The row selected removed, the last: the one now last is selected, once
    // control is back in the event loop (not while rows are being removed).
    model.removeRow(2);
    QCoreApplication::processEvents();
    EXPECT_EQ(selected_rows(table), std::vector<int>{1});

    // Cleared in code, as when the window clears it: selected again.
    table.clearSelection();
    QCoreApplication::processEvents();
    EXPECT_EQ(selected_rows(table), std::vector<int>{1});

    // Every row removed: none to select.
    model.setRowCount(0);
    QCoreApplication::processEvents();
    EXPECT_TRUE(selected_rows(table).empty());
}

// With Highlight best/worst scores ticked, a selected row's best and worst
// cells keep their green and red, the selection a band along their edges; a cell
// with no colour is selected as before. Without the delegate the selection
// filled every cell of the row, hiding the marks.
TEST(TableSelection, ASelectedRowKeepsItsBestAndWorstColours) {
    QTableWidget table(1, 2);
    table.setSelectionBehavior(QAbstractItemView::SelectRows);
    table.setItemDelegate(new MarkedCellDelegate(&table));
    const QColor green(0, 160, 0);
    table.setItem(0, 0, new QTableWidgetItem);
    table.setItem(0, 1, new QTableWidgetItem);
    table.item(0, 0)->setData(Qt::BackgroundRole, green);
    table.item(0, 1)->setData(Qt::BackgroundRole, QColor(0, 0, 0, 0));  // as apply_best_worst clears one
    table.resize(400, 200);
    table.show();
    // The marked cell current, in a table focused from the keyboard: the
    // style draws its focus frame over it, as macOS's does in this test
    // (#216). The frame's tint once put the cell's band 22 off the selection's colour.
    table.activateWindow();
    table.setFocus();
    table.setAttribute(Qt::WA_KeyboardFocusChange);
    const QModelIndex marked = table.model()->index(0, 0);
    table.selectionModel()->setCurrentIndex(marked, QItemSelectionModel::NoUpdate);
    QCoreApplication::processEvents();
    const QRect cell = table.visualRect(marked);
    const QPoint middle_at(cell.right() - 3, cell.center().y());
    // Cell rectangles are logical, while image pixels use the display's physical coordinates.
    const auto sample = [](const QImage& image, QPoint point) {
        return image.pixelColor(point * image.devicePixelRatio());
    };
    const QColor unselected = sample(table.viewport()->grab().toImage(), middle_at);
    table.selectRow(0);
    QCoreApplication::processEvents();
    const QImage shot = table.viewport()->grab().toImage();
    const QColor selected = sample(shot, table.visualRect(table.model()->index(0, 1)).center());
    // The marked cell's middle is as it is unselected (the style's own
    // drawing of its green and its focus frame); its top edge is the
    // selection's colour, as the plain selected cell shows it.
    const QColor middle = sample(shot, middle_at);
    EXPECT_EQ(middle.rgb(), unselected.rgb()) << middle.name().toStdString() << " " << unselected.name().toStdString();
    EXPECT_GT(middle.green(), std::max(middle.red(), middle.blue()) + 100) << middle.name().toStdString();
    const QColor edge = sample(shot, {cell.right() - 3, cell.top()});
    EXPECT_EQ(edge.rgb(), selected.rgb()) << edge.name().toStdString() << " " << selected.name().toStdString();
}

// Issue #202: files dropped from outside are said once the drop has returned,
// not inside it: a question the files start ("Already added") opened while
// the system's drag and drop still ran was placed at the window's corner.
// The drop handed to the table as the system's drag and drop hands it.
class DropTable : public FillColumnTable {
public:
    explicit DropTable(QAbstractItemModel& model) : FillColumnTable(model, 1, {0, 2}) {}
    using FillColumnTable::dropEvent;
};

TEST(TableSelection, DroppedFilesAreSaidAfterTheDrop) {
    QStandardItemModel model(0, 3);
    DropTable table(model);
    const QString file = QCoreApplication::applicationFilePath();  // a file that is there
    QMimeData mime;
    mime.setUrls({QUrl::fromLocalFile(file)});
    QSignalSpy dropped(&table, &FillColumnTable::filesDropped);
    QDropEvent drop(QPointF(5, 5), Qt::CopyAction, &mime, Qt::LeftButton, Qt::NoModifier);
    table.dropEvent(&drop);
    EXPECT_TRUE(drop.isAccepted());
    EXPECT_EQ(dropped.count(), 0);  // not yet: the drop is still running
    QCoreApplication::processEvents();
    ASSERT_EQ(dropped.count(), 1);
    EXPECT_EQ(QFileInfo(dropped.front().front().toStringList().front()), QFileInfo(file));
}

// As the Videos table: the tick box and File name (the fill column), then
// metric columns, 20 in all; the first two are frozen once it is shown.
constexpr int frozen_test_columns = 20;

std::vector<int> all_but_the_file_name() {
    std::vector<int> others;
    for (int column = 0; column < frozen_test_columns; ++column) {
        if (column != 1) {
            others.push_back(column);
        }
    }
    return others;
}

void set_up_columns(QTableView& table, QStandardItemModel& model, QSize size) {
    table.setSelectionBehavior(QAbstractItemView::SelectRows);
    table.setSelectionMode(QAbstractItemView::ExtendedSelection);
    table.verticalHeader()->setVisible(false);
    for (int row = 0; row < model.rowCount(); ++row) {
        auto* tick = new QStandardItem();
        tick->setFlags(Qt::ItemIsEnabled | Qt::ItemIsSelectable | Qt::ItemIsUserCheckable);
        tick->setCheckState(Qt::Unchecked);
        model.setItem(row, 0, tick);
        const std::string_view name = test_names::varied[static_cast<std::size_t>(row) % test_names::varied.size()];
        model.setItem(row, 1, new QStandardItem(test_names::qtext(name)));
    }
    for (int column = 2; column < frozen_test_columns; ++column) {
        table.setColumnWidth(column, 80);
    }
    table.setColumnWidth(0, 28);
    table.resize(size);
}

void set_up_like_the_videos_table(FillColumnTable& table, QStandardItemModel& model, QSize size) {
    set_up_columns(table, model, size);
    table.freeze_leading_columns(2);
    table.show();
}

// The area a widget's paint events cover, from its making on.
class PaintedArea : public QObject {
public:
    explicit PaintedArea(QWidget* widget) {
        if (widget) {
            widget->installEventFilter(this);
        }
    }
    long long area = 0;

protected:
    bool eventFilter(QObject*, QEvent* event) override {
        if (event->type() == QEvent::Paint) {
            for (const QRect& rect : static_cast<QPaintEvent*>(event)->region()) {
                area += static_cast<long long>(rect.width()) * rect.height();
            }
        }
        return false;
    }
};

// Paints what is waiting to be painted in `window` now: Qt paints on an
// update request it posts for later, not in processEvents.
void paint_now(QWidget& window) {
    QCoreApplication::processEvents();
    QEvent update(QEvent::UpdateRequest);
    QCoreApplication::sendEvent(&window, &update);
}

TEST(TableSelection, FrozenColumnsStayWhileTheOthersScroll) {
    QStandardItemModel model(20, frozen_test_columns);
    FillColumnTable table(model, 1, all_but_the_file_name());
    set_up_like_the_videos_table(table, model, QSize(500, 200));
    ASSERT_TRUE(QTest::qWaitForWindowExposed(&table));
    auto* frozen = table.findChild<QTableView*>(QStringLiteral("frozenColumns"));
    ASSERT_NE(frozen, nullptr);

    // Scrolled fully sideways, the File name cell is drawn where it was, and
    // a point there is its cell.
    const QRect name_cell = table.visualRect(table.model()->index(1, 1));
    QScrollBar* bar = table.horizontalScrollBar();
    ASSERT_GT(bar->maximum(), 0);
    bar->setValue(bar->maximum());
    EXPECT_EQ(table.visualRect(table.model()->index(1, 1)), name_cell);
    EXPECT_EQ(table.indexAt(name_cell.center()), table.model()->index(1, 1));
    // Left to right, frozen_ starts at the corner of the table's viewport.
    EXPECT_EQ(frozen->viewport()->mapToGlobal(QPoint()), table.viewport()->mapToGlobal(QPoint()));

    // Going to a cell scrolled under the frozen columns brings it out past
    // them; going to a frozen cell leaves the sideways scrolling alone.
    table.scrollTo(table.model()->index(0, 5));
    EXPECT_GE(table.columnViewportPosition(5), table.columnWidth(0) + table.columnWidth(1));
    const int scrolled = bar->value();
    table.scrollTo(table.model()->index(3, 1));
    EXPECT_EQ(bar->value(), scrolled);

    // A click on a frozen tick box ticks it once; a shift-click on another
    // row's File name selects the rows between, in the table's selection.
    QSignalSpy changed(&model, &QStandardItemModel::itemChanged);
    const QRect tick_cell = table.visualRect(table.model()->index(0, 0));
    QTest::mouseClick(frozen->viewport(), Qt::LeftButton, {}, tick_cell.center());
    EXPECT_EQ(changed.count(), 1);
    EXPECT_EQ(model.item(0, 0)->checkState(), Qt::Checked);
    QTest::mouseClick(frozen->viewport(), Qt::LeftButton, Qt::ShiftModifier,
                      table.visualRect(table.model()->index(2, 1)).center());
    EXPECT_EQ(selected_rows(table), (std::vector<int>{0, 1, 2}));

    // Right to left, the frozen columns are on the right, the tick box first.
    table.setLayoutDirection(Qt::RightToLeft);
    QCoreApplication::processEvents();
    const QRect name_rtl = table.visualRect(table.model()->index(1, 1));
    EXPECT_GT(name_rtl.center().x(), table.viewport()->width() / 2);
    EXPECT_GT(table.visualRect(table.model()->index(1, 0)).left(), name_rtl.right());
    EXPECT_EQ(table.indexAt(name_rtl.center()), table.model()->index(1, 1));
    // A click there, on frozen_ (which no longer starts where the table's
    // viewport does), reaches the table at the point clicked.
    const QRect tick_rtl = table.visualRect(table.model()->index(3, 0));
    QTest::mouseClick(frozen->viewport(), Qt::LeftButton, {},
                      frozen->viewport()->mapFrom(table.viewport(), tick_rtl.center()));
    EXPECT_EQ(model.item(3, 0)->checkState(), Qt::Checked);

    // A frozen target below the viewport should not move the horizontal
    // scrollbar even temporarily, including with hidden and moved sections.
    table.hideColumn(3);
    table.horizontalHeader()->moveSection(5, 4);
    for (auto direction : {Qt::LeftToRight, Qt::RightToLeft}) {
        table.setLayoutDirection(direction);
        table.verticalScrollBar()->setValue(0);
        bar->setValue(bar->maximum() / 2);
        const int before = bar->value();
        ASSERT_GT(before, 0);
        QSignalSpy moves(bar, &QScrollBar::valueChanged);
        const auto target = model.index(model.rowCount() - 1, 1);
        table.scrollTo(target);
        paint_now(table);
        EXPECT_TRUE(table.viewport()->rect().contains(table.visualRect(target).center()));
        EXPECT_EQ(bar->value(), before);
        EXPECT_TRUE(moves.isEmpty());
    }
}

struct ScrollPaint {
    QSize viewport;
    QPoint offset;
    long long area = 0;
};

std::array<ScrollPaint, 4> measure_scrolls(QTableView& table, QTableView* frozen) {
    std::array<ScrollPaint, 4> steps{};
    std::size_t i = 0;
    table.horizontalScrollBar()->setSingleStep(80);
    auto* port = table.viewport();
    for (auto direction : {Qt::LeftToRight, Qt::RightToLeft}) {
        table.setLayoutDirection(direction);
        for (auto* bar : {table.horizontalScrollBar(), table.verticalScrollBar()}) {
            paint_now(table);
            const auto offset = [&] {
                return QPoint(table.horizontalHeader()->offset(), table.verticalHeader()->offset());
            };
            const QPoint before = offset();
            PaintedArea painted(port);
            PaintedArea overlay(frozen ? frozen->viewport() : nullptr);
            bar->setValue(bar->value() + bar->singleStep());
            paint_now(table);
            const QPoint delta = offset() - before;
            auto& step = steps[i++];
            step = {port->size(), offset(), painted.area + overlay.area};
            const long long in_view = static_cast<long long>(std::abs(delta.x())) * port->height() +
                                      static_cast<long long>(std::abs(delta.y())) * port->width();
            // A sibling over the viewport once prevented painting anything, leaving stale cells.
            EXPECT_GT(in_view, 0) << i;
            EXPECT_GE(step.area, in_view) << i;
            if (frozen) {
                const int leading_x = direction == Qt::LeftToRight ? 0 : port->width() - frozen->width();
                EXPECT_EQ(frozen->geometry().topLeft(), QPoint(leading_x, 0)) << i;
            }
        }
    }
    return steps;
}

TEST(TableSelection, FrozenColumnsLetTheTableScrollWithoutRepaintingIt) {
    const QSize size(600, 300);
    QStandardItemModel model(40, frozen_test_columns);
    // Cocoa can repaint the entire view even without frozen columns. Compare
    // each step against an unobstructed table on the same display.
    std::array<ScrollPaint, 4> plain{};
    if (QApplication::platformName() == "cocoa") {
        QTableView control;
        control.setModel(&model);
        control.verticalHeader()->setDefaultSectionSize(32);
        control.setHorizontalScrollMode(QAbstractItemView::ScrollPerPixel);
        set_up_columns(control, model, size);
        control.show();
        ASSERT_TRUE(QTest::qWaitForWindowExposed(&control));
        plain = measure_scrolls(control, nullptr);
    }
    FillColumnTable table(model, 1, all_but_the_file_name());
    // Steps of 80 and 32 keep displacements integral even with two quarter-step scales.
    table.verticalHeader()->setDefaultSectionSize(32);
    set_up_like_the_videos_table(table, model, size);
    ASSERT_TRUE(QTest::qWaitForWindowExposed(&table));
    auto* frozen = table.findChild<QTableView*>(QStringLiteral("frozenColumns"));
    ASSERT_NE(frozen, nullptr);
    const auto steps = measure_scrolls(table, frozen);
    for (std::size_t i = 0; i < steps.size(); ++i) {
        const QSize port = steps[i].viewport;
        const long long area = static_cast<long long>(port.width()) * port.height();
        if (plain[i].area >= area) {
            EXPECT_EQ(plain[i].viewport, port);
            EXPECT_EQ(plain[i].offset, steps[i].offset);
            EXPECT_LE(steps[i].area, plain[i].area) << i;
        } else {
            EXPECT_LT(steps[i].area, area / 2) << i;
        }
    }
    // The frozen heading lies over the header, above frozen_.
    auto* heading = table.findChild<QHeaderView*>(QStringLiteral("frozenHeader"));
    ASSERT_NE(heading, nullptr);
    const QHeaderView* header = table.horizontalHeader();
    EXPECT_EQ(heading->mapToGlobal(QPoint()),
              QPoint(frozen->mapToGlobal(QPoint()).x(), header->mapToGlobal(QPoint()).y()));
    EXPECT_EQ(heading->size(), QSize(frozen->width(), header->height()));
}

// The frozen heading draws the sort arrow the table's header has now. A
// heading sorted the other way on a frozen column was redrawn only on the
// table's header (under the frozen heading, so not painted at all), and the
// frozen one went on showing the order before: ▼ on File name sorted A to Z.
TEST(TableSelection, TheFrozenHeadingRedrawsTheSortArrowAsItTurns) {
    QStandardItemModel model(4, frozen_test_columns);
    FillColumnTable table(model, 1, all_but_the_file_name());
    set_up_like_the_videos_table(table, model, QSize(500, 200));
    ASSERT_TRUE(QTest::qWaitForWindowExposed(&table));
    auto* frozen = table.findChild<QHeaderView*>(QStringLiteral("frozenHeader"));
    ASSERT_NE(frozen, nullptr);
    QHeaderView* header = table.horizontalHeader();
    header->setSortIndicatorShown(true);
    header->setSortIndicator(1, Qt::AscendingOrder);
    paint_now(table);
    for (const Qt::SortOrder order : {Qt::DescendingOrder, Qt::AscendingOrder}) {
        PaintedArea painted(frozen->viewport());
        header->setSortIndicator(1, order);  // the same column, the other way
        paint_now(table);
        EXPECT_GT(painted.area, 0) << (order == Qt::AscendingOrder ? "ascending" : "descending");
    }
}

// Two quick clicks on a heading are two clicks (quick_clicks_count): Windows
// sends the second as a double-click (press, release, double-click, release),
// which the heading took as no click at all, so a table clicked twice quickly
// stayed as the first click sorted it.
TEST(TableHeadings, AQuickSecondClickIsAClick) {
    QTableWidget table(3, 2);
    for (int row = 0; row < 3; ++row) {
        table.setItem(row, 0, new QTableWidgetItem(QStringList{"b", "a", "c"}[row]));
    }
    table.setSortingEnabled(true);
    QHeaderView* heading = table.horizontalHeader();
    quick_clicks_count(heading);
    table.show();
    QSignalSpy clicked(heading, &QHeaderView::sectionClicked);
    const QPoint at(heading->sectionViewportPosition(0) + heading->sectionSize(0) / 2, heading->height() / 2);
    const auto click = [&](QEvent::Type first) {
        for (const QEvent::Type type : {first, QEvent::MouseButtonRelease}) {
            QMouseEvent event(type, at, heading->viewport()->mapToGlobal(at), Qt::LeftButton,
                              type == QEvent::MouseButtonRelease ? Qt::NoButton : Qt::LeftButton, Qt::NoModifier);
            QApplication::sendEvent(heading->viewport(), &event);
        }
        return table.item(0, 0)->text();
    };
    const QString first = click(QEvent::MouseButtonPress);  // whichever way it turned the column
    ASSERT_NE(first, "b");
    EXPECT_EQ(click(QEvent::MouseButtonDblClick), first == "a" ? "c" : "a");
    EXPECT_EQ(click(QEvent::MouseButtonPress), first);  // a third, slower
    EXPECT_EQ(clicked.count(), 3);
}

// The Videos tab's headings, in a window. The window goes before the videos'
// folder: it may still be reading them.
class VideosHeading : public WindowTest {
protected:
    static void SetUpTestSuite() {
        folder_ = new test::Folder;
        make_window(Settings::load(), QSize(1600, 700));
    }
    static void TearDownTestSuite() {
        WindowTest::TearDownTestSuite();
        delete folder_;
        folder_ = nullptr;
    }
    static test::Folder* folder_;
};

test::Folder* VideosHeading::folder_ = nullptr;

// A quick second click on a heading sorts the other way: Windows sends it as
// a double-click with no second press, which QHeaderView took for no click,
// so every second quick click on File name was lost, on the frozen heading
// the user clicks as on the table's own. On a metric's tick box, a quick
// second click ticks it back, and sorts nothing.
TEST_F(VideosHeading, AQuickSecondClickSortsAgain) {
    QStringList paths;
    for (const char* name : {"b.mkv", "a.mkv", "c.mkv"}) {
        std::ofstream(*folder_ / name) << name;
        paths << QString::fromStdString((*folder_ / name).string());
    }
    auto* table = window_->findChild<FillColumnTable*>();
    ASSERT_NE(table, nullptr);
    emit table->filesDropped(paths);
    ASSERT_EQ(table->model()->rowCount(), 3);
    const auto names = [table] {
        QStringList shown;
        for (int row = 0; row < table->model()->rowCount(); ++row) {
            shown << table->model()->index(row, col_path).data().toString();
        }
        return shown;
    };
    const auto send = [](QHeaderView* heading, const QPoint& at, QEvent::Type type) {
        QWidget* surface = heading->viewport();
        QMouseEvent event(type, at, surface->mapToGlobal(at), Qt::LeftButton,
                          type == QEvent::MouseButtonRelease ? Qt::NoButton : Qt::LeftButton, Qt::NoModifier);
        QApplication::sendEvent(surface, &event);
    };
    const QStringList ascending{"a.mkv", "b.mkv", "c.mkv"};
    const QStringList descending{"c.mkv", "b.mkv", "a.mkv"};
    auto* frozen = table->findChild<QHeaderView*>(QStringLiteral("frozenHeader"));
    ASSERT_NE(frozen, nullptr);
    auto* header = qobject_cast<CheckableHeaderView*>(table->horizontalHeader());
    ASSERT_NE(header, nullptr);
    for (QHeaderView* heading : {frozen, static_cast<QHeaderView*>(header)}) {
        const char* which = heading == frozen ? "frozen heading" : "table's heading";
        const QPoint at(heading->sectionViewportPosition(col_path) + heading->sectionSize(col_path) / 2,
                        heading->height() / 2);
        send(heading, at, QEvent::MouseButtonPress);
        send(heading, at, QEvent::MouseButtonRelease);
        EXPECT_EQ(names(), ascending) << which << ", the first click";
        send(heading, at, QEvent::MouseButtonDblClick);  // the second, as Windows sends it within its double-click time
        send(heading, at, QEvent::MouseButtonRelease);
        EXPECT_EQ(names(), descending) << which << ", the quick second click";
    }
    // The first metric tick box in view.
    int ticked = -1;
    for (int visual = 0; visual < header->count() && ticked < 0; ++visual) {
        const int column = header->logicalIndex(visual);
        const QRect box = header->section_indicator_rect(column);
        const MetricColumn* metric = metric_column_of(column);
        if (metric != nullptr && !metric_definition(metric->key).is_plane() && !header->isSectionHidden(column) &&
            header->viewport()->rect().contains(box)) {
            ticked = column;
        }
    }
    ASSERT_GE(ticked, 0);
    const bool was = header->is_checked(ticked);
    const QPoint box = header->section_indicator_rect(ticked).center();
    send(header, box, QEvent::MouseButtonPress);
    send(header, box, QEvent::MouseButtonRelease);
    EXPECT_NE(header->is_checked(ticked), was);
    send(header, box, QEvent::MouseButtonDblClick);
    send(header, box, QEvent::MouseButtonRelease);
    EXPECT_EQ(header->is_checked(ticked), was);  // ticked back
    EXPECT_EQ(names(), descending);              // and nothing sorted
}

class TableRun : public WindowTest {};

TEST_F(TableRun, ReorderingCheckedVideosClearsTheOldRunAndKeepsTheCurrentVideo) {
    add_psnr_row("b.mkv");
    add_psnr_row("a.mkv");
    auto* table = window_->findChild<FillColumnTable*>();
    ASSERT_NE(table, nullptr);
    auto* videos = qobject_cast<VideosTable*>(table->model());
    ASSERT_NE(videos, nullptr);
    auto* frozen = table->findChild<QTableView*>(QStringLiteral("frozenColumns"));
    ASSERT_NE(frozen, nullptr);
    videos->select_if_none(0);
    QApplication::processEvents();
    for (bool cancelled : {false, true}) {
        SCOPED_TRACE(cancelled);
        finish_table_run(cancelled);
        ASSERT_FALSE(videos->reorder({0, 1}));
        QApplication::processEvents();
        ASSERT_FALSE(run_summary().isEmpty());
        if (cancelled) {
            ASSERT_TRUE(videos->move_rows({1}, 0));
        } else {
            ASSERT_TRUE(videos->sort_by(col_path));
        }
        QApplication::processEvents();
        EXPECT_TRUE(run_summary().isEmpty());
        const int row = cancelled ? 0 : 1;
        EXPECT_EQ(videos->selected_rows(), std::set<int>{row});
        EXPECT_EQ(table->currentIndex().row(), row);
        EXPECT_EQ(frozen->currentIndex(), table->currentIndex());
        EXPECT_EQ(videos->index(row, col_path).data().toString(), "b.mkv");
    }
}

// Files dragged over the frozen columns (the tick box and File name) and
// dropped there are dropped on the table. The frozen view took the drag and
// passed it on, and Qt handed each of its moves straight back to the view,
// the widget that took its start: the app overflowed its stack and closed,
// on any drag over File name, a test video's row or a file from outside.
TEST(TableSelection, FilesDroppedOnTheFrozenColumnsReachTheTable) {
    QStandardItemModel model(4, frozen_test_columns);
    FillColumnTable table(model, 1, all_but_the_file_name());
    table.setDragEnabled(true);  // as MainWindow sets up the Videos table
    table.setDragDropMode(QAbstractItemView::DragDrop);
    set_up_like_the_videos_table(table, model, QSize(500, 200));
    ASSERT_TRUE(QTest::qWaitForWindowExposed(&table));
    auto* frozen = table.findChild<QTableView*>(QStringLiteral("frozenColumns"));
    ASSERT_NE(frozen, nullptr);
    QSignalSpy dropped(&table, &FillColumnTable::filesDropped);
    QMimeData files;
    files.setUrls({QUrl::fromLocalFile(QCoreApplication::applicationFilePath())});
    // Over a File name cell, sent where the system's drag sends it: the
    // widget under the mouse, which hands it up to the one that takes drops.
    const QPointF name = frozen->viewport()->mapFrom(
        table.viewport(), table.visualRect(table.model()->index(1, 1)).center());
    // A drag's events are made from a QPointF since Qt 6.12, which deprecates the QPoint they took before.
#if QT_VERSION >= QT_VERSION_CHECK(6, 12, 0)
    const QPointF over = name;
#else
    const QPoint over = name.toPoint();
#endif
    QDragEnterEvent enter(over, Qt::CopyAction, &files, Qt::NoButton, {});
    QCoreApplication::sendEvent(frozen->viewport(), &enter);
    EXPECT_TRUE(enter.isAccepted());
    QDragMoveEvent move(over, Qt::CopyAction, &files, Qt::NoButton, {});
    QCoreApplication::sendEvent(frozen->viewport(), &move);
    EXPECT_TRUE(move.isAccepted());
    QDropEvent drop(name, Qt::CopyAction, &files, Qt::NoButton, {});
    QCoreApplication::sendEvent(frozen->viewport(), &drop);
    EXPECT_TRUE(drop.isAccepted());
    QCoreApplication::processEvents();  // said once the drop has returned (issue #202)
    EXPECT_EQ(dropped.count(), 1);
}

}  // namespace
}  // namespace vml::app
