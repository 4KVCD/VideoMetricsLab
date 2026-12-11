// The Videos tab's table of test videos: the widget (a FillColumnTable), its
// header with the metrics' tick boxes, its delegates, and every cell. It is
// the only code that changes the list of rows (RowsModel), always together
// with the table, so the two never disagree. What a row shows is the
// window's to decide: it builds each cell's look (row_cells.h) and this shows
// it, making the same calls on the cell's item as the window made before.
//
// Besides the cells, the table holds what only it knows: each row's tick
// (checked_rows), the header's metric ticks (header_ticked), the selection
// and the sort arrow. Its signals pass on what the user did with it; the
// window decides what that does (nothing during a run, for most).
#pragma once

#include <QList>
#include <QMap>
#include <QObject>
#include <QPoint>
#include <QRect>
#include <QString>
#include <QStringList>
#include <QTimer>

#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "row_cells.h"
#include "rows_model.h"

class QTableWidgetItem;

namespace vml::app {

class CheckableHeaderView;
class FillColumnTable;
class RemoveMarkDelegate;

class VideosTable : public QObject {
    Q_OBJECT

public:
    // What it reads of the window.
    struct Window {
        RowsModel& rows;  // the rows, in the table's order: changed only here
        // Whether the rows' remove marks are locked (during a run, with
        // Remove selected).
        std::function<bool()> removal_locked;
        // Whether Highlight best/worst scores is ticked.
        std::function<bool()> highlighted;
        // Called first by apply_best_worst: the test videos card's save button.
        std::function<void()> before_best_worst;
    };
    explicit VideosTable(Window window);
    // The remove marks' delegate let go of this (it lives with the table, a
    // widget of the window, which is deleted after this).
    ~VideosTable() override;
    VideosTable(const VideosTable&) = delete;
    VideosTable& operator=(const VideosTable&) = delete;

    // Makes the table: its columns in their places, the metric headings'
    // ticks as `header_ticks` says, its delegates and how it behaves.
    // `show_columns` is called once the columns are made, to show or hide
    // the metrics' (set_column_shown), before the table's sizes are set.
    void build(const QMap<int, bool>& header_ticks, const std::function<void()>& show_columns);
    // The widget, to lay out and for what looks at it as a whole (the
    // shortcuts, the exports, the selection model's signals, the call-outs'
    // outlines): never its items.
    FillColumnTable& table() const { return *table_; }
    // The columns at least as wide as their headings, the header as tall as
    // the tallest: at build, and again once the style sheet is set.
    void fit_to_headings();

    // ------------------------------------------------------------- the list
    // (Each change is told once, whole: list_changed.)
    enum class ListChange { added, removed, reordered };
    // A row for `row_data` at the end: its cells made (the tick box ticked,
    // "Probing..."), then the row added to the list. Returns its index.
    int append(std::shared_ptr<RowData> row_data);
    // `rows`, highest first, so each index is still the row it named.
    void remove_rows(const std::set<int, std::greater<>>& rows);
    void clear();
    // Row i takes the place of row order[i], the same videos staying
    // selected and current. False, and nothing moves, unless `order` names
    // every row once and moves at least one.
    bool reorder(const std::vector<int>& order);
    // `rows`, in their order, before row `target` (rowsMoved's), the sort
    // arrow gone if any row moved.
    bool move_rows(const QList<int>& rows, int target);
    // Sorted by `column`, the same column again the other way; a row without
    // a value goes last either way. Nothing where no row has one.
    bool sort_by(int column);
    // The sort arrow gone: rows are added at the end, so the table is not in
    // its order any more.
    void clear_sort();

    // ------------------------------------------------------------ the cells
    // Every metric cell of `row`, each as `look_of` says, none read back as
    // the user's click (metric_ticked).
    void show_metric_cells(int row, const std::function<MetricCellLook(const MetricColumn&)>& look_of);
    void show_name(int row, const NameLook& look);
    void show_bars(int row, const BarsLook& look);
    // Scaling, Media info and Video bitrate are fitted to their contents:
    // each refits its column when the cell's text or warning glyph changes,
    // the glyph alone too (a length mark once the reference is read).
    void show_scaling(int row, const ScalingNote& note);
    void show_info(int row, const InfoLook& look);
    // The Approx. bitrate cell's text, and its tooltip where given.
    void show_bitrate(int row, const QString& text, const std::optional<QString>& tooltip = std::nullopt);
    // A cell's text; nothing where there is no cell.
    std::optional<QString> text(int row, int column) const;

    // ------------------------------------------------------------ the ticks
    std::vector<int> checked_rows() const;
    bool checked(int row) const;
    void set_checked(int row, bool checked);
    bool header_ticked(int column) const;
    // Without header_tick_toggled: the header brought in line with a change
    // made elsewhere.
    void set_header_tick(int column, bool ticked);

    // -------------------------------------------------------- the selection
    // The rows any selected cell is in.
    std::set<int> selected_rows() const;
    // `row` selected where no row is (FillColumnTable::select_row_if_none_is).
    void select_if_none(int row);

    // --------------------------------------------------- columns and looks
    void set_column_shown(int column, bool shown);
    // The columns fitted to their contents (show_scaling) fitted again, once
    // the window is next idle: after a video is read, and for a new theme,
    // whose text and glyph widths may differ. A new text size is seen by the
    // table itself (eventFilter).
    void refit_content_columns();
    // apply_best_worst once the window is next idle: one pass over the table
    // for every change that lands in one go (a run's results, the saved
    // scores', rows removed).
    void schedule_best_worst();
    // Each metric's best score green and its worst red, among the rows'
    // (MetricDefinition::best_and_worst), while highlighted; no colour
    // otherwise.
    void apply_best_worst();
    // Each cell with a colour of its own in the theme's counterpart.
    void recolour();
    // The remove marks drawn again (locked or not), in the frozen columns'
    // view too.
    void repaint_marks();
    // During a run: no files dropped, no rows dragged.
    void set_locked(bool locked);
    // Where a cell is, in the viewport's coordinates (the frozen columns'
    // where they are drawn).
    QRect cell_rect(int row, int column) const;

signals:
    // A metric's tick box in a row clicked: only a box that now disagrees
    // with the row it stands for.
    void metric_ticked(int row, int column, bool checked);
    // A metric's heading's tick box clicked.
    void header_tick_toggled(int column, bool checked);
    void selection_changed();
    void files_dropped(const QStringList& paths);
    // Rows dragged within the table, before row `target`.
    void rows_dragged(const QList<int>& rows, int target);
    // A heading clicked (not on its tick box): a quick second click too.
    void heading_clicked(int column);
    // A row's remove mark clicked, while not locked.
    void remove_clicked(int row);
    // A right-click on the table, at `position` in its viewport.
    void menu_requested(const QPoint& position);
    // A right-click on the header, at `global` on the screen.
    void header_menu_requested(const QPoint& global);
    // A metric's heading dragged to another place: the metrics (not planes)
    // in their new order.
    void metric_moved(const std::vector<std::string>& order);
    // The list changed, the only way it does: a row added (not read yet, nor
    // given what its adder knows of it), rows removed, or all put in another
    // order. Rows after one removed, and those moved, have other numbers now.
    void list_changed(VideosTable::ListChange change);

private:
    // build's parts.
    void build_header(const QMap<int, bool>& header_ticks);
    void build_marks();
    // The columns in their places: the marks, the tick box, File name and
    // the video's columns first, then the metrics in the order shown
    // (metric_columns), each plane after its metric.
    void lay_out_metric_columns();
    // A heading dragged to another place (QHeaderView::sectionMoved): a
    // metric's moves it in every list (metric_moved); any other column, or a
    // plane, goes back to its place.
    void on_column_moved(int column);
    // itemChanged, read as a click on a metric's tick box or not.
    void on_item_changed(QTableWidgetItem* item);
    // `column` fitted again where `item`, its cell just written, changed
    // what sets the column's width (its text, or whether it has the glyph)
    // from `before` (fitted_content, read before the write).
    void fit_if_changed(int column, const std::pair<QString, bool>& before, const QTableWidgetItem& item);
    // Fitted to their contents once the window is next idle, however many
    // rows ask meanwhile.
    void fit_columns(std::initializer_list<int> columns);
    void fit_pending_columns();
    // The table's own FontChange (a new Windows Text size, or Modern's
    // sizes): the fitted columns fitted again.
    bool eventFilter(QObject* watched, QEvent* event) override;

    Window window_;
    FillColumnTable* table_ = nullptr;  // the window's widget: deleted with it, after this
    CheckableHeaderView* header_ = nullptr;
    RemoveMarkDelegate* marks_ = nullptr;
    QTimer best_worst_timer_;
    std::optional<int> sort_column_;
    Qt::SortOrder sort_order_ = Qt::AscendingOrder;
    // Set while the table writes its own metric cells: itemChanged is then
    // not a click.
    bool syncing_ = false;
    bool laying_out_columns_ = false;  // lay_out_metric_columns' own moves are not the user's
    std::set<int> columns_to_fit_;
};

}  // namespace vml::app
