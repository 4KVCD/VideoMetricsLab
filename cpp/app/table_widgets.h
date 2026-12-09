// The app's table widgets (widgets.h): a header with tick boxes, delegates
// that draw a cell's mark, a table whose column fills its width and whose
// leading columns stay while it scrolls sideways, and a table's height to
// its rows.
#pragma once

#include <QAccessible>
#include <QColor>
#include <QFont>
#include <QFontMetrics>
#include <QIcon>
#include <QHeaderView>
#include <QItemSelectionModel>
#include <QLabel>
#include <QLayout>
#include <QList>
#include <QPalette>
#include <QPushButton>
#include <QMap>
#include <QScrollArea>
#include <QSlider>
#include <QSize>
#include <QStringList>
#include <QStyledItemDelegate>
#include <QTabBar>
#include <QTabWidget>
#include <QTableWidget>

#include <functional>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

class QAction;
class QComboBox;
class QMenu;
class QMimeData;
class QWheelEvent;
class QToolButton;

namespace vml::app {

// A horizontal header where chosen sections have a checkbox, as FFMetrics'
// PSNR, SSIM and XPSNR columns do, so that which metrics are calculated is
// set right above the column the results go in. `checkable` maps a section's
// index to its first checked state; other sections are ordinary headers.
class CheckableHeaderView : public QHeaderView {
    Q_OBJECT

public:
    CheckableHeaderView(const QMap<int, bool>& checkable, QWidget* parent = nullptr);

    // Whether a section's checkbox is checked.
    bool is_checked(int section) const;
    // Sets a checkbox without sending sectionToggled, for bringing the header
    // in line with a change made elsewhere, which must not loop back.
    void set_checked(int section, bool value);
    // Where this section's checkbox is drawn, in viewport coordinates: the
    // geometry paintSection uses, so what can be clicked is what is seen.
    QRect section_indicator_rect(int section) const;
    // The size a section's heading and its checkbox need, hidden sections
    // included (Qt's sectionSizeHint is 0 for those).
    QSize content_size(int section) const { return sectionSizeFromContents(section); }

signals:
    void sectionToggled(int section, bool checked);

protected:
    void paintSection(QPainter* painter, const QRect& rect, int logical_index) const override;
    QSize sectionSizeFromContents(int logical_index) const override;
    void mousePressEvent(QMouseEvent* event) override;
    void mouseDoubleClickEvent(QMouseEvent* event) override;

private:
    QRect indicator_rect(const QRect& rect) const;
    // Toggles the checkbox at `position`, if there is one there.
    bool toggle_at(const QPoint& position);

    QMap<int, bool> checked_;
};

// Draws a selected cell that has a background of its own (the Videos tab's
// best and worst scores, green and red) in that background, with the
// selection as bands along its edges; any other cell as Qt does. VML
// Modern's style sheet gives tables a selection-background-color, which a
// style sheet paints over the cell's own background: with Highlight
// best/worst results ticked, the selected video's best and worst could not
// be seen.
class MarkedCellDelegate : public QStyledItemDelegate {
public:
    using QStyledItemDelegate::QStyledItemDelegate;

    void paint(QPainter* painter, const QStyleOptionViewItem& option, const QModelIndex& index) const override;
};

// A QTableWidget where one column (`fill_column`) always grows to fill the
// space the others leave, while the user can still resize it by dragging.
// Qt's own Stretch mode fills the space too, but stops the column being
// dragged at all. It also takes files dropped from outside (filesDropped) and
// its own rows dragged within it (rowsMoved), moving nothing itself: what a
// row is lives with its owner. Its leading columns can stay in place while
// the others scroll sideways (freeze_leading_columns).
// A row's remove mark, a click on which removes that row (Metric Graphs'
// lines, the Videos table's videos): a circled cross drawn rather than a
// character (U+2BBE and the like are in few fonts) in the text's colour, its
// pen heavier and its shape tinted under the pointer. Not the danger colour:
// a row removed deletes nothing (docs/ARCHITECTURE.md, "Removing and
// deleting"). The cell's text is not drawn. `tooltip`, where set, says what
// a click on the cell does (else the cell's own tooltip); where `off` says
// so, the mark is drawn disabled, and the caller ignores its clicks; where
// `absent` says so, the cell is drawn empty (a row with nothing to remove).
class RemoveMarkDelegate : public QStyledItemDelegate {
public:
    using QStyledItemDelegate::QStyledItemDelegate;

    static constexpr int mark = 14;  // the shape's size, in pixels at 100 % text size (theme::scaled)
    std::function<QString(const QModelIndex&)> tooltip;
    std::function<bool(const QModelIndex&)> off;
    std::function<bool(const QModelIndex&)> absent;

    void paint(QPainter* painter, const QStyleOptionViewItem& option, const QModelIndex& index) const override;
    QSize sizeHint(const QStyleOptionViewItem& option, const QModelIndex& index) const override;
    bool helpEvent(QHelpEvent* event, QAbstractItemView* view, const QStyleOptionViewItem& option,
                   const QModelIndex& index) override;

    // Hovering drawn on `view`: its viewport told of the pointer's moves
    // (Qt::WA_Hover), which an item view's viewport is not by default.
    static void track_hover(QAbstractItemView* view);

    // An item for a cell this draws, for a table with none there: what a
    // screen reader says for the cell is what a click on it does (`tooltip`,
    // asked as it is read, so it follows the row as it moves and changes).
    QTableWidgetItem* new_item() const;
};

class FillColumnTable : public QTableWidget {
    Q_OBJECT

public:
    FillColumnTable(int rows, int columns, int fill_column, std::vector<int> other_columns, QWidget* parent = nullptr);

    void setHorizontalHeader(QHeaderView* header);

    // The first `count` columns as shown stay in place while the others
    // scroll sideways under them: a view of those columns alone (frozen_)
    // lies over the table's leading edge, sharing its rows, selection and
    // delegate. Called once the table is set up (header, delegate, drags).
    void freeze_leading_columns(int count);

    // The cell at a point, and where a cell is, as the user sees them: a
    // frozen column's cells where frozen_ draws them.
    QModelIndex indexAt(const QPoint& position) const override;
    QRect visualRect(const QModelIndex& index) const override;
    // A frozen cell scrolls only the rows; another one is brought out past
    // the frozen columns, not left under them.
    void scrollTo(const QModelIndex& index, ScrollHint hint = EnsureVisible) override;

    // The local files (not folders) a drag carries.
    static QStringList dropped_files(const QMimeData* mime);

    // Whether drops are taken (not during a run).
    bool drops_allowed = true;

    // Selects `row` when no row is selected, as new rows are added: so that
    // what is shown for the selection (the Options panel) is there without a
    // click first. A selection the user made is left as it is.
    void select_row_if_none_is(int row);

    // While the table has rows, one of them stays selected (what is shown for
    // the selection, the Options panel, is then always there): a click where
    // there is no row does nothing, and whatever else would leave none
    // selected (Ctrl+click on the only one, a drag over no row, removing the
    // rows selected) selects the last row selected again, or the nearest.
    void keep_a_row_selected();
    // Columns whose cells a press doesn't select (a row mark's): the
    // selection stays as it was, and only the click acts.
    std::vector<int> unselecting_columns;

signals:
    // Files dropped on the table from outside it: their paths, once the
    // drop has returned (issue #202).
    void filesDropped(const QStringList& paths);
    // Rows dragged within the table: the rows moved, in order, and the row
    // they go before (rowCount() for the end).
    void rowsMoved(const QList<int>& rows, int target);

protected:
    void mousePressEvent(QMouseEvent* event) override;
    QItemSelectionModel::SelectionFlags selectionCommand(const QModelIndex& index,
                                                         const QEvent* event = nullptr) const override;
    void resizeEvent(QResizeEvent* event) override;
    void dragEnterEvent(QDragEnterEvent* event) override;
    void dragMoveEvent(QDragMoveEvent* event) override;
    void dragLeaveEvent(QDragLeaveEvent* event) override;
    void dropEvent(QDropEvent* event) override;
    void paintEvent(QPaintEvent* event) override;
    void focusInEvent(QFocusEvent* event) override;
    void focusOutEvent(QFocusEvent* event) override;
    void updateGeometries() override;
    void scrollContentsBy(int dx, int dy) override;
    bool eventFilter(QObject* watched, QEvent* event) override;

private:
    friend class FrozenColumnsView;  // paints the drop line
    enum class DropKind { none, rows, files };

    DropKind drop_kind(QDropEvent* event) const;
    int insertion_row(QDropEvent* event) const;
    void set_drop_line(std::optional<int> row);
    // Draws the drop line across `port` (the table's viewport or frozen_'s).
    void paint_drop_line(QWidget* port) const;
    void on_section_resized(int logical_index, int old_size, int new_size);
    void recalculate_fill_column();
    bool is_frozen(int logical_column) const;
    // Where frozen_'s columns are seen, in the viewport's coordinates.
    QRect frozen_strip() const;
    // Puts frozen_ on the strip and its heading over the header.
    void place_frozen_view();
    // Where frozen_'s viewport starts in the table's.
    QPoint frozen_offset() const;

    std::optional<int> drop_line_;  // the row a dragged row would go before, while dragging
    QTableView* frozen_ = nullptr;   // freeze_leading_columns' view, over the table's leading edge
    QHeaderView* frozen_header_ = nullptr;  // frozen_'s heading, over the table's header
    int frozen_count_ = 0;
    // The header's sort arrow as frozen_ last drew it: (shown, column, order).
    std::tuple<bool, int, Qt::SortOrder> frozen_sort_{false, -1, Qt::AscendingOrder};
    // Redraws frozen_header_ if the header's sort arrow is not what it drew.
    void follow_sort_arrow();
    // follow_sort_arrow as `header`'s arrow changes.
    void watch_sort_arrow(QHeaderView* header);
    bool keeps_a_row_ = false;      // keep_a_row_selected
    int last_selected_row_ = 0;     // the row selected last, for keep_a_row_selected
    bool reselect_pending_ = false; // keep_a_row_selected will select one
    // What the drag over the table carries, found once when it enters: a
    // drag move comes with every mouse move, and finding it again then would
    // look at every dragged file on disk each time.
    DropKind drag_kind_ = DropKind::none;
    int fill_column_;
    std::vector<int> other_columns_;
    bool recalculating_ = false;
    // A manual drag of the fill column past the width that just fills the
    // space: without it, any later resize would set the column straight back.
    std::optional<int> fill_column_user_width_;
};

// A table sized to its rows, up to `rows` of them: the tab scrolls, not the
// table, for a usual number of rows. Made again once the style is set: the
// header's and rows' heights follow it.
void fit_table_height(QTableWidget* table, int rows);

}  // namespace vml::app
