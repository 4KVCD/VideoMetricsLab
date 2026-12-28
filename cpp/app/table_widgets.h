// Custom table widgets: a checkable horizontal header, delegates for highlighted
// cells and row-removal icons, a fill-column table with optional frozen leading
// columns, and height-fitting helpers.
#pragma once

#include <QHeaderView>
#include <QItemSelectionModel>
#include <QList>
#include <QMap>
#include <QStringList>
#include <QStyledItemDelegate>
#include <QTableWidget>

#include <functional>
#include <optional>
#include <set>
#include <tuple>
#include <vector>

class QMimeData;

namespace vml::app {

// Horizontal header that draws a checkbox on selected sections (e.g. PSNR,
// SSIM, and XPSNR columns) so users can toggle metrics directly above their
// result columns. `checkable` maps section indices to initial checked states;
// unlisted sections behave as normal headers.
class CheckableHeaderView : public QHeaderView {
    Q_OBJECT

public:
    CheckableHeaderView(const QMap<int, bool>& checkable, QWidget* parent = nullptr);

    // Whether a section's checkbox is checked.
    bool is_checked(int section) const;
    // Sets a section's checked state without emitting sectionToggled, avoiding
    // feedback loops when syncing from external state.
    void set_checked(int section, bool value);
    // Returns the checkbox rect in viewport coordinates (matching paintSection
    // so hit testing aligns with what is drawn).
    QRect section_indicator_rect(int section) const;
    // Returns the size needed for a section's label and checkbox, including
    // hidden sections (for which Qt's sectionSizeHint returns 0).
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

// Paints selected cells that have an explicit background (such as best/worst
// green/red score highlights) by preserving their background and drawing the
// selection color as top/bottom bands. VML Modern's stylesheet otherwise paints
// selection-background-color over the cell's own background, hiding highlights
// on the selected row.
class MarkedCellDelegate : public QStyledItemDelegate {
public:
    using QStyledItemDelegate::QStyledItemDelegate;

    void paint(QPainter* painter, const QStyleOptionViewItem& option, const QModelIndex& index) const override;
};

// Delegate that draws a circled-X remove icon in the text color (heavier pen
// and subtle fill on hover) instead of a Unicode glyph, which many fonts lack.
// Uses text color rather than danger red because removing a row does not delete
// files. Cell text is ignored. Optional callbacks supply the tooltip, disabled
// state (`off`), and empty-cell state (`absent`).
class RemoveMarkDelegate : public QStyledItemDelegate {
public:
    using QStyledItemDelegate::QStyledItemDelegate;

    static constexpr int mark = 14;  // icon diameter in pixels at 100% text scale (theme::scaled)
    std::function<QString(const QModelIndex&)> tooltip;
    std::function<bool(const QModelIndex&)> off;
    std::function<bool(const QModelIndex&)> absent;

    void paint(QPainter* painter, const QStyleOptionViewItem& option, const QModelIndex& index) const override;
    QSize sizeHint(const QStyleOptionViewItem& option, const QModelIndex& index) const override;
    bool helpEvent(QHelpEvent* event, QAbstractItemView* view, const QStyleOptionViewItem& option,
                   const QModelIndex& index) override;

    // Enables hover repaints on `view`'s viewport (disabled by default on item views).
    static void track_hover(QAbstractItemView* view);

    // Creates a table item whose accessible text dynamically queries `tooltip`
    // so screen readers announce the row's current remove action.
    QTableWidgetItem* new_item() const;
};

// QTableWidget whose `fill_column` automatically expands to fill remaining
// viewport width while remaining user-resizable (unlike Qt's Stretch mode).
// Supports external file drops (filesDropped), internal row reordering
// (rowsMoved, leaving actual data moves to the owner), and optionally freezing
// leading columns during horizontal scrolling (freeze_leading_columns).
class FillColumnTable : public QTableWidget {
    Q_OBJECT

public:
    FillColumnTable(int rows, int columns, int fill_column, std::vector<int> other_columns, QWidget* parent = nullptr);

    void setHorizontalHeader(QHeaderView* header);

    // Keeps the first `count` visible columns pinned on the leading edge while
    // remaining columns scroll horizontally underneath, using an overlay view
    // (`frozen_`) that shares the model, selection, and delegates. Call after
    // configuring the header, delegates, and drag settings.
    void freeze_leading_columns(int count);

    // Returns hit-test index and visual rect accounting for the frozen overlay.
    QModelIndex indexAt(const QPoint& position) const override;
    QRect visualRect(const QModelIndex& index) const override;
    // Scrolls vertically only for frozen cells; scrolls non-frozen cells clear
    // of the frozen overlay strip.
    void scrollTo(const QModelIndex& index, ScrollHint hint = EnsureVisible) override;

    // Extracts existing local file paths (excluding directories) from drop MIME data.
    static QStringList dropped_files(const QMimeData* mime);

    // Disables drops while a scoring run is in progress.
    bool drops_allowed = true;

    std::set<int> selected_rows() const;

    // Selects `row` only if nothing is currently selected, so selection-driven
    // panels (e.g. Options) populate immediately without overriding user selection.
    void select_row_if_none_is(int row);

    // Ensures at least one row stays selected whenever the table is non-empty:
    // clicks on empty space do nothing, and actions that would clear selection
    // (Ctrl+click, dragging off rows, removing selected rows) restore the last
    // or nearest row.
    void keep_a_row_selected();
    // Columns whose clicks should not change the row selection (e.g. remove icons).
    std::vector<int> unselecting_columns;

signals:
    // Emitted queued after external file drops complete (issue #202).
    void filesDropped(const QStringList& paths);
    // Emitted when rows are dragged internally: sorted source row indices and
    // the destination row index before which to insert (`rowCount()` for end).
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
    struct Drop {
        QModelIndexList rows;
        QStringList files;
    };
    Drop drop_contents(const QDropEvent* event) const;
    int insertion_row(QDropEvent* event) const;
    void set_drop_line(std::optional<int> row);
    // Draws the row-reorder insertion line across `port` (main or frozen viewport).
    void paint_drop_line(QWidget* port) const;
    void on_section_resized(int logical_index, int old_size, int new_size);
    void recalculate_fill_column();
    bool is_frozen(int logical_column) const;
    // Returns the frozen overlay strip rectangle in viewport coordinates.
    QRect frozen_strip() const;
    // Positions `frozen_` over the leading columns and `frozen_header_` over the header.
    void place_frozen_view();
    // Offset of `frozen_`'s viewport relative to the table's viewport.
    QPoint frozen_offset() const;

    std::optional<int> drop_line_;          // insertion row index during an internal row drag
    QTableView* frozen_ = nullptr;          // overlay view for frozen leading columns
    QHeaderView* frozen_header_ = nullptr;  // overlay header for frozen leading columns
    int frozen_count_ = 0;
    // Last sort indicator state painted by `frozen_header_`: (shown, column, order).
    std::tuple<bool, int, Qt::SortOrder> frozen_sort_{false, -1, Qt::AscendingOrder};
    // Repaints `frozen_header_` if the main header's sort indicator changed.
    void follow_sort_arrow();
    // Connects sort-indicator tracking to `header`.
    void watch_sort_arrow(QHeaderView* header);
    bool keeps_a_row_ = false;       // enabled by keep_a_row_selected()
    int last_selected_row_ = 0;      // fallback row for keep_a_row_selected()
    bool reselect_pending_ = false;  // coalesces queued re-selection
    // Validate again at drop, but never stat files on each mouse move.
    Qt::DropAction drag_action_ = Qt::IgnoreAction;
    int fill_column_;
    std::vector<int> other_columns_;
    bool recalculating_ = false;
    // User-dragged width of `fill_column_` when widened beyond the natural fill
    // width, so subsequent resizes do not snap it back.
    std::optional<int> fill_column_user_width_;
};

// Treats rapid double-clicks on header sections as regular sort clicks:
// Windows turns a quick second click into a double-click without a second press,
// which QHeaderView otherwise ignores for sorting. Double-clicking a column
// divider still auto-fits the column.
void quick_clicks_count(QHeaderView* header);

// Makes a table show data only: its cells cannot be edited and its rows have no numbers.
void make_read_only(QTableWidget* table);

// Fixes a table's height to fit its header, up to `rows` rows, and any active
// horizontal scrollbar so the enclosing tab scrolls instead of the table.
// Re-call after style changes that alter header or row heights.
void fit_table_height(QTableWidget* table, int rows);

}  // namespace vml::app
