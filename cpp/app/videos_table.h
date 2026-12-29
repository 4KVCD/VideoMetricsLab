// The Videos table model and its two views share the same RowsModel.
// User actions are forwarded to MainWindow, which decides which edits to accept.
#pragma once

#include <QAbstractTableModel>
#include <QFont>
#include <QList>
#include <QMap>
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

namespace vml::app {

class CheckableHeaderView;
class FillColumnTable;
class RemoveMarkDelegate;

class VideosTable : public QAbstractTableModel {
    Q_OBJECT

public:
    // Callbacks and state injected by MainWindow.
    struct Window {
        RowsModel& rows;  // authoritative row list, mutated only by VideosTable
        // True while scoring is running (disables per-row remove icons).
        std::function<bool()> removal_locked;
        // True when "Highlight best/worst scores" is enabled.
        std::function<bool()> highlighted;
        // Invoked at the start of apply_best_worst() (e.g. to refresh save button state).
        std::function<void()> before_best_worst;
    };
    explicit VideosTable(Window window);
    // Clears callbacks on `marks_` (owned by `table_`, which outlives `this`).
    ~VideosTable() override;
    VideosTable(const VideosTable&) = delete;
    VideosTable& operator=(const VideosTable&) = delete;

    int rowCount(const QModelIndex& parent = {}) const override;
    int columnCount(const QModelIndex& parent = {}) const override;
    QVariant headerData(int section, Qt::Orientation orientation, int role = Qt::DisplayRole) const override;
    QVariant data(const QModelIndex& cell, int role = Qt::DisplayRole) const override;
    void multiData(const QModelIndex& cell, QModelRoleDataSpan roles) const override;
    Qt::ItemFlags flags(const QModelIndex& cell) const override;
    bool setData(const QModelIndex& cell, const QVariant& value, int role = Qt::EditRole) override;
    Qt::DropActions supportedDropActions() const override { return Qt::CopyAction | Qt::MoveAction; }

    // Constructs the table, checkable header, delegates, and frozen columns.
    // Calls `show_columns` after column creation so hidden metrics are set
    // before column widths are fitted.
    void build(const QMap<int, bool>& header_ticks, const std::function<void()>& show_columns);
    // Underlying widget for layout, shortcuts, exports, and selection signals.
    FillColumnTable& table() const { return *table_; }
    // Ensures columns are at least as wide as their headings (including hidden
    // ones) and sets header minimum height; re-call after stylesheet application.
    void fit_to_headings();

    // --------------------------------------------------------- Row list mutations
    // Each mutation emits list_changed() once.
    enum class ListChange { added, removed, reordered };
    // Appends a new row for `row_data` (checked, "Probing...") and returns its index.
    int append(std::shared_ptr<RowData> row_data);
    // Removes rows in descending index order so remaining indices stay valid.
    void remove_rows(const std::set<int, std::greater<>>& rows);
    void clear();
    // Applies permutation `order` (row i becomes old row order[i]) while
    // preserving selection and current index. Returns false if no-op or invalid.
    bool reorder(const std::vector<int>& order);
    // Moves `rows` before `target` (from drag-and-drop), clearing any active sort.
    bool move_rows(const QList<int>& rows, int target);
    // Sorts rows by `column` (toggling ascending/descending on repeat clicks);
    // rows lacking a value sort last. Returns false if no row has a value.
    bool sort_by(int column);
    // Clears the sort indicator (e.g. when rows are appended or dragged).
    void clear_sort();

    // -------------------------------------------------------------- Cell updates
    // Creates or updates visible metric cells of `row` without emitting metric_ticked.
    void show_metric_cells(int row, const std::function<MetricCellLook(const MetricColumn&)>& look_of);
    void show_name(int row, const NameLook& look);
    void show_bars(int row, const BarsLook& look);
    // Scaling, Media info, and Approx. bitrate auto-fit their column when text
    // or warning-icon presence changes.
    void show_scaling(int row, const ScalingNote& note);
    void show_info(int row, const InfoLook& look);
    void show_bitrate(int row, const QString& text, const std::optional<QString>& tooltip = std::nullopt);
    std::optional<QString> text(int row, int column) const;

    // --------------------------------------------------------------- Checkboxes
    std::vector<int> checked_rows() const;
    bool checked(int row) const;
    void set_checked(int row, bool checked);
    bool header_ticked(int column) const;
    // Updates a metric header checkbox without emitting header_tick_toggled.
    void set_header_tick(int column, bool ticked);

    // ---------------------------------------------------------------- Selection
    std::set<int> selected_rows() const;
    // Selects `row` if no row is currently selected.
    void select_if_none(int row);

    // ------------------------------------------------------- Columns and styling
    // Hiding a metric releases its cells. Refresh rows after changing column visibility.
    void set_column_shown(int column, bool shown);
    // Schedules a deferred resize-to-contents for Info, Scaling, and Bitrate columns.
    void refit_content_columns();
    // Coalesces apply_best_worst() onto the next event-loop turn.
    void schedule_best_worst();
    // Highlights each metric's best (green) and worst (red) scores when enabled.
    void apply_best_worst();
    // Updates custom cell foreground colors for the active theme.
    void recolour();
    // Repaints remove-icon cells (including in the frozen overlay).
    void repaint_marks();
    // Disables file drops and row drag-reordering while scoring runs.
    void set_locked(bool locked);
    // Returns a cell's visual rect in viewport coordinates (accounting for frozen columns).
    QRect cell_rect(int row, int column) const;

signals:
    // Emitted when the user toggles a per-row metric checkbox.
    void metric_ticked(int row, int column, bool checked);
    // Emitted when the user toggles a metric header checkbox.
    void header_tick_toggled(int column, bool checked);
    void selection_changed();
    void files_dropped(const QStringList& paths);
    // Emitted when rows are drag-reordered before `target`.
    void rows_dragged(const QList<int>& rows, int target);
    // Emitted on header section click (including rapid double-clicks).
    void heading_clicked(int column);
    // Emitted when an unlocked row's remove icon is clicked.
    void remove_clicked(int row);
    // Emitted on table right-click (`position` in viewport coordinates).
    void menu_requested(const QPoint& position);
    // Emitted on header right-click (`global` in screen coordinates).
    void header_menu_requested(const QPoint& global);
    // Emitted when a metric header is dragged, with the new top-level metric key order.
    void metric_moved(const std::vector<std::string>& order);
    // Emitted after any append, removal, clear, or reorder.
    void list_changed(VideosTable::ListChange change);

private:
    void build_header(const QMap<int, bool>& header_ticks);
    void build_marks();
    // Orders fixed columns followed by metric columns (with planes after their parent metric).
    void lay_out_metric_columns();
    // Handles user column drags: emits metric_moved for primary metrics, snaps others back.
    void on_column_moved(int column);
    QVariant cell_role(const QModelIndex& cell, const VideoRowDisplay& row, int role) const;
    QVariant metric_role(const VideoRowDisplay::Metric& metric, int role) const;
    void changed(int row, int column);
    QStringList headings_;
    QStringList heading_tips_;
    QFont score_font_;  // Only the weight is explicit. Qt resolves the rest against the current view font.
    // Coalesces resizeColumnToContents() calls onto the next event-loop turn.
    void fit_columns(std::initializer_list<int> columns);
    void fit_pending_columns();
    // Refits content columns on table FontChange (text-scale or font update).
    bool eventFilter(QObject* watched, QEvent* event) override;

    Window window_;
    FillColumnTable* table_ = nullptr;  // owned by MainWindow's widget tree
    CheckableHeaderView* header_ = nullptr;
    RemoveMarkDelegate* marks_ = nullptr;
    QTimer best_worst_timer_;
    std::optional<int> sort_column_;
    Qt::SortOrder sort_order_ = Qt::AscendingOrder;
    bool laying_out_columns_ = false;  // suppresses on_column_moved() during programmatic moves
    std::set<int> columns_to_fit_;
};

}  // namespace vml::app
