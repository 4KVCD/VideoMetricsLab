#include "videos_table.h"

#include <QEvent>
#include <QFont>
#include <QFontMetrics>
#include <QHeaderView>
#include <QIcon>
#include <QItemSelection>
#include <QItemSelectionModel>
#include <QTableWidgetItem>

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <tuple>
#include <utility>
#include <variant>

#include "app_dialog.h"
#include "i18n.h"
#include "metric_list.h"
#include "metric_order.h"
#include "row_metrics.h"
#include "table_widgets.h"
#include "theme.h"
#include "vml/append.h"
#include "vml/metrics.h"
#include "widgets.h"
#include "window_helpers.h"

namespace vml::app {

namespace {

// Splits a filename into alternating case-folded text runs (even indices) and
// digit runs (odd indices) for natural sorting (e.g. "clip 9" < "clip 10").
std::vector<QString> natural_parts(const QString& name) {
    std::vector<QString> parts{QString()};
    bool digits = false;
    for (const QChar c : name) {
        if (c.isDigit() != digits) {
            digits = c.isDigit();
            parts.emplace_back();
        }
        parts.back() += c;
    }
    for (std::size_t i = 0; i < parts.size(); i += 2) {
        parts[i] = parts[i].toCaseFolded();
    }
    return parts;
}

// Extracts Unicode digit values with leading zeros stripped for arbitrary-length comparison.
std::vector<int> digit_values(const QString& digits) {
    std::vector<int> values;
    for (const QChar c : digits) {
        if (!values.empty() || c.digitValue() != 0) {
            values.push_back(c.digitValue());
        }
    }
    return values;
}

// Natural-order comparator over `natural_parts()` output.
bool natural_less(const std::vector<QString>& a, const std::vector<QString>& b) {
    for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
        if (i % 2 == 0) {
            if (const int order = QString::compare(a[i], b[i]); order != 0) {
                return order < 0;
            }
            continue;
        }
        const std::vector<int> x = digit_values(a[i]);
        const std::vector<int> y = digit_values(b[i]);
        if (x.size() != y.size()) {
            return x.size() < y.size();
        }
        if (x != y) {
            return x < y;
        }
    }
    return a.size() < b.size();
}

// Per-column sort key variant (all rows in a given column use the same alternative).
using SortKey = std::variant<std::vector<QString>, std::tuple<long long, double, double>, long long, int, QString,
                             double>;

bool sort_less(const SortKey& a, const SortKey& b) {
    if (const auto* x = std::get_if<std::vector<QString>>(&a)) {
        return natural_less(*x, std::get<std::vector<QString>>(b));
    }
    if (const auto* x = std::get_if<QString>(&a)) {
        return QString::compare(*x, std::get<QString>(b)) < 0;
    }
    return a < b;
}

// Applies CellForeground to an item, preserving the exact QColor vs. QBrush
// role representation expected by theme::recolour() and Qt item views.
void write_foreground(QTableWidgetItem& item, const CellForeground& foreground) {
    switch (foreground.write) {
    case CellForeground::Write::keep:
        break;
    case CellForeground::Write::clear:
        theme::foreground(&item, std::nullopt);
        break;
    case CellForeground::Write::colour:
        theme::foreground(&item, foreground.colour);
        break;
    case CellForeground::Write::brush:
        item.setForeground(foreground.colour);
        break;
    }
}

// Prepends U+26A0 for screen readers when a cell displays our drawn warning_icon().
QString warned_text(const QString& text) { return QString::fromUtf8("\xE2\x9A\xA0 ") + text; }

void apply(QTableWidgetItem& item, const MetricCellLook& look) {
    // Clearing CheckStateRole with an invalid QVariant removes Qt's checkbox.
    switch (look.kind) {
    case MetricCellLook::Kind::score: {
        item.setFlags(Qt::ItemIsEnabled | Qt::ItemIsSelectable);
        item.setData(Qt::CheckStateRole, QVariant());
        item.setText(look.text);
        item.setData(score_role, look.score ? QVariant(*look.score) : QVariant());
        item.setToolTip(look.tooltip);
        QFont font;
        font.setBold(true);
        item.setFont(font);
        write_foreground(item, look.foreground);
        break;
    }
    case MetricCellLook::Kind::plane:
        item.setFlags(Qt::ItemIsEnabled | Qt::ItemIsSelectable);
        item.setData(Qt::CheckStateRole, QVariant());
        item.setText(look.text);
        item.setToolTip(look.tooltip);
        item.setData(score_role, QVariant());
        item.setFont(QFont());
        break;
    case MetricCellLook::Kind::unavailable:
        item.setFlags(Qt::ItemIsEnabled | Qt::ItemIsSelectable);
        item.setData(Qt::CheckStateRole, QVariant());
        item.setText(look.text);
        item.setToolTip(look.tooltip);
        write_foreground(item, look.foreground);
        item.setData(score_role, QVariant());
        item.setFont(QFont());
        break;
    case MetricCellLook::Kind::tick:
        item.setFlags(Qt::ItemIsUserCheckable | Qt::ItemIsEnabled | Qt::ItemIsSelectable);
        item.setCheckState(look.ticked ? Qt::Checked : Qt::Unchecked);
        item.setText(look.text);
        item.setToolTip(look.tooltip);
        write_foreground(item, look.foreground);
        item.setData(score_role, QVariant());
        item.setFont(QFont());
        break;
    }
}

void apply(QTableWidgetItem& item, const NameLook& look) {
    item.setText(look.text);
    item.setIcon(look.warns ? warning_icon() : QIcon());
    item.setData(Qt::AccessibleTextRole, look.warns ? warned_text(look.text) : QVariant());
    item.setToolTip(look.tooltip);
    write_foreground(item, look.foreground);
}

void apply(QTableWidgetItem& item, const BarsLook& look) {
    item.setText(look.text);
    item.setToolTip(look.tooltip);
    write_foreground(item, look.foreground);
}

void apply(QTableWidgetItem& item, const ScalingNote& note) {
    item.setText(note.tag);
    item.setToolTip(note.explanation);
    item.setIcon(note.warns ? warning_icon() : QIcon());
    item.setData(Qt::AccessibleTextRole, note.warns ? warned_text(note.tag) : QVariant());
}

void apply(QTableWidgetItem& item, const InfoLook& look) {
    if (look.text) {
        item.setText(*look.text);
    }
    if (look.tooltip) {
        item.setToolTip(*look.tooltip);
    }
    if (look.warns) {
        item.setIcon(*look.warns ? warning_icon() : QIcon());
        item.setData(Qt::AccessibleTextRole, *look.warns ? warned_text(item.text()) : QVariant());
    }
    write_foreground(item, look.foreground);
}

// Snapshot of width-affecting cell properties (text + icon presence; comparing
// QIcon directly is unreliable since warning_icon() may return fresh instances).
std::pair<QString, bool> fitted_content(const QTableWidgetItem& item) { return {item.text(), item.icon().isNull()}; }

}  // namespace

VideosTable::VideosTable(Window window) : window_(std::move(window)) {
    best_worst_timer_.setSingleShot(true);
    best_worst_timer_.setInterval(0);
    connect(&best_worst_timer_, &QTimer::timeout, this, [this] { apply_best_worst(); });
}

VideosTable::~VideosTable() {
    // Detach callbacks on `marks_` since `table_` outlives VideosTable.
    if (marks_ != nullptr) {
        marks_->tooltip = nullptr;
        marks_->off = nullptr;
    }
}

// --------------------------------------------------------------- Construction

void VideosTable::build(const QMap<int, bool>& header_ticks, const std::function<void()>& show_columns) {
    std::vector<int> other_columns{col_remove, col_check, col_info, col_black_bars, col_scaling, col_bitrate};
    for (const MetricColumn& item : metric_columns()) {
        other_columns.push_back(item.column);
    }
    table_ = new FillColumnTable(0, column_count, col_path, other_columns);
    table_->installEventFilter(this);  // refits content columns on FontChange
    table_->setAccessibleName(app::tr("Test videos"));
    table_->keep_a_row_selected();  // keep Options panel populated
    build_header(header_ticks);
    build_marks();
    // Pre-wrap header tooltips since WrapLongToolTips only handles item views, not headers.
    for (const MetricColumn& item : metric_columns()) {
        table_->horizontalHeaderItem(item.column)->setToolTip(wrapped_tool_tip(metric_tip(item.key)));
    }
    // Black-bars column stays hidden; crop controls live in the row Options panel.
    table_->setColumnHidden(col_black_bars, true);
    header_->setContextMenuPolicy(Qt::CustomContextMenu);
    connect(header_, &QWidget::customContextMenuRequested, this,
            [this](const QPoint& position) { emit header_menu_requested(header_->mapToGlobal(position)); });
    show_columns();

    // Preserve best/worst cell highlights on selected rows.
    table_->setItemDelegate(new MarkedCellDelegate(table_));
    table_->setSelectionBehavior(QAbstractItemView::SelectRows);
    table_->setSelectionMode(QAbstractItemView::ExtendedSelection);
    make_read_only(table_);
    table_->setContextMenuPolicy(Qt::CustomContextMenu);
    connect(table_, &QWidget::customContextMenuRequested, this,
            [this](const QPoint& position) { emit menu_requested(position); });
    connect(table_, &QTableWidget::itemSelectionChanged, this, [this] { emit selection_changed(); });
    connect(table_, &QTableWidget::itemChanged, this, [this](QTableWidgetItem* item) { on_item_changed(item); });
    // Enable external file drops, internal row drag-reordering, and header sorting.
    table_->setDragEnabled(true);
    table_->setDragDropMode(QAbstractItemView::DragDrop);
    table_->setDropIndicatorShown(false);
    connect(table_, &FillColumnTable::filesDropped, this, [this](const QStringList& paths) { emit files_dropped(paths); });
    connect(table_, &FillColumnTable::rowsMoved, this,
            [this](const QList<int>& rows, int target) { emit rows_dragged(rows, target); });
    quick_clicks_count(header_);  // treat rapid header double-clicks as sort clicks
    connect(header_, &QHeaderView::sectionClicked, this, [this](int column) { emit heading_clicked(column); });

    // All columns are user-resizable; File name also expands to fill spare width.
    header_->setSectionResizeMode(QHeaderView::Interactive);
    // Left-align File name and Media info headers to match their cell content.
    for (const int column : {static_cast<int>(col_path), static_cast<int>(col_info)}) {
        if (QTableWidgetItem* item = table_->horizontalHeaderItem(column)) {
            item->setTextAlignment(Qt::AlignLeft | Qt::AlignVCenter);
        }
    }
    header_->setStretchLastSection(false);
    table_->setHorizontalScrollBarPolicy(Qt::ScrollBarAsNeeded);
    fit_to_headings();
    // Pin remove icon, run checkbox, and File name while metric columns scroll horizontally.
    table_->freeze_leading_columns(3);
    // Connect after freeze_leading_columns() so the frozen view updates first on row removal.
    connect(table_->model(), &QAbstractItemModel::rowsRemoved, this, [this] { schedule_best_worst(); });
}

void VideosTable::build_header(const QMap<int, bool>& header_ticks) {
    header_ = new CheckableHeaderView(header_ticks, table_);
    table_->setHorizontalHeader(header_);
    lay_out_metric_columns();
    // Allow dragging metric columns to reorder them (frozen leading columns stay fixed).
    header_->setSectionsMovable(true);
    connect(header_, &QHeaderView::sectionMoved, this, [this](int column) { on_column_moved(column); });
    connect(&metric_order_signal(), &MetricOrderSignal::changed, this, [this] { lay_out_metric_columns(); });
    connect(header_, &CheckableHeaderView::sectionToggled, this,
            [this](int column, bool checked) { emit header_tick_toggled(column, checked); });
    // Wrap long centered headers onto two lines using bold metrics to keep columns compact.
    QFont heading_font = header_->font();
    heading_font.setBold(true);
    const QFontMetrics heading_metrics(heading_font);
    const auto two_lines = [&heading_metrics](const QString& text) { return two_line_heading(text, heading_metrics); };
    QStringList headings(column_count);  // col_remove and col_check have empty headers
    headings[col_path] = app::tr("File name");
    headings[col_info] = app::tr("Media info");
    headings[col_black_bars] = two_lines(app::tr("Black bars"));
    headings[col_scaling] = app::tr("Scaling");
    headings[col_bitrate] = two_lines(app::tr("Approx. bitrate"));
    for (const MetricColumn& item : metric_columns()) {
        headings[item.column] = two_lines(qt_text(metric_definition(item.key).table_header));
    }
    table_->setHorizontalHeaderLabels(headings);
}

void VideosTable::build_marks() {
    // Configure the leading remove-icon column (frozen with checkbox and File name).
    marks_ = new RemoveMarkDelegate(table_);
    marks_->tooltip = [this](const QModelIndex& index) {
        const QTableWidgetItem* name = table_->item(index.row(), col_path);
        return window_.removal_locked()
                   ? app::tr("Locked while metrics are calculated.")
                   : app::tr("Remove {name} from the list", {{"name", name != nullptr ? name->text() : QString()}});
    };
    marks_->off = [this](const QModelIndex&) { return window_.removal_locked(); };
    table_->setItemDelegateForColumn(col_remove, marks_);
    table_->unselecting_columns = {col_remove};  // clicking remove should not change selection
    RemoveMarkDelegate::track_hover(table_);
    connect(table_, &QAbstractItemView::clicked, this, [this](const QModelIndex& index) {
        if (index.row() >= static_cast<int>(window_.rows.size())) {
            return;
        }
        if (index.column() == col_remove && !window_.removal_locked()) {
            emit remove_clicked(index.row());
        }
    });
}

void VideosTable::fit_to_headings() {
    // Size every column (including hidden ones, whose Qt sizeHint is 0) to at
    // least its heading width so unhiding metrics later does not clip labels.
    std::map<int, int> starting_widths{
        {col_remove, 26}, {col_check, 28}, {col_info, 150}, {col_black_bars, 78}, {col_scaling, 90}, {col_bitrate, 65},
    };
    for (const MetricColumn& item : metric_columns()) {
        starting_widths[item.column] = 78;
    }
    for (const auto& [column, width] : starting_widths) {
        table_->setColumnWidth(column, std::max(width, header_->content_size(column).width()));
    }
    // Fix minimum header height across all columns (including hidden ones) so
    // unhiding a two-line header does not resize the header bar mid-session.
    int height = 0;
    for (int column = 0; column < table_->columnCount(); ++column) {
        height = std::max(height, header_->content_size(column).height());
    }
    header_->setMinimumHeight(height);
}

void VideosTable::lay_out_metric_columns() {
    laying_out_columns_ = true;
    int visual = 0;
    const auto place = [this, &visual](int column) {
        if (header_->visualIndex(column) != visual) {
            header_->moveSection(header_->visualIndex(column), visual);
        }
        ++visual;
    };
    for (const int column : {col_remove, col_check, col_path, col_info, col_black_bars, col_scaling,
                             col_bitrate}) {
        place(column);
    }
    for (const MetricColumn& item : metric_columns()) {
        place(item.column);
    }
    laying_out_columns_ = false;
}

void VideosTable::on_column_moved(int column) {
    if (laying_out_columns_) {
        return;
    }
    const MetricColumn* moved = metric_column_of(column);
    if (moved == nullptr || metric_definition(moved->key).is_plane()) {
        lay_out_metric_columns();  // snap non-metric or plane columns back
        return;
    }
    // Collect primary metrics in their new visual order.
    std::vector<std::pair<int, std::string>> placed;
    for (const MetricColumn& item : metric_columns()) {
        if (!metric_definition(item.key).is_plane()) {
            placed.emplace_back(header_->visualIndex(item.column), item.key);
        }
    }
    std::sort(placed.begin(), placed.end());
    std::vector<std::string> order;
    for (auto& [visual, key] : placed) {
        order.push_back(std::move(key));
    }
    emit metric_moved(order);
    lay_out_metric_columns();  // restore fixed columns and group planes after parent metrics
}

void VideosTable::on_item_changed(QTableWidgetItem* item) {
    // Filter itemChanged down to actual user clicks on per-row metric checkboxes.
    if (syncing_) {
        return;
    }
    const int column = item->column();
    if (metric_column_of(column) == nullptr) {
        return;
    }
    const int row = item->row();
    if (row >= static_cast<int>(window_.rows.size())) {
        return;  // row is still being appended
    }
    if (!(item->flags() & Qt::ItemIsUserCheckable)) {
        return;  // score or progress cell, not a checkbox
    }
    const bool ticked = item->checkState() == Qt::Checked;
    if (ticked == row_metric_enabled(*window_.rows[static_cast<std::size_t>(row)], column)) {
        // Ignore non-checkbox edits (text, color, font) that also trigger itemChanged.
        return;
    }
    emit metric_ticked(row, column, ticked);
}

// --------------------------------------------------------- Row list mutations

int VideosTable::append(std::shared_ptr<RowData> row_data) {
    const int row = table_->rowCount();
    table_->insertRow(row);

    auto* check_item = new QTableWidgetItem;
    check_item->setFlags(Qt::ItemIsUserCheckable | Qt::ItemIsEnabled | Qt::ItemIsSelectable);
    check_item->setCheckState(Qt::Checked);
    table_->setItem(row, col_check, check_item);
    // Screen-reader item backed by RemoveMarkDelegate::tooltip.
    table_->setItem(row, col_remove, marks_->new_item());

    auto* path_item = new QTableWidgetItem(name_of(row_data->path));
    path_item->setToolTip(text_of(row_data->path));  // full path on hover
    table_->setItem(row, col_path, path_item);
    table_->setItem(row, col_info, new QTableWidgetItem(app::tr("Probing...")));
    auto* bars_item = new QTableWidgetItem;
    bars_item->setTextAlignment(Qt::AlignCenter);
    table_->setItem(row, col_black_bars, bars_item);
    table_->setItem(row, col_scaling, new QTableWidgetItem(QString()));
    table_->setItem(row, col_bitrate, new QTableWidgetItem(QString()));
    window_.rows.append(std::move(row_data));
    emit list_changed(ListChange::added);
    return row;
}

void VideosTable::remove_rows(const std::set<int, std::greater<>>& rows) {
    for (const int row : rows) {
        table_->removeRow(row);
        window_.rows.remove(static_cast<std::size_t>(row));
    }
    if (!rows.empty()) {
        emit list_changed(ListChange::removed);
    }
}

void VideosTable::clear() {
    if (window_.rows.empty()) {
        return;
    }
    table_->setRowCount(0);
    window_.rows.clear();
    emit list_changed(ListChange::removed);
}

bool VideosTable::reorder(const std::vector<int>& order) {
    // Permute RowsModel and QTableWidget items together while preserving
    // selection and current row by RowData identity.
    RowsModel& rows = window_.rows;
    std::set<const RowData*> selected;
    for (const QModelIndex& index : table_->selectionModel()->selectedRows()) {
        selected.insert(rows[static_cast<std::size_t>(index.row())].get());
    }
    const QModelIndex current = table_->currentIndex();
    const RowData* current_row = current.isValid() ? rows[static_cast<std::size_t>(current.row())].get() : nullptr;
    if (!rows.reorder(order)) {
        return false;  // invalid or no-op permutation
    }
    const int columns = table_->columnCount();
    table_->blockSignals(true);
    table_->selectionModel()->blockSignals(true);
    syncing_ = true;
    std::vector<std::vector<QTableWidgetItem*>> cells(order.size());
    for (int row = 0; row < static_cast<int>(order.size()); ++row) {
        for (int column = 0; column < columns; ++column) {
            cells[static_cast<std::size_t>(row)].push_back(table_->takeItem(row, column));
        }
    }
    for (int position = 0; position < static_cast<int>(order.size()); ++position) {
        const int old = order[static_cast<std::size_t>(position)];
        for (int column = 0; column < columns; ++column) {
            if (QTableWidgetItem* item = cells[static_cast<std::size_t>(old)][static_cast<std::size_t>(column)]) {
                table_->setItem(position, column, item);
            }
        }
    }
    table_->clearSelection();
    QItemSelection selection;
    for (int row = 0; row < static_cast<int>(rows.size()); ++row) {
        if (selected.contains(rows[static_cast<std::size_t>(row)].get())) {
            selection.select(table_->model()->index(row, 0), table_->model()->index(row, columns - 1));
        }
    }
    table_->selectionModel()->select(selection, QItemSelectionModel::Select);
    if (current_row != nullptr) {
        const auto found = std::find_if(rows.begin(), rows.end(),
                                        [current_row](const auto& row) { return row.get() == current_row; });
        table_->selectionModel()->setCurrentIndex(
            table_->model()->index(static_cast<int>(found - rows.begin()), current.column()),
            QItemSelectionModel::NoUpdate);
    }
    syncing_ = false;
    table_->selectionModel()->blockSignals(false);
    table_->blockSignals(false);
    table_->viewport()->update();
    emit list_changed(ListChange::reordered);
    return true;
}

bool VideosTable::move_rows(const QList<int>& rows, int target) {
    const std::set<int> moved(rows.begin(), rows.end());
    std::vector<int> rest;
    for (int row = 0; row < static_cast<int>(window_.rows.size()); ++row) {
        if (!moved.contains(row)) {
            rest.push_back(row);
        }
    }
    const int at =
        target - static_cast<int>(std::count_if(rows.begin(), rows.end(), [target](int row) { return row < target; }));
    std::vector<int> order(rest.begin(), rest.begin() + at);
    vml::append(order, moved);
    order.insert(order.end(), rest.begin() + at, rest.end());
    std::vector<int> identity(order.size());
    std::iota(identity.begin(), identity.end(), 0);
    if (order != identity) {
        clear_sort();
    }
    return reorder(order);
}

bool VideosTable::sort_by(int column) {
    const Qt::SortOrder order = column == sort_column_ && sort_order_ == Qt::AscendingOrder ? Qt::DescendingOrder
                                                                                              : Qt::AscendingOrder;
    const auto* metric = metric_column_of(column);
    std::vector<std::optional<SortKey>> keys;
    for (int row = 0; row < static_cast<int>(window_.rows.size()); ++row) {
        const RowData& row_data = *window_.rows[static_cast<std::size_t>(row)];
        const std::optional<VideoInfo>& info = row_data.video_info;
        std::optional<SortKey> key;
        if (column == col_path) {
            key = natural_parts(name_of(row_data.path));
        } else if (column == col_info) {
            if (info) {
                key = std::tuple{static_cast<long long>(info->width) * info->height, info->fps, info->duration};
            }
        } else if (column == col_bitrate) {
            if (info && info->bit_rate != 0) {
                key = info->bit_rate;
            }
        } else if (column == col_check) {
            key = checked(row) ? 0 : 1;
        } else if (column == col_scaling) {
            if (const std::optional<QString> scaling = text(row, col_scaling); scaling && !scaling->isEmpty()) {
                key = scaling->toCaseFolded();
            }
        } else if (metric && row_data.completed_run) {
            // Skip NaN scores so strict weak ordering holds.
            if (const auto score = row_data.completed_run->result.metric_results.summary(metric->key).score;
                score && !std::isnan(*score)) {
                key = *score;
            }
        }
        keys.push_back(std::move(key));
    }
    std::vector<int> present;
    std::vector<int> missing;
    for (int row = 0; row < static_cast<int>(keys.size()); ++row) {
        (keys[static_cast<std::size_t>(row)] ? present : missing).push_back(row);
    }
    if (present.empty()) {
        return false;  // no row has a sortable value in this column
    }
    std::stable_sort(present.begin(), present.end(), [&keys, order](int a, int b) {
        const SortKey& x = *keys[static_cast<std::size_t>(a)];
        const SortKey& y = *keys[static_cast<std::size_t>(b)];
        return order == Qt::DescendingOrder ? sort_less(y, x) : sort_less(x, y);
    });
    sort_column_ = column;
    sort_order_ = order;
    header_->setSortIndicator(column, order);
    header_->setSortIndicatorShown(true);
    vml::append(present, missing);
    return reorder(present);
}

void VideosTable::clear_sort() {
    if (!sort_column_) {
        return;
    }
    sort_column_.reset();
    header_->setSortIndicatorShown(false);
}

// -------------------------------------------------------------- Cell updates

void VideosTable::show_metric_cells(int row, const std::function<MetricCellLook(const MetricColumn&)>& look_of) {
    // Suppress on_item_changed() so programmatic updates are not treated as clicks.
    syncing_ = true;
    for (const MetricColumn& metric : metric_columns()) {
        // MainWindow refreshes every row when a metric or its YUV planes become visible.
        if (table_->isColumnHidden(metric.column)) continue;
        const MetricCellLook look = look_of(metric);
        if (QTableWidgetItem* item = table_->item(row, metric.column)) {
            apply(*item, look);
        } else {
            // Populate before insertion so Qt sees a single change for the new cell.
            auto* cell = new QTableWidgetItem;
            cell->setTextAlignment(Qt::AlignCenter);
            cell->setBackground(QColor(0, 0, 0, 0));
            apply(*cell, look);
            table_->setItem(row, metric.column, cell);
        }
    }
    syncing_ = false;
}

void VideosTable::show_name(int row, const NameLook& look) {
    if (QTableWidgetItem* item = table_->item(row, col_path)) {
        apply(*item, look);
    }
}

void VideosTable::show_bars(int row, const BarsLook& look) {
    if (QTableWidgetItem* item = table_->item(row, col_black_bars)) {
        apply(*item, look);
    }
}

void VideosTable::show_scaling(int row, const ScalingNote& note) {
    if (QTableWidgetItem* item = table_->item(row, col_scaling)) {
        const std::pair<QString, bool> before = fitted_content(*item);
        apply(*item, note);
        fit_if_changed(col_scaling, before, *item);
    }
}

void VideosTable::show_info(int row, const InfoLook& look) {
    if (QTableWidgetItem* item = table_->item(row, col_info)) {
        const std::pair<QString, bool> before = fitted_content(*item);
        apply(*item, look);
        fit_if_changed(col_info, before, *item);
    }
}

void VideosTable::show_bitrate(int row, const QString& text, const std::optional<QString>& tooltip) {
    QTableWidgetItem* item = table_->item(row, col_bitrate);
    const std::pair<QString, bool> before = fitted_content(*item);
    item->setText(text);
    if (tooltip) {
        item->setToolTip(*tooltip);
    }
    fit_if_changed(col_bitrate, before, *item);
}

std::optional<QString> VideosTable::text(int row, int column) const {
    if (const QTableWidgetItem* item = table_->item(row, column)) {
        return item->text();
    }
    return std::nullopt;
}

// --------------------------------------------------------------- Checkboxes

std::vector<int> VideosTable::checked_rows() const {
    std::vector<int> rows;
    for (int row = 0; row < table_->rowCount(); ++row) {
        if (checked(row)) {
            rows.push_back(row);
        }
    }
    return rows;
}

bool VideosTable::checked(int row) const {
    const QTableWidgetItem* item = table_->item(row, col_check);
    return item != nullptr && item->checkState() == Qt::Checked;
}

void VideosTable::set_checked(int row, bool checked) {
    table_->item(row, col_check)->setCheckState(checked ? Qt::Checked : Qt::Unchecked);
}

bool VideosTable::header_ticked(int column) const { return header_->is_checked(column); }

void VideosTable::set_header_tick(int column, bool ticked) { header_->set_checked(column, ticked); }

// ---------------------------------------------------------------- Selection

std::set<int> VideosTable::selected_rows() const {
    std::set<int> rows;
    for (const QModelIndex& index : table_->selectionModel()->selectedIndexes()) {
        rows.insert(index.row());
    }
    return rows;
}

void VideosTable::select_if_none(int row) { table_->select_row_if_none_is(row); }

// ------------------------------------------------------- Columns and styling

void VideosTable::set_column_shown(int column, bool shown) {
    const bool hidden = !shown;
    if (table_->isColumnHidden(column) == hidden) return;
    table_->setColumnHidden(column, hidden);
    if (hidden && metric_column_of(column)) {
        // RowData keeps the scores and ticks. Drop the old highlights with the cells.
        for (int row = 0; row < table_->rowCount(); ++row) {
            delete table_->takeItem(row, column);
        }
    }
}

void VideosTable::fit_if_changed(int column, const std::pair<QString, bool>& before, const QTableWidgetItem& item) {
    if (fitted_content(item) != before) {
        fit_columns({column});
    }
}

void VideosTable::refit_content_columns() { fit_columns({col_info, col_scaling, col_bitrate}); }

bool VideosTable::eventFilter(QObject* watched, QEvent* event) {
    if (event->type() == QEvent::FontChange && watched == table_) {
        refit_content_columns();
    }
    return QObject::eventFilter(watched, event);
}

void VideosTable::fit_columns(std::initializer_list<int> columns) {
    // Coalesce resizeColumnToContents() onto one idle pass (avoiding O(N^2)
    // cell measurements when many rows update in a batch).
    if (columns_to_fit_.empty()) {
        QTimer::singleShot(0, this, [this] { fit_pending_columns(); });
    }
    columns_to_fit_.insert(columns.begin(), columns.end());
}

void VideosTable::fit_pending_columns() {
    const std::set<int> columns = std::exchange(columns_to_fit_, {});
    // Temporarily hide the sort indicator while measuring so Qt does not add
    // extra sort-arrow width to every resized column.
    const bool sorted_shown = header_->isSortIndicatorShown();
    header_->setSortIndicatorShown(false);
    for (const int column : columns) {
        table_->resizeColumnToContents(column);
    }
    header_->setSortIndicatorShown(sorted_shown);
}

void VideosTable::schedule_best_worst() { best_worst_timer_.start(); }

void VideosTable::apply_best_worst() {
    window_.before_best_worst();
    // Only compare scores carrying `score_role` (cross-backend "(CPU)"/"(GPU)"
    // cells omit it because they are on a different scale).
    const bool on = window_.highlighted();
    const QColor none(0, 0, 0, 0);
    // Suppress itemChanged while writing cell backgrounds.
    const bool syncing = std::exchange(syncing_, true);
    for (const MetricColumn& column : metric_columns()) {
        if (table_->isColumnHidden(column.column)) continue;
        std::vector<QTableWidgetItem*> items;
        std::vector<std::optional<double>> scores;
        for (int row = 0; row < table_->rowCount(); ++row) {
            if (QTableWidgetItem* item = table_->item(row, column.column)) {
                const QVariant score = item->data(score_role);
                items.push_back(item);
                scores.push_back(score.isValid() ? std::optional(score.toDouble()) : std::nullopt);
            }
        }
        const std::vector<ScoreMark> marks = on ? metric_definition(column.key).best_and_worst(scores)
                                                : std::vector<ScoreMark>(items.size(), ScoreMark::none);
        for (std::size_t index = 0; index < items.size(); ++index) {
            items[index]->setData(Qt::BackgroundRole, marks[index] == ScoreMark::best    ? theme::color("best")
                                                      : marks[index] == ScoreMark::worst ? theme::color("worst")
                                                                                         : none);
        }
    }
    syncing_ = syncing;
}

void VideosTable::recolour() {
    // Update custom-colored cells to their active-theme equivalents.
    for (int row = 0; row < table_->rowCount(); ++row) {
        for (int column = 0; column < table_->columnCount(); ++column) {
            if (QTableWidgetItem* item = table_->item(row, column)) {
                theme::recolour(item);
            }
        }
    }
}

void VideosTable::repaint_marks() {
    table_->viewport()->update();
    if (auto* frozen = table_->findChild<QAbstractItemView*>(QStringLiteral("frozenColumns"))) {
        frozen->viewport()->update();
    }
}

void VideosTable::set_locked(bool locked) {
    table_->drops_allowed = !locked;
    table_->setDragEnabled(!locked);
}

QRect VideosTable::cell_rect(int row, int column) const {
    return table_->visualRect(table_->model()->index(row, column));
}

}  // namespace vml::app
