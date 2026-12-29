#include "videos_table.h"

#include <QBrush>
#include <QEvent>
#include <QFont>
#include <QFontMetrics>
#include <QHeaderView>
#include <QIcon>
#include <QItemSelectionModel>
#include <QVariant>

#include <algorithm>
#include <cmath>
#include <map>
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

// Keep the same foreground type used by Qt's delegates and the active theme.
QVariant foreground_of(const CellForeground& foreground) {
    switch (foreground.write) {
    case CellForeground::Write::colour: return foreground.colour;
    case CellForeground::Write::brush: return QBrush(foreground.colour);
    default: return {};
    }
}

const VideoRowDisplay::Metric* metric_at(const VideoRowDisplay& row, int column) {
    if (column < col_psnr || column >= col_remove) return nullptr;
    const auto found = row.metrics.find(column);
    return found == row.metrics.end() ? nullptr : &found->second;
}

QVariant fixed_role(const VideoRowDisplay& row, int column, int role) {
    if (role == Qt::DisplayRole || role == Qt::EditRole || role == Qt::ToolTipRole) {
        const bool tip = role == Qt::ToolTipRole;
        switch (column) {
        case col_path: return tip ? row.name.tooltip : row.name.text;
        case col_info: return tip ? row.info.tooltip : row.info.text;
        case col_black_bars: return tip ? row.bars.tooltip : row.bars.text;
        case col_scaling: return tip ? row.scaling.explanation : row.scaling.tag;
        case col_bitrate: return tip ? row.bitrate_tip : row.bitrate;
        default: return {};
        }
    }
    if (role == Qt::CheckStateRole) {
        if (column == col_check) return row.checked ? Qt::Checked : Qt::Unchecked;
    } else if (role == Qt::TextAlignmentRole) {
        if (column == col_black_bars) return static_cast<int>(Qt::AlignCenter);
    } else if (role == Qt::ForegroundRole) {
        if (column == col_path) return foreground_of(row.name.foreground);
        if (column == col_info) return foreground_of(row.info.foreground);
        if (column == col_black_bars) return foreground_of(row.bars.foreground);
    } else if (role == Qt::DecorationRole || role == Qt::AccessibleTextRole) {
        const QString* text = nullptr;
        if (column == col_path && row.name.warns) text = &row.name.text;
        if (column == col_info && row.info.warns) text = &row.info.text;
        if (column == col_scaling && row.scaling.warns) text = &row.scaling.tag;
        if (text) {
            if (role == Qt::DecorationRole) {
                static const QIcon warning = warning_icon();  // engine draws in the current theme
                return warning;
            }
            return QString::fromUtf8("\xE2\x9A\xA0 ") + *text;
        }
    }
    return {};
}

}  // namespace

int VideosTable::rowCount(const QModelIndex& parent) const {
    return parent.isValid() ? 0 : static_cast<int>(window_.rows.size());
}

int VideosTable::columnCount(const QModelIndex& parent) const { return parent.isValid() ? 0 : column_count; }

QVariant VideosTable::headerData(int section, Qt::Orientation orientation, int role) const {
    if (orientation != Qt::Horizontal) return QAbstractTableModel::headerData(section, orientation, role);
    if (section < 0 || section >= headings_.size()) return {};
    if (role == Qt::DisplayRole) return headings_[section];
    if (role == Qt::ToolTipRole) return heading_tips_[section];
    if (role == Qt::TextAlignmentRole && (section == col_path || section == col_info))
        return static_cast<int>(Qt::AlignLeft | Qt::AlignVCenter);
    return {};
}

QVariant VideosTable::data(const QModelIndex& cell, int role) const {
    if (!cell.isValid() || cell.row() >= rowCount()) return {};
    const auto& row = window_.rows[static_cast<std::size_t>(cell.row())]->display;
    if (const auto* metric = metric_at(row, cell.column())) return metric_role(*metric, role);
    return cell_role(cell, row, role);
}

QVariant VideosTable::cell_role(const QModelIndex& cell, const VideoRowDisplay& row, int role) const {
    const int column = cell.column();
    if (column == col_remove && role == Qt::AccessibleTextRole && marks_ && marks_->tooltip)
        return marks_->tooltip(cell);
    return fixed_role(row, column, role);
}

QVariant VideosTable::metric_role(const VideoRowDisplay::Metric& metric, int role) const {
    const auto& look = metric.look;
    switch (role) {
    case Qt::DisplayRole:
    case Qt::EditRole: return look.text;
    case Qt::ToolTipRole: return look.tooltip;
    case Qt::TextAlignmentRole: return static_cast<int>(Qt::AlignCenter);
    case Qt::ForegroundRole: return foreground_of(look.foreground);
    case Qt::BackgroundRole:
        // Let the style paint its normal background without a transparent fill.
        if (metric.background.alpha()) return metric.background;
        break;
    case Qt::CheckStateRole:
        if (look.kind == MetricCellLook::Kind::tick) return look.ticked ? Qt::Checked : Qt::Unchecked;
        break;
    case Qt::FontRole:
        if (look.kind == MetricCellLook::Kind::score) return score_font_;
        break;
    case score_role:
        if (look.kind == MetricCellLook::Kind::score && look.score) return *look.score;
        break;
    }
    return {};
}

void VideosTable::multiData(const QModelIndex& cell, QModelRoleDataSpan roles) const {
    if (!cell.isValid() || cell.row() >= rowCount()) {
        for (auto& value : roles) value.clearData();
        return;
    }
    // The delegate reads several roles on every paint. Look up the score cell once.
    const auto& row = window_.rows[static_cast<std::size_t>(cell.row())]->display;
    if (const auto* metric = metric_at(row, cell.column())) {
        for (auto& value : roles) value.data() = metric_role(*metric, value.role());
    } else {
        for (auto& value : roles) value.data() = cell_role(cell, row, value.role());
    }
}

Qt::ItemFlags VideosTable::flags(const QModelIndex& cell) const {
    if (!cell.isValid() || cell.row() >= rowCount()) return Qt::NoItemFlags;
    auto result = Qt::ItemIsEnabled | Qt::ItemIsSelectable | Qt::ItemNeverHasChildren;
    const auto& row = window_.rows[static_cast<std::size_t>(cell.row())]->display;
    const auto* metric = metric_at(row, cell.column());
    if (cell.column() == col_check || (metric && metric->look.kind == MetricCellLook::Kind::tick))
        result |= Qt::ItemIsUserCheckable;
    if (cell.column() > col_check && cell.column() < col_psnr) result |= Qt::ItemIsDragEnabled;
    return result;
}

bool VideosTable::setData(const QModelIndex& cell, const QVariant& value, int role) {
    if (role != Qt::CheckStateRole || !(flags(cell) & Qt::ItemIsUserCheckable)) return false;
    const bool ticked = value.toInt() == Qt::Checked;
    if (cell.column() == col_check) {
        set_checked(cell.row(), ticked);
    } else {
        // The controller applies the click to selected rows, or rejects it during a run.
        const auto& row = *window_.rows[static_cast<std::size_t>(cell.row())];
        if (ticked != row_metric_enabled(row, cell.column())) emit metric_ticked(cell.row(), cell.column(), ticked);
    }
    return true;
}

VideosTable::VideosTable(Window window) : window_(std::move(window)) {
    score_font_.setBold(true);
    best_worst_timer_.setSingleShot(true);
    best_worst_timer_.setInterval(0);
    connect(&best_worst_timer_, &QTimer::timeout, this, [this] { apply_best_worst(); });
}

VideosTable::~VideosTable() {
    if (table_) table_->removeEventFilter(this);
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
    table_ = new FillColumnTable(*this, col_path, std::move(other_columns));
    connect(table_, &QObject::destroyed, this, [this] {
        table_ = nullptr;
        marks_ = nullptr;
        best_worst_timer_.stop();
    });
    table_->installEventFilter(this);  // refits content columns on FontChange
    table_->setAccessibleName(app::tr("Test videos"));
    table_->keep_a_row_selected();  // keep Options panel populated
    build_header(header_ticks);
    build_marks();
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
    connect(table_->selectionModel(), &QItemSelectionModel::selectionChanged, this, [this] { emit selection_changed(); });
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
    connect(&metric_order_signal(), &MetricOrderSignal::changed, this, [this] {
        if (table_) lay_out_metric_columns();
    });
    connect(header_, &CheckableHeaderView::sectionToggled, this,
            [this](int column, bool checked) { emit header_tick_toggled(column, checked); });
    // Wrap long centered headers onto two lines using bold metrics to keep columns compact.
    QFont heading_font = header_->font();
    heading_font.setBold(true);
    const QFontMetrics heading_metrics(heading_font);
    const auto two_lines = [&heading_metrics](const QString& text) { return two_line_heading(text, heading_metrics); };
    heading_tips_ = QStringList(column_count);
    headings_ = QStringList(column_count);  // col_remove and col_check have empty headers
    headings_[col_path] = app::tr("File name");
    headings_[col_info] = app::tr("Media info");
    headings_[col_black_bars] = two_lines(app::tr("Black bars"));
    headings_[col_scaling] = app::tr("Scaling");
    headings_[col_bitrate] = two_lines(app::tr("Approx. bitrate"));
    for (const MetricColumn& item : metric_columns()) {
        headings_[item.column] = two_lines(qt_text(metric_definition(item.key).table_header));
        heading_tips_[item.column] = wrapped_tool_tip(metric_tip(item.key));
    }
    emit headerDataChanged(Qt::Horizontal, 0, column_count - 1);
}

void VideosTable::build_marks() {
    // Configure the leading remove-icon column (frozen with checkbox and File name).
    marks_ = new RemoveMarkDelegate(table_);
    marks_->tooltip = [this](const QModelIndex& index) {
        const auto name = text(index.row(), col_path);
        return window_.removal_locked()
                   ? app::tr("Locked while metrics are calculated.")
                   : app::tr("Remove {name} from the list", {{"name", name.value_or(QString{})}});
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
    for (int column = 0; column < columnCount(); ++column) {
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

// --------------------------------------------------------- Row list mutations

int VideosTable::append(std::shared_ptr<RowData> row_data) {
    const int row = rowCount();
    auto& display = row_data->display;
    display = {};
    display.name.text = name_of(row_data->path);
    display.name.tooltip = text_of(row_data->path);
    display.info.text = app::tr("Probing...");
    beginInsertRows({}, row, row);
    window_.rows.append(std::move(row_data));
    endInsertRows();
    emit list_changed(ListChange::added);
    return row;
}

void VideosTable::remove_rows(const std::set<int, std::greater<>>& rows) {
    for (const int row : rows) {
        beginRemoveRows({}, row, row);
        window_.rows.remove(static_cast<std::size_t>(row));
        endRemoveRows();
    }
    if (!rows.empty()) emit list_changed(ListChange::removed);
}

void VideosTable::clear() {
    if (window_.rows.empty()) return;
    beginRemoveRows({}, 0, rowCount() - 1);
    window_.rows.clear();
    endRemoveRows();
    emit list_changed(ListChange::removed);
}

bool VideosTable::reorder(const std::vector<int>& order) {
    QModelIndexList old_indexes, new_indexes;
    const bool moved = window_.rows.reorder(order, [&](std::span<const int> destinations) {
        emit layoutAboutToBeChanged({}, QAbstractItemModel::VerticalSortHint);
        // Include the indexes Qt just created for selection and the current cell.
        old_indexes = persistentIndexList();
        new_indexes.reserve(old_indexes.size());
        for (const auto& old : old_indexes) {
            new_indexes.push_back(index(destinations[static_cast<std::size_t>(old.row())], old.column()));
        }
    });
    if (!moved) return false;
    changePersistentIndexList(old_indexes, new_indexes);
    emit layoutChanged({}, QAbstractItemModel::VerticalSortHint);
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
    if (!std::ranges::is_sorted(order)) clear_sort();  // Only the identity permutation is sorted.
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

void VideosTable::changed(int row, int column) {
    const auto cell = index(row, column);
    emit dataChanged(cell, cell);
}

template <typename Look>
static void update_look(Look& current, Look next) {
    if (next.foreground.write == CellForeground::Write::keep) next.foreground = current.foreground;
    current = std::move(next);
}

void VideosTable::show_metric_cells(int row, const std::function<MetricCellLook(const MetricColumn&)>& look_of) {
    auto& cells = window_.rows[static_cast<std::size_t>(row)]->display.metrics;
    int first = column_count;
    int last = -1;
    for (const MetricColumn& metric : metric_columns()) {
        // MainWindow refreshes every row when a metric or its YUV planes become visible.
        if (table_->isColumnHidden(metric.column)) continue;
        update_look(cells[metric.column].look, look_of(metric));
        first = std::min(first, metric.column);
        last = std::max(last, metric.column);
    }
    if (first <= last) emit dataChanged(index(row, first), index(row, last));
}

void VideosTable::show_name(int row, const NameLook& look) {
    update_look(window_.rows[static_cast<std::size_t>(row)]->display.name, look);
    changed(row, col_path);
}

void VideosTable::show_bars(int row, const BarsLook& look) {
    update_look(window_.rows[static_cast<std::size_t>(row)]->display.bars, look);
    changed(row, col_black_bars);
}

void VideosTable::show_scaling(int row, const ScalingNote& note) {
    auto& current = window_.rows[static_cast<std::size_t>(row)]->display.scaling;
    if (current.tag != note.tag || current.warns != note.warns) fit_columns({col_scaling});
    current = note;
    changed(row, col_scaling);
}

void VideosTable::show_info(int row, const InfoLook& look) {
    auto& info = window_.rows[static_cast<std::size_t>(row)]->display.info;
    if ((look.text && *look.text != info.text) || (look.warns && *look.warns != info.warns)) fit_columns({col_info});
    if (look.text) info.text = *look.text;
    if (look.tooltip) info.tooltip = *look.tooltip;
    if (look.warns) info.warns = *look.warns;
    if (look.foreground.write != CellForeground::Write::keep) info.foreground = look.foreground;
    changed(row, col_info);
}

void VideosTable::show_bitrate(int row, const QString& text, const std::optional<QString>& tooltip) {
    auto& display = window_.rows[static_cast<std::size_t>(row)]->display;
    if (display.bitrate != text) fit_columns({col_bitrate});
    display.bitrate = text;
    if (tooltip) display.bitrate_tip = *tooltip;
    changed(row, col_bitrate);
}

std::optional<QString> VideosTable::text(int row, int column) const {
    const QVariant value = data(index(row, column));
    if (value.isValid()) return value.toString();
    return std::nullopt;
}

// --------------------------------------------------------------- Checkboxes

std::vector<int> VideosTable::checked_rows() const {
    std::vector<int> rows;
    for (int row = 0; row < rowCount(); ++row) {
        if (checked(row)) rows.push_back(row);
    }
    return rows;
}

bool VideosTable::checked(int row) const {
    return row >= 0 && row < rowCount() && window_.rows[static_cast<std::size_t>(row)]->display.checked;
}

void VideosTable::set_checked(int row, bool checked) {
    auto& current = window_.rows[static_cast<std::size_t>(row)]->display.checked;
    if (current == checked) return;
    current = checked;
    const auto cell = index(row, col_check);
    emit dataChanged(cell, cell, {Qt::CheckStateRole});
}

bool VideosTable::header_ticked(int column) const { return header_->is_checked(column); }

void VideosTable::set_header_tick(int column, bool ticked) { header_->set_checked(column, ticked); }

// ---------------------------------------------------------------- Selection

std::set<int> VideosTable::selected_rows() const { return table_->selected_rows(); }

void VideosTable::select_if_none(int row) { table_->select_row_if_none_is(row); }

// ------------------------------------------------------- Columns and styling

void VideosTable::set_column_shown(int column, bool shown) {
    const bool hidden = !shown;
    if (table_->isColumnHidden(column) == hidden) return;
    table_->setColumnHidden(column, hidden);
    if (hidden && metric_column_of(column)) {
        // RowData keeps the scores and ticks. Drop the old highlights with the cells.
        for (const auto& row : window_.rows) row->display.metrics.erase(column);
        if (rowCount()) emit dataChanged(index(0, column), index(rowCount() - 1, column));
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
    if (!table_) return;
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
    std::vector<VideoRowDisplay::Metric*> cells;
    std::vector<std::optional<double>> scores;
    for (const MetricColumn& column : metric_columns()) {
        if (table_->isColumnHidden(column.column)) continue;
        cells.clear();
        scores.clear();
        for (const auto& row : window_.rows) {
            auto& metrics = row->display.metrics;
            const auto found = metrics.find(column.column);
            auto* cell = found == metrics.end() ? nullptr : &found->second;
            cells.push_back(cell);
            if (on) {
                scores.push_back(cell && cell->look.kind == MetricCellLook::Kind::score ? cell->look.score
                                                                                        : std::nullopt);
            }
        }
        if (cells.empty()) continue;
        const auto marks = on ? metric_definition(column.key).best_and_worst(scores) : std::vector<ScoreMark>{};
        int first = rowCount();
        int last = -1;
        for (std::size_t i = 0; i < cells.size(); ++i) {
            if (!cells[i]) continue;
            const QColor colour = on && marks[i] == ScoreMark::best    ? theme::color("best")
                                : on && marks[i] == ScoreMark::worst   ? theme::color("worst")
                                                                       : none;
            if (cells[i]->background == colour) continue;
            cells[i]->background = colour;
            first = std::min(first, static_cast<int>(i));
            last = static_cast<int>(i);
        }
        if (first <= last) {
            emit dataChanged(index(first, column.column), index(last, column.column), {Qt::BackgroundRole});
        }
    }
}

void VideosTable::recolour() {
    const auto update = [](CellForeground& foreground) {
        if (foreground.write != CellForeground::Write::colour && foreground.write != CellForeground::Write::brush) return;
        if (const auto colour = theme::recoloured(foreground.colour)) {
            foreground = {CellForeground::Write::colour, *colour};
        }
    };
    for (const auto& row : window_.rows) {
        auto& display = row->display;
        update(display.name.foreground);
        update(display.info.foreground);
        update(display.bars.foreground);
        for (auto& [column, cell] : display.metrics) update(cell.look.foreground);
    }
    if (rowCount()) emit dataChanged(index(0, 0), index(rowCount() - 1, column_count - 1), {Qt::ForegroundRole});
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
