#include "statistics_table.h"

#include <QFont>
#include <QHeaderView>
#include <QItemSelectionModel>
#include <QScrollBar>
#include <QStringList>
#include <QTableWidgetItem>

#include <set>

#include "export_image.h"
#include "formatting.h"
#include "i18n.h"
#include "theme.h"
#include "vml/metric_presentation.h"
#include "window_helpers.h"

namespace vml::app {

namespace {

// Default visible rows for the table's preferred height (user can drag the splitter taller).
constexpr int visible_rows = 4;
constexpr int minimum_visible_rows = 2;

// Physical column index of the first metric column (column 0 is the series name).
constexpr int first_metric_column = 1;

// Right-aligned monospace numeric cell so decimal digits align; bold for the selected metric.
QTableWidgetItem* number_item(const QString& text, bool bold) {
    auto* item = new QTableWidgetItem(text);
    item->setTextAlignment(Qt::AlignRight | Qt::AlignVCenter);
    QFont font(QString::fromLatin1(number_font_family), QFont().pointSize());
    if (bold) {
        font.setBold(true);
    }
    item->setFont(font);
    return item;
}

QString click_text(const MetricDefinition& metric) {
    return app::tr("Click this column to show detailed {label} statistics.", {{"label", qt_text(metric.label)}});
}

QTableWidgetItem* figure_item(const MetricDefinition& metric, const StatisticsTable::Figure& figure, bool selected) {
    QTableWidgetItem* item = number_item(qt_text(metric.format_value(figure.value)), selected);
    QString tooltip;
    if (figure.whole_video_only) {
        tooltip = app::tr("{label} scores whole videos only: it has no score for part of one.",
                          {{"label", qt_text(metric.label)}});
    } else if (figure.identical > 0) {
        tooltip = infinite_frames_text(metric, figure.identical, figure.frames);
    }
    if (!selected) {
        // Append click-to-select prompt after any metric-specific tooltip note.
        tooltip = tooltip.isEmpty() ? click_text(metric) : tooltip + "\n" + click_text(metric);
    }
    item->setToolTip(tooltip);
    item->setBackground(selected ? theme::selected_column() : theme::color("mean_tint"));
    return item;
}

}  // namespace

// RAII guard that suppresses itemChanged and defers ResizeToContents until table fill finishes.
class StatisticsTable::Filling {
public:
    explicit Filling(StatisticsTable& table) : table_(table) {
        table_.filling_ = true;
        table_.horizontalHeader()->setSectionResizeMode(QHeaderView::Fixed);
    }
    ~Filling() {
        table_.horizontalHeader()->setSectionResizeMode(QHeaderView::ResizeToContents);
        table_.filling_ = false;
    }
    Filling(const Filling&) = delete;
    Filling& operator=(const Filling&) = delete;

private:
    StatisticsTable& table_;
};

StatisticsTable::StatisticsTable(QWidget* parent) : QTableWidget(parent) {
    // Let Tab move focus out of the table while arrow keys navigate cells.
    setTabKeyNavigation(false);
    auto* swatches = new ColorSwatchDelegate(this);
    connect(swatches, &ColorSwatchDelegate::clicked, this, [this](int row) {
        if (const std::optional<int> line = line_at(row)) {
            emit look_clicked(*line);
        }
    });
    setItemDelegateForColumn(0, swatches);
    remove_marks_ = new RemoveMarkDelegate(this);
    // Rows backed by the Videos tab have empty remove cells and render no ✕ mark.
    remove_marks_->absent = [](const QModelIndex& index) { return index.data().toString().isEmpty(); };
    RemoveMarkDelegate::track_hover(this);
    setEditTriggers(QAbstractItemView::NoEditTriggers);
    connect(this, &QTableWidget::itemChanged, this, [this](QTableWidgetItem* item) {
        // Toggle series visibility when the column-0 checkbox changes.
        if (filling_ || item->column() != 0) {
            return;
        }
        if (const QVariant line = item->data(Qt::UserRole); line.isValid()) {
            emit line_ticked(line.toInt(), item->checkState() == Qt::Checked);
        }
    });
    connect(this, &QTableWidget::cellClicked, this, &StatisticsTable::on_cell_clicked);
    horizontalHeader()->setSectionsClickable(true);
    // Disable automatic bolding of clicked column headers so only the selected metric is bold.
    horizontalHeader()->setHighlightSections(false);
    connect(horizontalHeader(), &QHeaderView::sectionClicked, this, &StatisticsTable::on_column_clicked);
    setContextMenuPolicy(Qt::CustomContextMenu);
}

void StatisticsTable::show_columns(const Columns& columns) {
    {
        const Filling filling(*this);
        fill_columns(columns);
    }
    scroll_to_selected(columns);
}

void StatisticsTable::fill_columns(const Columns& columns) {
    const MetricDefinition& selected = *columns.selected;
    // Show the active frame range directly in the Series header so filtered stats aren't mistaken for full-video stats.
    QStringList headers{columns.frames ? app::tr("Series, frames {first} to {last}",
                                                 {{"first", columns.frames->first}, {"last", columns.frames->second}})
                                       : app::tr("Series")};
    for (const MetricDefinition* metric : columns.metrics) {
        headers.append(qt_text(metric->label));
    }
    details_column_ = static_cast<int>(headers.size());
    if (has_harmonic_mean(selected.key)) {
        headers.append(app::tr("Harmonic"));
    }
    for (const char* label : {N_("Median"), N_("StDev"), N_("Min"), N_("Max")}) {
        headers.append(app::tr(label));
    }
    for (const char* share : tail_shares) {
        headers.append(worst_is_high(selected) ? app::tr("{share} High", {{"share", share}})
                                               : app::tr("{share} Low", {{"share", share}}));
    }
    for (const Threshold& threshold : selected.thresholds) {
        headers.append(threshold_label(threshold));
    }
    headers.append(QString());  // Trailing remove-button column
    for (int column = 1; column < columnCount(); ++column) {
        setItemDelegateForColumn(column, nullptr);  // Clear delegate from previous remove column index
    }
    setColumnCount(static_cast<int>(headers.size()));
    setHorizontalHeaderLabels(headers);
    // Visually move the remove column to index 0 so it stays visible without horizontal scrolling,
    // while keeping all physical column indices stable. When details_beside_metric is on, move the
    // selected metric's detail columns immediately after that metric's own column.
    const int remove_column = columnCount() - 1;
    setItemDelegateForColumn(remove_column, remove_marks_);
    QHeaderView* header = horizontalHeader();
    std::vector<int> order;
    order.reserve(static_cast<std::size_t>(columnCount()));
    order.push_back(remove_column);
    order.push_back(0);
    int selected_metric = -1;
    if (columns.details_beside_metric && !columns.metrics.empty()) {
        for (int i = 0; i < static_cast<int>(columns.metrics.size()); ++i) {
            if (columns.metrics[static_cast<std::size_t>(i)] == columns.selected) {
                selected_metric = i;
                break;
            }
        }
        if (selected_metric < 0) {
            selected_metric = 0;
        }
    }
    if (selected_metric >= 0) {
        const int selected_col = first_metric_column + selected_metric;
        for (int c = first_metric_column; c <= selected_col; ++c) order.push_back(c);
        for (int c = details_column_; c < remove_column; ++c) order.push_back(c);
        for (int c = selected_col + 1; c < details_column_; ++c) order.push_back(c);
    } else {
        for (int c = first_metric_column; c < remove_column; ++c) order.push_back(c);
    }
    for (int visual = 0; visual < static_cast<int>(order.size()); ++visual) {
        if (const int from = header->visualIndex(order[static_cast<std::size_t>(visual)]); from != visual) {
            header->moveSection(from, visual);
        }
    }
    verticalHeader()->setVisible(false);
    int column = first_metric_column;
    for (const MetricDefinition* metric : columns.metrics) {
        QTableWidgetItem* head = horizontalHeaderItem(column++);
        const bool is_selected = metric == columns.selected;
        // Include full axis label with unit (e.g. "PSNR (dB)") in the tooltip while keeping headers compact.
        const QString axis = qt_text(metric->axis_label);
        head->setToolTip((metric->kind == MetricKind::sequence
                              ? app::tr("{axis_label} of the whole video (not the mean of its seconds).\n",
                                        {{"axis_label", axis}})
                              : app::tr("Mean {axis_label} over all scored frames.\n", {{"axis_label", axis}})) +
                         (is_selected ? app::tr("Showing its detailed statistics.") : click_text(*metric)));
        // Style metric headers as clickable links.
        head->setForeground(theme::color(is_selected ? "link_selected" : "link"));
        QFont font;
        font.setBold(is_selected);
        head->setFont(font);
    }
    if (has_harmonic_mean(selected.key)) {
        if (QTableWidgetItem* head = horizontalHeaderItem(details_column_); head != nullptr) {
            head->setToolTip(app::tr("Harmonic mean (Netflix libvmaf pooling), which penalizes brief quality dips "
                                     "more strongly than the arithmetic mean."));
        }
    }
    // Hide column headers when nothing is scored yet.
    header->setVisible(columns.named);
}

void StatisticsTable::show_rows(const Columns& columns, const std::vector<Row>& rows) {
    {
        const Filling filling(*this);
        fill_columns(columns);
        setRowCount(static_cast<int>(rows.size()));
        for (int at = 0; at < rowCount(); ++at) {
            const Row& row = rows[static_cast<std::size_t>(at)];
            show_name(at, row);
            for (std::size_t i = 0; i < columns.metrics.size(); ++i) {
                const MetricDefinition& metric = *columns.metrics[i];
                setItem(at, first_metric_column + static_cast<int>(i),
                        figure_item(metric, row.figures[i], &metric == columns.selected));
            }
            // Fill detailed statistics (skipping index 0, the mean, which has its own metric column).
            const std::vector<QString> cells =
                row.scored ? statistics_cells(row.statistics.stats, *columns.selected) : std::vector<QString>();
            for (int column = details_column_; column < columnCount() - 1; ++column) {
                const auto cell = static_cast<std::size_t>(column - details_column_ + 1);
                setItem(at, column, number_item(cell < cells.size() ? cells[cell] : QString(), true));
            }
            // Use a plain item painted by remove_marks_ (a cell widget would overlap column 0 before layout settles).
            // Non-removable Videos-tab rows keep an empty cell so the column width stays consistent.
            auto* remove = new QTableWidgetItem;
            remove->setFlags(Qt::ItemIsEnabled);
            if (row.removable) {
                remove->setText(QStringLiteral("✕"));
                remove->setToolTip(app::tr("Remove {label} from the graph", {{"label", row.statistics.label}}));
                remove->setData(Qt::AccessibleTextRole, remove->toolTip());
            }
            setItem(at, columnCount() - 1, remove);
        }
    }
    scroll_to_selected(columns);
}

void StatisticsTable::scroll_to_selected(const Columns& columns) {
    if (!columns.details_beside_metric || columns.metrics.empty() || rowCount() == 0) {
        return;
    }
    for (int i = 0; i < static_cast<int>(columns.metrics.size()); ++i) {
        if (columns.metrics[static_cast<std::size_t>(i)] == columns.selected) {
            // Scroll to the last detail column first, then ensure the selected metric column
            // is visible so both the metric and its expanded statistics appear together.
            if (const int last_detail = columnCount() - 2; last_detail >= details_column_) {
                if (const QTableWidgetItem* tail = item(0, last_detail); tail != nullptr) {
                    scrollToItem(tail, QAbstractItemView::EnsureVisible);
                }
            }
            if (const QTableWidgetItem* cell = item(0, first_metric_column + i); cell != nullptr) {
                scrollToItem(cell, QAbstractItemView::EnsureVisible);
            }
            break;
        }
    }
}

void StatisticsTable::show_name(int row, const Row& line) {
    // Column 0 combines color/dash swatch, visibility checkbox, and series label.
    auto* item = new QTableWidgetItem(line.shown);
    item->setData(Qt::UserRole, line.line);
    item->setFlags(Qt::ItemIsEnabled | Qt::ItemIsUserCheckable | Qt::ItemIsSelectable);
    item->setCheckState(line.ticked ? Qt::Checked : Qt::Unchecked);
    QFont font = item->font();
    font.setBold(true);
    item->setFont(font);
    const QString hint = app::tr("Click the square to change this video's color or line, on every graph.");
    // Include full name in tooltip when the displayed label is shortened.
    const QString& label = line.statistics.label;
    item->setToolTip(line.shown == label ? hint : label + "\n\n" + hint);
    set_look_of(*item, line.statistics.look);
    setItem(row, 0, item);
}

void StatisticsTable::set_look(int line, const VideoLook& look) {
    filling_ = true;
    for (int row = 0; row < rowCount(); ++row) {
        if (line_at(row) == line) {
            set_look_of(*item(row, 0), look);
        }
    }
    filling_ = false;
}

void StatisticsTable::set_look_of(QTableWidgetItem& name, const VideoLook& look) const {
    // Render the series' color and dash pattern as the row's legend swatch.
    name.setData(Qt::DecorationRole, look_swatch(look, 12, devicePixelRatioF()));
    name.setForeground(theme::readable(look.color));
}

std::optional<int> StatisticsTable::line_at(int row) const {
    const QTableWidgetItem* name = item(row, 0);
    const QVariant line = name == nullptr ? QVariant() : name->data(Qt::UserRole);
    return line.isValid() ? std::optional(line.toInt()) : std::nullopt;
}

std::vector<int> StatisticsTable::selected_lines() const {
    std::set<int> rows;
    for (const QModelIndex& index : selectionModel()->selectedIndexes()) {
        rows.insert(index.row());
    }
    std::vector<int> lines;
    for (const int row : rows) {
        if (const std::optional<int> line = line_at(row)) {
            lines.push_back(*line);
        }
    }
    return lines;
}

void StatisticsTable::on_column_clicked(int column) {
    if (column >= first_metric_column && column < details_column_) {
        emit metric_clicked(column - first_metric_column);
    }
}

void StatisticsTable::on_cell_clicked(int row, int column) {
    // Last physical column (visually first) removes imported/saved lines; metric columns select that metric.
    if (column != columnCount() - 1) {
        on_column_clicked(column);
    } else if (const std::optional<int> line = line_at(row)) {
        emit remove_clicked(*line);
    }
}

int StatisticsTable::height_for_rows(int rows) const {
    // Always reserve header and horizontal scrollbar height so switching metrics
    // (or transitioning from empty to scored) never shifts the graph below.
    const int row_height = verticalHeader()->defaultSectionSize();
    const int header_height = std::max(horizontalHeader()->sizeHint().height(), row_height);
    const int chrome = 2 * frameWidth() + horizontalScrollBar()->sizeHint().height();
    return header_height + rows * row_height + chrome + 2;
}

QSize StatisticsTable::sizeHint() const {
    return {QTableWidget::sizeHint().width(), height_for_rows(visible_rows)};
}

QSize StatisticsTable::minimumSizeHint() const {
    return {QTableWidget::minimumSizeHint().width(), height_for_rows(minimum_visible_rows)};
}

}  // namespace vml::app
