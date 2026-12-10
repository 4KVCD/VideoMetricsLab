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
#include "window_helpers.h"

namespace vml::app {

namespace {

// How many lines the table shows before it scrolls: any more would crowd out
// the graph it describes.
constexpr int visible_rows = 4;

// The first metric's column; its line's name is before it.
constexpr int first_metric_column = 1;

// Right-aligned in a monospaced face: near-equal numbers (SSIM's 0.9938
// against 0.9699) differ in digits that line up. Bold for the metric
// selected: they are its statistics, set apart from the other metrics'.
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
        // After what the cell's own tooltip says, if anything.
        tooltip = tooltip.isEmpty() ? click_text(metric) : tooltip + "\n" + click_text(metric);
    }
    item->setToolTip(tooltip);
    item->setBackground(selected ? theme::selected_column() : theme::color("mean_tint"));
    return item;
}

}  // namespace

// The table being filled: its edits are not the user's, and its columns, as
// wide as their contents, are measured once, at the end, not at each cell
// set.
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
    // Tab leaves the table for the next control; the arrows move between its cells.
    setTabKeyNavigation(false);
    auto* swatches = new ColorSwatchDelegate(this);
    connect(swatches, &ColorSwatchDelegate::clicked, this, [this](int row) {
        if (const std::optional<int> line = line_at(row)) {
            emit look_clicked(*line);
        }
    });
    setItemDelegateForColumn(0, swatches);
    remove_marks_ = new RemoveMarkDelegate(this);  // its items say their line, for the tooltip
    // A Videos row's line has no mark: its item has no text (show_rows).
    remove_marks_->absent = [](const QModelIndex& index) { return index.data().toString().isEmpty(); };
    RemoveMarkDelegate::track_hover(this);
    setEditTriggers(QAbstractItemView::NoEditTriggers);
    connect(this, &QTableWidget::itemChanged, this, [this](QTableWidgetItem* item) {
        // A line's tick box shows or hides it.
        if (filling_ || item->column() != 0) {
            return;
        }
        if (const QVariant line = item->data(Qt::UserRole); line.isValid()) {
            emit line_ticked(line.toInt(), item->checkState() == Qt::Checked);
        }
    });
    connect(this, &QTableWidget::cellClicked, this, &StatisticsTable::on_cell_clicked);
    horizontalHeader()->setSectionsClickable(true);
    // A clicked cell would turn its heading bold; only the chosen metric's is.
    horizontalHeader()->setHighlightSections(false);
    connect(horizontalHeader(), &QHeaderView::sectionClicked, this, &StatisticsTable::on_column_clicked);
    setContextMenuPolicy(Qt::CustomContextMenu);
}

void StatisticsTable::show_columns(const Columns& columns) {
    const Filling filling(*this);
    fill_columns(columns);
    cap_height();
}

void StatisticsTable::fill_columns(const Columns& columns) {
    const MetricDefinition& selected = *columns.selected;
    // A frame range named on the table itself, as its numbers are the
    // range's: said only in the hint, frames 0 to 0 set by two clicks of the
    // range boxes' arrows went unseen, and that frame's statistics were taken
    // for the whole video's.
    QStringList headers{columns.frames ? app::tr("Series, frames {first} to {last}",
                                                 {{"first", columns.frames->first}, {"last", columns.frames->second}})
                                       : app::tr("Series")};
    for (const MetricDefinition* metric : columns.metrics) {
        headers.append(qt_text(metric->label));
    }
    details_column_ = static_cast<int>(headers.size());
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
    headers.append(QString());  // the remove button
    for (int column = 1; column < columnCount(); ++column) {
        setItemDelegateForColumn(column, nullptr);  // the remove column's, where it was
    }
    setColumnCount(static_cast<int>(headers.size()));
    setHorizontalHeaderLabels(headers);
    // The remove button first, at the start of a line's row, where it is
    // seen; at the end of a wide table it was off to the side, or scrolled
    // out of view. Moved in the header only: every column keeps its number.
    const int remove_column = columnCount() - 1;
    setItemDelegateForColumn(remove_column, remove_marks_);
    QHeaderView* header = horizontalHeader();
    header->moveSection(header->visualIndex(remove_column), 0);
    for (int column = 0; column < remove_column; ++column) {
        header->moveSection(header->visualIndex(column), column + 1);  // the rest in their own order after it
    }
    verticalHeader()->setVisible(false);
    // A plane's column (MetricDefinition::plane_of) too only where a line
    // has its scores, as every metric's: Columns::metrics holds no other.
    int column = first_metric_column;
    for (const MetricDefinition* metric : columns.metrics) {
        QTableWidgetItem* head = horizontalHeaderItem(column++);
        const bool is_selected = metric == columns.selected;
        // The axis label carries the unit ("PSNR (dB)"), which the heading
        // leaves off to keep the column narrow.
        const QString axis = qt_text(metric->axis_label);
        head->setToolTip((metric->kind == MetricKind::sequence
                              ? app::tr("{axis_label} of the whole video (not the mean of its seconds).\n",
                                        {{"axis_label", axis}})
                              : app::tr("Mean {axis_label} over all scored frames.\n", {{"axis_label", axis}})) +
                         (is_selected ? app::tr("Showing its detailed statistics.") : click_text(*metric)));
        // Link-coloured: the columns that can be clicked look it.
        head->setForeground(theme::color(is_selected ? "link_selected" : "link"));
        QFont font;
        font.setBold(is_selected);
        head->setFont(font);
    }
    // With nothing scored the table names no metric (GraphPanel::show_metric_names).
    header->setVisible(columns.named);
}

void StatisticsTable::show_rows(const Columns& columns, const std::vector<Row>& rows) {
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
        // At the metric's own precision (SSIM's whole range is 0-1); the
        // mean has its own column.
        const std::vector<QString> cells =
            row.scored ? statistics_cells(row.statistics.stats, *columns.selected) : std::vector<QString>();
        for (int column = details_column_; column < columnCount() - 1; ++column) {
            const auto cell = static_cast<std::size_t>(column - details_column_ + 1);
            setItem(at, column, number_item(cell < cells.size() ? cells[cell] : QString(), true));
        }
        // A plain item, handled by cellClicked: a button in the cell would be
        // drawn over the first column before the widths settled.
        // Its text as the Python app's table had it; drawn by remove_marks_.
        // A line of a Videos row has none: it is hidden with its tick box,
        // and goes with its row. Its cell is there all the same, empty, so
        // the column keeps its width.
        auto* remove = new QTableWidgetItem;
        remove->setFlags(Qt::ItemIsEnabled);
        if (row.removable) {
            remove->setText(QStringLiteral("✕"));
            remove->setToolTip(app::tr("Remove {label} from the graph", {{"label", row.statistics.label}}));
            remove->setData(Qt::AccessibleTextRole, remove->toolTip());
        }
        setItem(at, columnCount() - 1, remove);
    }
    cap_height();
}

void StatisticsTable::show_name(int row, const Row& line) {
    // The first cell: colour square, tick box and name in one, which makes
    // the table the list of lines too.
    auto* item = new QTableWidgetItem(line.shown);
    item->setData(Qt::UserRole, line.line);
    item->setFlags(Qt::ItemIsEnabled | Qt::ItemIsUserCheckable | Qt::ItemIsSelectable);
    item->setCheckState(line.ticked ? Qt::Checked : Qt::Unchecked);
    QFont font = item->font();
    font.setBold(true);
    item->setFont(font);
    const QString hint = app::tr("Click the square to change this video's color or line, on every graph.");
    // The whole name where the cell shows it shortened.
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
    // The square is the legend: the line's colour, and its dashes if it has any.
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
    // The last column's mark (shown first) removes a line of no Videos row;
    // a metric's figure shows its statistics.
    if (column != columnCount() - 1) {
        on_column_clicked(column);
    } else if (const std::optional<int> line = line_at(row)) {
        emit remove_clicked(*line);
    }
}

void StatisticsTable::cap_height() {
    // Held to four rows, measured from its own font and frame, so that it
    // fits at any text size or display scale. The room for the sideways
    // scroll bar is always kept, shown or not: each metric has its own
    // columns, so some metrics' tables scroll and others don't, and a height
    // that followed the bar moved the table and the graph below it at a
    // metric switch. (It also read the bar before the new columns were laid
    // out: a switch's height was the metric before's.)
    const int row_height = verticalHeader()->defaultSectionSize();
    const int header_height = horizontalHeader()->sizeHint().height();
    const int chrome = 2 * frameWidth() + horizontalScrollBar()->sizeHint().height();
    setMaximumHeight(header_height + visible_rows * row_height + chrome + 2);
}

}  // namespace vml::app
