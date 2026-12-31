// Bitrate Viewer tab construction, layout, and video summary table management.
#include "bitrate_panel.h"
#include "bitrate_panel_parts.h"

#include <QAbstractItemView>
#include <QButtonGroup>
#include <QCheckBox>
#include <QEvent>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QLabel>
#include <QMenu>
#include <QPixmap>
#include <QProgressBar>
#include <QPushButton>
#include <QRadioButton>
#include <QScopedValueRollback>
#include <QTableWidget>
#include <QTableWidgetItem>
#include <QTimer>
#include <QVBoxLayout>

#include <algorithm>
#include <span>

#include "chart.h"
#include "formatting.h"
#include "frame_controls.h"
#include "frame_types.h"
#include "i18n.h"
#include "label_widgets.h"
#include "layout_widgets.h"
#include "series_colors.h"
#include "table_widgets.h"
#include "theme.h"
#include "vml/time_format.h"
#include "window_helpers.h"

namespace vml::app {

using namespace bitrate_parts;

namespace {

const char* const calculate_tooltip = N_("Calculate bitrate for videos with the Use checkbox checked.");

// Coloured I/P/B legend HTML (letters are standard codec terms and intentionally untranslated).
QString frame_types_legend_text() {
    const std::span<const QColor> colors = frame_type_colors();
    return QStringLiteral("<b style='color:%1'>I</b> <b style='color:%2'>P</b> <b style='color:%3'>B</b>")
        .arg(theme::readable(colors[frame_type_i]).name(), theme::readable(colors[frame_type_p]).name(),
             theme::readable(colors[frame_type_b]).name());
}

// A file's square: its line's colour, and its dashes if it has any.
QPixmap swatch_of(const BitrateEntry& entry, qreal ratio) { return look_swatch(entry.look, 12, ratio); }

}  // namespace

// ------------------------------------------------------------------- the panel

BitratePanel::BitratePanel(VideoColors* colors, TaskPool& pool, PanelExports& exports, Host& host, QWidget* parent)
    : QWidget(parent), colors_(colors), exports_(exports), host_(host), pool_(pool) {
    dialogs = standard_dialogs(this);
    connect(colors_, &VideoColors::looks_changed, this, [this] { on_video_looks_changed(); });
    setAcceptDrops(true);

    auto* root = new QVBoxLayout(this);
    // VML Modern: the files a card (their title, buttons and table), the
    // graph a card (its view, the chart and its readout), the footer a
    // strip (theme::container).
    QBoxLayout* files = nullptr;
    QWidget* files_card = theme::container("card", false, &files);
    files_card->setObjectName("filesCard");
    root->addWidget(files_card);
    add_file_controls(files);
    add_table(files);
    QBoxLayout* graph = nullptr;
    QWidget* graph_card = theme::container("card", false, &graph);
    graph_card->setObjectName("bitrateGraphCard");
    root->addWidget(graph_card, 1);
    add_plot_controls(graph);
    add_chart(graph);
    add_frame_controls(root);
    add_status_row(root);
    update_buttons();
}

// Add files, Remove selected and Calculate bitrate.
void BitratePanel::add_file_controls(QBoxLayout* root) {
    auto* file_controls = new QHBoxLayout;
    auto* title = title_label(app::tr("Files"));  // the card's title
    title->setContentsMargins(0, 0, 10, 0);
    file_controls->addWidget(title);
    add_button = new QPushButton(app::tr("Add files\xE2\x80\xA6"));
    connect(add_button, &QPushButton::clicked, this, [this] { on_add_files(); });
    remove_button = new QPushButton(app::tr("Remove selected"));
    theme::set_role(remove_button, "quiet");  // VML Modern: read as text
    connect(remove_button, &QPushButton::clicked, this, [this] { on_remove_selected(); });
    analyze_button = new QPushButton(app::tr("Calculate bitrate"));
    theme::set_role(analyze_button, "primary");  // the tab's own action (VML Modern)
    analyze_button->setToolTip(app::tr(calculate_tooltip));
    connect(analyze_button, &QPushButton::clicked, this, [this] { on_calculate_or_stop(); });
    file_controls->addWidget(add_button);
    file_controls->addWidget(remove_button);
    file_controls->addWidget(analyze_button);
    file_controls->addStretch(1);
    root->addLayout(file_controls);
}

// The files' table.
void BitratePanel::add_table(QBoxLayout* root) {
    table = new QTableWidget(0, 9);
    // Tab leaves the table for the next control; the arrows move between its cells.
    table->setTabKeyNavigation(false);
    table->setAccessibleName(app::tr("Files"));
    not_exported(table);  // the files to read: their data is the graph card's save
    auto* swatches = new ColorSwatchDelegate(table);
    connect(swatches, &ColorSwatchDelegate::clicked, this, [this](int row) { choose_video_color(row); });
    table->setItemDelegateForColumn(col_use, swatches);
    table->setHorizontalHeaderLabels({app::tr("Use"), app::tr("Video file"), app::tr("Media info"),
                                      app::tr("Duration"), app::tr("Frames"), app::tr("Average"), app::tr("Minimum"),
                                      app::tr("Maximum"), app::tr("Status")});
    table->setSelectionBehavior(QAbstractItemView::SelectRows);
    table->setSelectionMode(QAbstractItemView::ExtendedSelection);
    make_read_only(table);
    QHeaderView* header = table->horizontalHeader();
    header->setHighlightSections(false);  // a selected row would turn every heading bold
    header->setSectionResizeMode(col_file, QHeaderView::Stretch);
    for (int column = 0; column < table->columnCount(); ++column) {
        if (column != col_file) {
            header->setSectionResizeMode(column, QHeaderView::ResizeToContents);
        }
    }
    table->setMaximumHeight(theme::scaled(230));
    connect(table, &QTableWidget::itemChanged, this, [this](QTableWidgetItem* item) { on_table_item_changed(item); });
    root->addWidget(table);
}

// The plot's view, its start and Reset zoom.
void BitratePanel::add_plot_controls(QBoxLayout* root) {
    // Allow plot controls to wrap on narrow windows while keeping Reset zoom and Save graph right-aligned.
    auto* row = new WrapRow;
    FlowLayout* choices = row->flow();
    choices->setContentsMargins(0, 0, 0, 0);
    auto* view_choice = new QHBoxLayout;
    view_choice->addWidget(new QLabel(app::tr("Plot view:")));
    auto* views = new QButtonGroup(this);
    frame_radio = new QRadioButton(app::tr("Frame based"));
    frame_radio->setToolTip(
        app::tr("Plots the exact encoded size of each individual video frame (useful for spotting I/P/B frame "
                "spikes)."));
    second_radio = new QRadioButton(app::tr("Second based"));
    second_radio->setToolTip(
        app::tr("Plots average video bitrate per 1-second window (the standard view for comparing encoding bitrate "
                "over time)."));
    gop_radio = new QRadioButton(app::tr("GOP based"));
    gop_radio->setToolTip(app::tr("Plots average bitrate per Group of Pictures (from one keyframe to the next)."));
    second_radio->setChecked(true);
    int id = 0;
    for (QRadioButton* button : {frame_radio, second_radio, gop_radio}) {
        views->addButton(button, id++);
        view_choice->addWidget(button);
    }
    choices->addLayout(view_choice);
    // Reset zoom on view switch (via idToggled, which also covers screen-reader toggle actions)
    // and on re-clicking the already-selected view radio (tracked via idPressed + idClicked).
    const auto show_view_again = [this] {
        refresh_plot();
        chart->reset_view();
    };
    connect(views, &QButtonGroup::idPressed, this,
            [this, views](int id) { view_ticked_when_pressed_ = views->button(id)->isChecked(); });
    connect(views, &QButtonGroup::idToggled, this, [show_view_again](int /*id*/, bool ticked) {
        if (ticked) {
            show_view_again();
        }
    });
    connect(views, &QButtonGroup::idClicked, this, [this, show_view_again](int /*id*/) {
        if (view_ticked_when_pressed_) {
            show_view_again();
        }
    });
    adjust_start_checkbox = new QCheckBox(app::tr("Adjust stream start time to zero"));
    adjust_start_checkbox->setToolTip(
        app::tr("Shifts each video's timeline so its first frame starts at 0:00, aligning files whose containers "
                "have non-zero start timestamps."));
    adjust_start_checkbox->setChecked(true);
    connect(adjust_start_checkbox, &QCheckBox::toggled, this, [this](bool /*checked*/) {
        refresh_plot();
        chart->reset_view();
    });
    choices->addWidget(adjust_start_checkbox);
    // Usable while two lines are drawn (refresh_difference); not saved, as
    // Metric Graphs' box.
    difference_box = new QCheckBox(app::tr("Difference"));
    difference_box->setEnabled(false);
    connect(difference_box, &QCheckBox::toggled, this, [this](bool /*on*/) {
        refresh_difference();
        on_hover_left();
    });
    choices->addWidget(difference_box);
    // Not saved, as the Difference box.
    frame_types_box = new QCheckBox(app::tr("Frame types"));
    frame_types_box->setToolTip(app::tr("Marks each frame of the Frame based graph with its type: I, P or B."));
    frame_types_legend = new QLabel(frame_types_legend_text());
    connect(frame_types_box, &QCheckBox::toggled, this, [this](bool on) {
        show_frame_types_box();
        // The chart's DrawnLine owns the same frame types even while the marks are hidden.
        for (const DrawnPlot& drawn : current_plots_) {
            if (on && drawn.frame_types) {
                chart->set_series_marks(drawn.series, *drawn.frame_types, frame_type_colors());
            } else {
                chart->set_series_marks(drawn.series, {}, {});
            }
        }
        chart->clear_key_cursor();
        on_hover_left();
    });
    connect(frame_radio, &QRadioButton::toggled, this, [this](bool /*on*/) { show_frame_types_box(); });
    auto* frame_types = new QHBoxLayout;
    frame_types->addWidget(frame_types_box);
    frame_types->addWidget(frame_types_legend);
    choices->addLayout(frame_types);
    // Keep horizontal spacing consistent between control groups and within nested layouts.
    const int spacing = root->spacing() >= 0 ? root->spacing() : control_spacing(this, Qt::Horizontal);
    choices->setSpacing(18 + 2 * spacing);
    view_choice->setSpacing(spacing);
    frame_types->setSpacing(spacing);
    show_frame_types_box();
    auto* view_buttons = new QHBoxLayout;
    view_buttons->setSpacing(spacing);
    reset_zoom_button = new QPushButton(app::tr("Reset zoom"));
    view_buttons->addWidget(reset_zoom_button);
    // The card's save button, in its top-right corner (issues #224, #261):
    // the graph alone; the bitrate data is its Save as... menu's.
    graph_save = new SaveButton(app::tr("Save graph"), SaveKind::picture);
    graph_save->why_not = [this] { return chart->has_data() ? QString() : nothing_shown_text(); };
    graph_save->describe = [] {
        return quick_save_tooltip(app::tr("the graph as PNG"), {});
    };
    graph_save->save = [this] { exports_.save_picture(png_name(), render_export_image()); };
    graph_save->save_as = [this](QMenu& menu) { fill_graph_menu(menu); };
    view_buttons->addWidget(graph_save);
    choices->add_end(view_buttons);
    root->addWidget(row);
}

// The chart, and its readout under it.
void BitratePanel::add_chart(QBoxLayout* root) {
    chart = new ChartWidget(app::tr("Video bitrate (kb/s)"));
    connect(reset_zoom_button, &QPushButton::clicked, chart, &ChartWidget::reset_view);
    connect(chart, &ChartWidget::hovered, this, [this](double time, double /*value*/) { on_hovered(time); });
    connect(chart, &ChartWidget::left, this, [this] { on_hover_left(); });
    chart->set_range_selection(true);  // Shift+drag selects frames (on_range_dragged)
    // The lowest second and the highest drawn inside the frame, not on it,
    // with room, as BD-rate's axes and this chart's band have (the band's 5 %).
    chart->set_value_margin(0.05);
    connect(chart, &ChartWidget::range_dragged, this,
            [this](double start, double now, bool finished) { on_range_dragged(start, now, finished); });
    root->addWidget(chart, 1);

    // Reserve readout line height (updated in refresh_plot) so hovering doesn't resize the chart.
    hover_label = new ReadoutLabel(app::tr(hover_hint));
    root->addWidget(hover_label);
}

// Footer toolbar matching Metric Graphs: Go-to-frame, frame/time range controls, and range summary.
void BitratePanel::add_frame_controls(QVBoxLayout* root) {
    QBoxLayout* row = nullptr;
    QWidget* bar = theme::container("toolbar", true, &row);
    frame_controls = new FrameControls;
    // Map time controls to the first series' frame timeline (matching the hover readout).
    frame_controls->set_timeline(FrameControls::Timeline{
        [this](int frame) { return time_of_frame(frame); },
        [this](double seconds, bool at_or_after) { return frame_at_time(seconds, at_or_after); }});
    connect(frame_controls, &FrameControls::frame_requested, this, [this](int frame) { on_frame_requested(frame); });
    connect(frame_controls, &FrameControls::range_changed, this, [this](bool finished) { on_range_changed(finished); });
    row->addWidget(frame_controls);
    row->addWidget(theme::separator());
    range_label = new QLabel;
    row->addWidget(range_label);
    row->addStretch(1);
    graph_save->offer_on(chart);
    root->addWidget(bar);
}

// Status line and progress bar for active bitrate scans.
void BitratePanel::add_status_row(QVBoxLayout* root) {
    auto* status_row = new QHBoxLayout;
    status_label = new ElidedLabel;
    status_label->set_text(empty_status());
    progress = new QProgressBar;
    progress->setRange(0, 100);
    progress->setValue(0);
    progress->setMaximumWidth(theme::scaled(220));
    // Hide when idle while retaining layout space so the chart doesn't jump.
    QSizePolicy keep_room = progress->sizePolicy();
    keep_room.setRetainSizeWhenHidden(true);
    progress->setSizePolicy(keep_room);
    progress->setVisible(false);
    status_row->addWidget(status_label, 1);
    status_row->addWidget(progress);
    root->addLayout(status_row);
}

BitratePanel::~BitratePanel() = default;  // tasks_ goes first: a scan's calls are dropped, and it is cancelled

void BitratePanel::changeEvent(QEvent* event) {
    QWidget::changeEvent(event);
    if ((event->type() == QEvent::PaletteChange || event->type() == QEvent::StyleChange) &&
        frame_types_legend != nullptr) {
        frame_types_legend->setText(frame_types_legend_text());
    }
}


// ------------------------------------------------------------------ the table

void BitratePanel::rebuild_table() {
    refresh_table_values();
    update_buttons();
}

void BitratePanel::refresh_table_rows(const std::vector<int>& rows) {
    // As rebuild_table, for these rows alone: those added at the end, or
    // whose text changed.
    populating_ = true;
    table->setRowCount(static_cast<int>(entries_.size()));
    for (const int row : rows) {
        set_table_row(row, entries_[static_cast<std::size_t>(row)].second);
    }
    populating_ = false;
    update_buttons();
}

void BitratePanel::refresh_table_values() {
    populating_ = true;
    table->setRowCount(static_cast<int>(entries_.size()));
    for (std::size_t row = 0; row < entries_.size(); ++row) {
        set_table_row(static_cast<int>(row), entries_[row].second);
    }
    populating_ = false;
}

QTableWidgetItem* BitratePanel::cell(int row, int column) {
    // Put into the table the first time only: Qt refuses setItem for an item
    // the table already holds, with a warning each time.
    QTableWidgetItem* item = table->item(row, column);
    if (item == nullptr) {
        item = new QTableWidgetItem;
        table->setItem(row, column, item);
    }
    return item;
}

void BitratePanel::set_table_row(int row, const BitrateEntry& entry) {
    QTableWidgetItem* use = cell(row, col_use);
    use->setFlags(Qt::ItemIsEnabled | Qt::ItemIsSelectable | Qt::ItemIsUserCheckable);
    use->setCheckState(entry.enabled ? Qt::Checked : Qt::Unchecked);
    use->setData(Qt::DecorationRole, swatch_of(entry, devicePixelRatioF()));
    use->setToolTip(app::tr("Click the square to change this video's color or line, on every graph."));
    QStringList values{entry_name(entry),
                       entry.info ? media_info_string(*entry.info) : QString(),
                       entry.data ? qt_text(format_hms(entry.data->duration(), 2)) : QString(),
                       entry.data ? python_format("{count:,}", {{"count", entry.data->frame_count()}}) : QString(),
                       QString(),
                       QString(),
                       QString(),
                       status_text(entry)};
    if (const std::optional<BitrateSummary> summary = shown_summary(entry, range_chosen())) {
        values[4] = rate_text(summary->average_kbps);
        values[5] = rate_text(summary->minimum_kbps);
        values[6] = rate_text(summary->maximum_kbps);
    }
    for (int column = col_file; column <= col_status; ++column) {
        cell(row, column)->setText(values[column - col_file]);
    }
    cell(row, col_file)->setToolTip(qt_text(platform::path_text(entry.path)));
    // Why the file failed, on its own row: kept with the file, so that a row
    // that moves up as another is removed shows its own.
    cell(row, col_status)->setToolTip(entry.state == BitrateState::failed ? entry.error : QString());
}

void BitratePanel::on_table_item_changed(QTableWidgetItem* item) {
    // A Use box ticked: the file's line shown or hidden.
    if (populating_ || item->column() != col_use) {
        return;
    }
    if (item->row() >= 0 && item->row() < static_cast<int>(entries_.size())) {
        entries_[static_cast<std::size_t>(item->row())].second.enabled = item->checkState() == Qt::Checked;
        refresh_plot();
    }
}

void BitratePanel::choose_video_color(int row) {
    if (row >= 0 && row < static_cast<int>(entries_.size())) {
        colors_->choose(entries_[static_cast<std::size_t>(row)].second.look_path, this);
    }
}

void BitratePanel::on_video_looks_changed() {
    // The squares and lines whose look changed repainted; packets, graphs
    // and zoom kept. Each asked by the path it was first given its look by.
    populating_ = true;
    for (std::size_t row = 0; row < entries_.size(); ++row) {
        BitrateEntry& entry = entries_[row].second;
        const VideoLook look = colors_->look_for(entry.look_path);
        if (look == entry.look) {
            continue;
        }
        entry.look = look;
        cell(static_cast<int>(row), col_use)->setData(Qt::DecorationRole, swatch_of(entry, devicePixelRatioF()));
        chart->set_series_look(entry.series, look);
    }
    populating_ = false;
}

void BitratePanel::update_buttons() {
    const bool running = queue_.reading();
    analyze_button->setText(queue_.stopping() ? app::tr("Stopping\xE2\x80\xA6")
                            : running ? app::tr("Stop")
                                      : app::tr("Calculate bitrate"));
    analyze_button->setToolTip(running ? app::tr("Stop bitrate analysis and keep completed bitrate data.")
                                       : app::tr(calculate_tooltip));
    analyze_button->setEnabled((running || !entries_.empty()) && !queue_.stopping());
    remove_button->setEnabled(!entries_.empty());
    graph_save->refresh();
}


}  // namespace vml::app
