#include "graph_panel.h"

#include <QAbstractItemView>
#include <QApplication>
#include <QCheckBox>
#include <QColor>
#include <QFileInfo>
#include <QFont>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QLabel>
#include <QMenu>
#include <QPixmap>
#include <QPointer>
#include <QPushButton>
#include <QScrollBar>
#include <QTabBar>
#include <QTableWidget>
#include <QTableWidgetItem>
#include <QVBoxLayout>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <set>
#include <tuple>
#include <utility>

#include "chart.h"
#include "export_image.h"
#include "file_writes.h"
#include "formatting.h"
#include "keyboard.h"
#include "frame_controls.h"
#include "i18n.h"
#include "layout_widgets.h"
#include "line_statistics.h"
#include "metric_list.h"
#include "metric_order.h"
#include "resolved_paths.h"
#include "results_export.h"
#include "series_colors.h"
#include "theme.h"
#include "window_helpers.h"
#include "vml/append.h"
#include "vml/csv_rows.h"
#include "vml/difference.h"
#include "vml/export_csv.h"
#include "vml/film_grain_scoring.h"
#include "vml/number_format.h"
#include "vml/options.h"
#include "vml/python_json.h"
#include "vml/results_summary.h"
#include "vml/run_file.h"
#include "vml/score_summary.h"
#include "vml/stats.h"
#include "vml/time_format.h"

// The tab's text is app::tr's (i18n.h), as in main_window.cpp.
namespace vml::app {

namespace {

// How many lines the table at the top shows before it scrolls: any more
// would crowd out the graph it describes.
constexpr int visible_series_rows = 4;

// The metric notes under the graph.
const char* const infinity_note =
    N_("{label}: ∞ is plotted at {db:g} dB; stored scores and statistics retain infinity.");
const char* const cvvdp_note =
    N_("CVVDP: the curve is the JOD of each second, plotted at the middle of the second; the CVVDP column is the "
       "whole video's JOD, which is not the mean of its seconds. Median to Max describe the seconds.");

// The table's first mean column (GraphPanel::mean_column_end).
int first_mean_column() { return 1; }

// A graph that names no metric (nothing scored yet): no axis name, and a
// plain name for screen readers, which otherwise read the axis name.
void unname_chart(ChartWidget& chart) {
    chart.set_y_axis_label(QString());
    chart.setAccessibleName(app::tr("Graph"));
}

// The statistics table's columns kept as wide as they are while it is
// filled, then made as wide as their contents once: each cell set measured
// them all again. Inside another, the outer one's end does it.
class WidthsHeld {
public:
    explicit WidthsHeld(QHeaderView& columns)
        : columns_(columns),
          outermost_(columns.count() == 0 || columns.sectionResizeMode(0) == QHeaderView::ResizeToContents) {
        columns_.setSectionResizeMode(QHeaderView::Fixed);
    }
    ~WidthsHeld() {
        if (outermost_) {
            columns_.setSectionResizeMode(QHeaderView::ResizeToContents);
        }
    }
    WidthsHeld(const WidthsHeld&) = delete;
    WidthsHeld& operator=(const WidthsHeld&) = delete;

private:
    QHeaderView& columns_;
    bool outermost_;
};

}  // namespace

std::filesystem::path color_path(const ComparisonResult& result) {
    // A resolution test is a video of its own (its made-up path, as its
    // row's): drawn in the reference's gray, several were alike.
    const std::filesystem::path& physical = result.distorted_info.path;
    if (!physical.empty() &&
        result.distorted == synthetic_scale_direction_variant_path(physical, result.scale_direction)) {
        return physical;
    }
    return result.distorted;
}

GraphPanel::GraphPanel(VideoColors* colors, WriteQueue& writes, PanelExports& exports, Host& host, QWidget* parent)
    : QWidget(parent), exports_(exports), host_(host), colors_(colors) {
    dialogs = standard_dialogs(this);
    // The tabs and the statistics' means in the metrics' new order.
    connect(&metric_order_signal(), &MetricOrderSignal::changed, this, [this] {
        if (!entries_.empty()) {
            view_changed();
        }
    });
    connect(colors_, &VideoColors::looks_changed, this, [this] { on_video_looks_changed(); });
    // Made first: the pages, built before the bar it sits in, take its range.
    frame_controls_ = new FrameControls;
    connect(frame_controls_, &FrameControls::frame_requested, this, [this](int frame) { on_frame_requested(frame); });
    connect(frame_controls_, &FrameControls::range_changed, this, [this](bool finished) { on_range_changed(finished); });
    // Times on the page shown: its first shown line's.
    frame_controls_->set_timeline(FrameControls::Timeline{
        [this](int frame) -> std::optional<double> {
            const auto page = pages_.find(std::string(current_metric().key));
            return page == pages_.end() ? std::nullopt : page->second->lines().time_of_frame(frame);
        },
        [this](double seconds, bool at_or_after) -> std::optional<int> {
            const auto page = pages_.find(std::string(current_metric().key));
            return page == pages_.end() ? std::nullopt : page->second->lines().frame_at_time(seconds, at_or_after);
        }});
    // Exports of a feature-length run take seconds each: written off the
    // window's thread, so that the window does not freeze.
    file_writes_ = new FileWrites(writes, this);

    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(0, 0, 0, 0);
    // VML Modern: the other tabs' room around their cards (their layouts'
    // own, Fusion's 9), so that the cards line up from tab to tab and the
    // first one's top border is not drawn on the tab pane's line.
    theme::modern_margins(this, QMargins(9, 9, 9, 9));

    // At the top, one table that is both the list of lines and their
    // statistics, shared by every metric's page: the first column has each
    // line's colour, its tick box and its name. Four lines high at most,
    // scrolling beyond, so that a long list leaves room for the graph.
    // Its title on the hint's line, not above it, which took a line of its
    // own and the card's room for a title.
    auto* top = new QGroupBox;
    auto* top_layout = new QVBoxLayout(top);
    auto* top_title = new QLabel(app::tr("Series and statistics"));
    theme::set_role(top_title, "title");
    // Without it, nothing said the metric columns could be clicked, or that
    // the detail to their right was of the one clicked.
    stats_hint_ = new QLabel;
    stats_hint_->setWordWrap(true);  // with a frame range it says more: wrapped, not widening the window
    theme::style(stats_hint_, "color: {muted};");
    // The card's save button at its top right (issue #224): the statistics
    // shown, in Settings' Quick saves formats.
    stats_save_ = new SaveButton(app::tr("Save statistics"), SaveKind::data);
    stats_save_->why_not = [this] {
        return export_table().second.empty()                   ? nothing_shown_text()
               : exports_.quick_saves().data_formats().empty() ? no_format_text()
                                                               : QString();
    };
    stats_save_->describe = [this] {
        return quick_save_tooltip(app::tr("the statistics shown"), exports_.quick_saves().data_formats());
    };
    stats_save_->save = [this] { save_statistics(); };
    stats_save_->save_as = [this](QMenu& menu) {
        StatsMenu items;
        add_quick_grabs(menu, items, false, true);
        connect_menu(items);
    };
    auto* hint_row = new QHBoxLayout;
    hint_row->addWidget(top_title, 0, Qt::AlignTop);
    hint_row->addSpacing(12);
    hint_row->addWidget(stats_hint_, 1, Qt::AlignTop);
    hint_row->addWidget(stats_save_, 0, Qt::AlignTop);
    top_layout->addLayout(hint_row);
    stats_table_ = new QTableWidget;
    // Tab leaves the table for the next control; the arrows move between its cells.
    stats_table_->setTabKeyNavigation(false);
    stats_table_->setAccessibleName(app::tr("Series and statistics"));
    auto* swatches = new ColorSwatchDelegate(stats_table_);
    connect(swatches, &ColorSwatchDelegate::clicked, this, [this](int row) { choose_video_color(row); });
    stats_table_->setItemDelegateForColumn(0, swatches);
    remove_marks_ = new RemoveMarkDelegate(stats_table_);  // its items say their line, for the tooltip
    // A Videos row's line has no mark: its item has no text (refresh_stats_table).
    remove_marks_->absent = [](const QModelIndex& index) { return index.data().toString().isEmpty(); };
    RemoveMarkDelegate::track_hover(stats_table_);
    stats_table_->setEditTriggers(QAbstractItemView::NoEditTriggers);
    connect(stats_table_, &QTableWidget::itemChanged, this,
            [this](QTableWidgetItem* item) { on_stats_item_changed(item); });
    connect(stats_table_, &QTableWidget::cellClicked, this,
            [this](int row, int column) { on_stats_cell_clicked(row, column); });
    stats_table_->horizontalHeader()->setSectionsClickable(true);
    // A clicked cell would turn its heading bold; only the chosen metric's is.
    stats_table_->horizontalHeader()->setHighlightSections(false);
    connect(stats_table_->horizontalHeader(), &QHeaderView::sectionClicked, this,
            [this](int column) { on_stats_header_clicked(column); });
    stats_table_->setContextMenuPolicy(Qt::CustomContextMenu);
    connect(stats_table_, &QWidget::customContextMenuRequested, this,
            [this](const QPoint& position) { show_stats_menu(position); });
    top_layout->addWidget(stats_table_, 1);
    root->addWidget(top);

    // Below, a tab per metric a line has scores of (select_available_metric),
    // each with its full-width chart. Each chart keeps a pixmap of its
    // drawing, its main cost, so pages are built when first shown. Until a
    // line comes, the preferred metric's tab alone.
    tabs_ = new QuietTabWidget;
    pass_ctrl_tab_up(tabs_);  // Ctrl+Tab: the window's tabs; Ctrl+PgDn and PgUp: the metrics
    theme::set_role(tabs_, "segmented");
    // The metrics are pills in rows that wrap (TabPills), every name whole:
    // the tab bar, scrolling, cut one at an end. The bar stays, hidden.
    tabs_->tabBar()->hide();
    // The pills choose the metric, so the tab widget and its hidden bar (its
    // focus proxy) are no Tab stop: Tab would go to the hidden bar, which can't
    // take the focus, and stay where it was (the graph's Save), never reaching
    // the chart or the Go to frame row.
    tabs_->tabBar()->setFocusPolicy(Qt::NoFocus);
    tabs_->setFocusPolicy(Qt::NoFocus);
    const MetricDefinition& first = *find_metric(preferred_metric_);
    shown_metrics_ = {&first};
    tabs_->addTab(build_page(first), qt_text(first.label));
    connect(tabs_, &QTabWidget::currentChanged, this, [this](int index) { on_tab_changed(index); });
    metric_pills_ = new TabPills(tabs_->tabBar());
    metric_pills_->setAccessibleName(app::tr("Metrics"));
    // The chart and its readout one card, as the stats are
    // (theme::container); the metrics' pills a bar at the tab's top.
    QBoxLayout* graph_layout = nullptr;
    QWidget* graph_card = theme::container("card", false, &graph_layout);
    graph_card->setObjectName("graphCard");
    // The graph's save button, at the graph card's top right: the graph
    // shown as PNG. No arrow: its Save as... would only repeat the
    // graph's right-click menu (Graph as PNG..., Difference as CSV...).
    graph_save_ = new SaveButton(app::tr("Save graph"), SaveKind::picture);
    graph_save_->why_not = [this] { return shown_graph() ? QString() : nothing_shown_text(); };
    graph_save_->describe = [] {
        return app::tr("Save {what} in the export folder.", {{"what", app::tr("this graph as PNG")}});
    };
    graph_save_->save = [this] { save_graph(); };
    // The metrics' pills at the tab's top, above Series and statistics, in a bar as Worst Frames' is: one
    // place on every tab to change the metric in focus, which steers the statistics' column and detail as well
    // as the graph. "Metric" before them; both shown with them (show_metric_names).
    QBoxLayout* pills_row = nullptr;
    QWidget* metric_bar = theme::container("toolbar", true, &pills_row);
    metric_bar->setObjectName("graphMetricBar");
    metric_label_ = new QLabel(app::tr("Metric"));
    metric_label_->setObjectName("graphMetricLabel");
    pills_row->addWidget(metric_label_, 0);
    pills_row->addWidget(metric_pills_, 1);
    root->insertWidget(0, metric_bar);
    // The graph's save button stays the graph card's, at its top right.
    // The card's title on its hint's line, as Series and statistics' is, and
    // its save button at the right: one row. The hint is how to read the
    // graph, one line, cut with "..." where narrow and whole in its tooltip;
    // the scores at a frame float over the graph (MetricPage's readout).
    auto* graph_title = new QLabel(app::tr("Graph"));
    theme::set_role(graph_title, "title");
    graph_hint_ = new ElidedLabel;
    graph_hint_->setObjectName("graphHint");
    theme::style(graph_hint_, "color: {muted};");
    graph_hint_->set_text(
        app::tr("Hover for the scores at a frame. Scroll to zoom, drag to pan, Shift+drag to select frames, "
                "double-click to reset."),
        app::tr("Hover for the scores at a frame: the pointer locks onto the worst score near it, so dips are "
                "easy to hit.\nScroll to zoom, drag to pan, Shift+drag to select frames, double-click to reset."));
    auto* graph_row = new QHBoxLayout;
    graph_row->setContentsMargins(0, 0, 0, 6);
    graph_row->addWidget(graph_title, 0, Qt::AlignTop);
    graph_row->addSpacing(12);
    graph_row->addWidget(graph_hint_, 1, Qt::AlignTop);
    graph_row->addWidget(graph_save_, 0, Qt::AlignTop);
    graph_layout->addLayout(graph_row);
    show_metric_names(false);  // nothing scored yet
    graph_layout->addWidget(tabs_);
    root->addWidget(graph_card, 1);
    // Tab in reading order: the metrics' bar, now at the top though made after the statistics, then the
    // statistics' Save and table, then the graph's Save and the rest as they were.
    QWidget::setTabOrder(metric_pills_, stats_save_);
    QWidget::setTabOrder(stats_save_, stats_table_);
    QWidget::setTabOrder(stats_table_, graph_save_);
    root->addWidget(build_action_bar());

    metric_hint_ = new ElidedLabel;
    metric_hint_->set_text(app::tr("Calculate metrics or import a run file to view graphs."));
    root->addWidget(metric_hint_);

    setup_stats_table();
    cap_panel_heights();
}

GraphPanel::~GraphPanel() = default;

MetricPage* GraphPanel::build_page(const MetricDefinition& metric) {
    auto* page = new MetricPage(metric);
    page->set_readout_style(readout_style_);
    page->set_difference(difference_on_);
    page->set_selected_frames(selected_frames());
    connect(&page->chart(), &ChartWidget::hovered, this,
            [this, page](double x, double y) { page->on_hover(x, y, entries_); });
    connect(&page->chart(), &ChartWidget::range_dragged, this,
            [this, page](double start, double now, bool finished) { on_range_dragged(page, start, now, finished); });
    page->chart().setContextMenuPolicy(Qt::CustomContextMenu);
    connect(&page->chart(), &QWidget::customContextMenuRequested, this,
            [this, page](const QPoint& position) { show_graph_menu(*page, position); });
    if (!metrics_named_) {
        unname_chart(page->chart());  // no metric scored yet (show_metric_names)
        page->set_metric_named(false);
    }
    pages_[std::string(metric.key)] = page;
    return page;
}

void GraphPanel::show_metric_names(bool named) {
    // With nothing scored the tab still holds a page, the preferred metric's
    // (select_available_metric), but names no metric: neither its pill nor
    // its graph's axis, nor the note under the graph that no line has its
    // data. Shown, they named a metric with no scores, maybe one not part of
    // the run, over an empty graph (issue #320).
    const bool changed = named != metrics_named_;
    metrics_named_ = named;
    if (changed && stats_table_ != nullptr && stats_hint_ != nullptr) {
        setup_stats_table();  // its headings and "showing" line too
    }
    if (metric_pills_ != nullptr) {
        metric_pills_->setVisible(named);
        metric_label_->setVisible(named);
        metric_label_->parentWidget()->setVisible(named);  // the bar at the tab's top, not left empty
    }
    for (const auto& [key, page] : pages_) {
        if (named) {
            page->chart().set_y_axis_label(axis_title(*find_metric(key)));  // its accessible name too
        } else {
            unname_chart(page->chart());
        }
        page->set_metric_named(named);
    }
}

void GraphPanel::set_run_active(bool active) {
    run_active_ = active;
    update_metric_hint();  // with nothing scored, the hint says scores are coming
}

void GraphPanel::on_tab_changed(int index) {
    // Builds a page when first shown, and brings the table and the hint up
    // to date for it.
    if (index < 0 || index >= static_cast<int>(shown_metrics_.size())) {
        return;
    }
    build_current_page();
    if (!selecting_available_metric_) {
        preferred_metric_ = shown_metrics_[static_cast<std::size_t>(index)]->key;
        emit metric_changed(QString::fromStdString(preferred_metric_));
    }
    update_metric_hint();
    refresh_stats_table();
    refresh_page_controls();
}

void GraphPanel::build_current_page() {
    const int index = tabs_->currentIndex();
    const MetricDefinition& metric = current_metric();
    if (index < 0 || pages_.contains(std::string(metric.key))) {
        return;
    }
    MetricPage* page = build_page(metric);
    const bool blocked = tabs_->blockSignals(true);
    QWidget* placeholder = tabs_->widget(index);
    tabs_->removeTab(index);
    delete placeholder;
    tabs_->insertTab(index, page, qt_text(metric.label));
    tabs_->setCurrentIndex(index);
    tabs_->blockSignals(blocked);
    // Tab reaches its graph where it is read: after the graph's Save, before
    // the bar under it. Made after the window, it came last, after the status
    // line (Worst Frames and Video Compare place theirs the same way).
    QWidget::setTabOrder(graph_save_, &page->chart());
    // The runs already shown: lines are added only to the pages there are.
    const MetricPage::Batch batch(*page);
    for (const auto& [id, entry] : entries_) {
        page->set_curve(id, entry);
    }
}

void GraphPanel::set_readout_style(const ReadoutStyle& style) {
    readout_style_ = style;
    for (const auto& [key, page] : pages_) {
        page->set_readout_style(style);
        if (page->readout_shown()) {
            page->refresh_readout(entries_);  // in its new form; one not shown stays hidden
        }
    }
}

void GraphPanel::set_preferred_metric(const std::string& key) {
    preferred_metric_ = find_metric(key) != nullptr ? key : "vmaf";
    view_changed();
}

void GraphPanel::update_metric_hint() {
    // A note under the page: what the metric measures, as Add/remove metrics
    // says it (the first part of its tooltip, metric_tip), then how to read
    // its graph where that needs saying (XPSNR's infinity, CVVDP's seconds);
    // or with no line to show (a tab is shown only for a metric a line has),
    // how to get one. Every metric has one, so that the notes read alike.
    const MetricDefinition& metric = current_metric();
    QStringList parts;
    if (scored_metrics().empty()) {
        // During a run its scores are on the way: not a call to start one.
        parts << (run_active_ ? app::tr("Graphs appear here as each metric's scores arrive.")
                              : app::tr("Calculate metrics or import a run file to view graphs."));
    } else {
        parts << metric_tip(std::string(metric.key)).section(QStringLiteral("\n\n"), 0, 0);
        if (metric.can_be_infinite()) {
            parts << app::tr(infinity_note, {{"label", qt_text(metric.short_label)}, {"db", infinity_plot_db}});
        } else if (metric.kind == MetricKind::sequence) {
            parts << app::tr(cvvdp_note);
        }
    }
    parts.removeAll(QString());
    // One line on every metric's page, so that the graph keeps its height:
    // a longer note is cut at the line's end, whole in its tooltip. (Its
    // line kept when it is empty: the graph grew and shrank by a line at a
    // switch between metrics with a note and those without.)
    metric_hint_->setMinimumHeight(metric_hint_->fontMetrics().height());
    metric_hint_->set_text(parts.join(QLatin1Char(' ')));
}

bool GraphPanel::select_available_metric() {
    // The tabs of the metrics the lines have (the export's, scored_metrics),
    // or the preferred metric's alone while none has any. The preferred
    // metric (Settings.graph_metric) shown if a line has it, else the first
    // shown; the preference itself stays, to be shown when a line brings it.
    const MetricDefinition& preferred = *find_metric(preferred_metric_);
    std::vector<const MetricDefinition*> shown;
    for (const std::string& key : scored_metrics()) {
        shown.push_back(find_metric(key));
    }
    const bool scored = !shown.empty();
    if (!scored) {
        shown.push_back(&preferred);
    }
    const MetricDefinition& current =
        std::find(shown.begin(), shown.end(), &preferred) != shown.end() ? preferred : *shown.front();
    const bool changed = shown != shown_metrics_;
    if (changed) {
        set_metric_tabs(std::move(shown), current);
    }
    const auto at = std::find(shown_metrics_.begin(), shown_metrics_.end(), &current);
    selecting_available_metric_ = true;
    tabs_->setCurrentIndex(static_cast<int>(at - shown_metrics_.begin()));
    selecting_available_metric_ = false;
    show_metric_names(scored);
    update_metric_hint();
    return changed;
}

void GraphPanel::set_metric_tabs(std::vector<const MetricDefinition*> shown, const MetricDefinition& current) {
    // The tabs laid out again, `current`'s shown and built. A page built is
    // kept while its metric stays; one whose metric goes has no line left
    // and is deleted, with the stand-ins of pages never shown.
    // Taken out and put back, a kept page loses the focus its chart (or any
    // control of it) had: given back after, ringed if it was, so the keys
    // go on working where the user was (a run bringing a new metric).
    QPointer<QWidget> focus = QApplication::focusWidget();
    if (focus != nullptr && !tabs_->isAncestorOf(focus)) {
        focus = nullptr;
    }
    const bool ringed = focus != nullptr && keyboard::focus_visible();
    const bool blocked = tabs_->blockSignals(true);
    std::vector<QWidget*> old;
    while (tabs_->count() > 0) {
        old.push_back(tabs_->widget(0));
        tabs_->removeTab(0);
    }
    for (auto page = pages_.begin(); page != pages_.end();) {
        const bool stays = std::any_of(shown.begin(), shown.end(),
                                       [&page](const MetricDefinition* metric) { return metric->key == page->first; });
        page = stays ? std::next(page) : pages_.erase(page);
    }
    for (QWidget* widget : old) {
        if (std::none_of(pages_.begin(), pages_.end(), [widget](const auto& page) { return page.second == widget; })) {
            delete widget;
        }
    }
    shown_metrics_ = std::move(shown);
    for (const MetricDefinition* metric : shown_metrics_) {
        const auto page = pages_.find(std::string(metric->key));
        tabs_->addTab(page != pages_.end() ? static_cast<QWidget*>(page->second) : new QWidget, qt_text(metric->label));
    }
    const auto at = std::find(shown_metrics_.begin(), shown_metrics_.end(), &current);
    tabs_->setCurrentIndex(static_cast<int>(at - shown_metrics_.begin()));
    tabs_->blockSignals(blocked);
    metric_pills_->rebuild();  // now, not after the next event loop pass
    build_current_page();
    if (focus != nullptr && focus->isVisible()) {
        focus->setFocus(Qt::OtherFocusReason);
        if (ringed) {
            keyboard::set_focus_visible(true);
        }
    }
}

QWidget* GraphPanel::build_action_bar() {
    // The buttons under the graph, a toolbar of its own in VML Modern, in
    // groups a line apart: add saved results and export; go to a frame and
    // the range; the view (Difference). A video's worst frames and weak
    // segments are the Worst Frames tab's. The groups go on to another
    // line where the window is too narrow for them on one (a longer
    // language, a larger text size): on one, they made the tab wider than
    // the window at its least width, cutting off its right side.
    auto* bar = new WrapRow;
    theme::set_role(bar, "toolbar");
    FlowLayout* layout = bar->flow();
    // A run file's line on the graph, whatever its reference, the Videos
    // table left as it is (the Videos tab's Import run file... adds a row).
    auto* add_button = new QPushButton(app::tr("Import run file..."));
    connect(add_button, &QPushButton::clicked, this, [this] { on_add_saved_run(); });
    layout->addWidget(add_button);
    layout->add_separator(theme::separator());
    layout->addWidget(frame_controls_);  // made in the constructor
    layout->add_separator(theme::separator());
    // Usable once a page shows two lines (refresh_page_controls).
    difference_box_ = new QCheckBox(app::tr("Difference"));
    difference_box_->setEnabled(false);
    connect(difference_box_, &QCheckBox::toggled, this, [this](bool on) {
        difference_on_ = on;
        for (const auto& [key, page] : pages_) {
            page->set_difference(on);
        }
    });
    layout->addWidget(difference_box_);
    return bar;
}

void GraphPanel::on_frame_requested(int frame) {
    pages_.at(std::string(current_metric().key))->show_frame(frame, entries_);
}

std::optional<std::pair<int, int>> GraphPanel::selected_frames() const { return frame_controls_->selected_frames(); }

void GraphPanel::on_range_changed(bool finished) {
    // Every page built shades the range (a page built later takes it in
    // build_page). The statistics, which take far longer, come once a drag
    // ends, with the controls brought up to date.
    const std::optional<std::pair<int, int>> frames = selected_frames();
    for (const auto& [key, page] : pages_) {
        page->set_selected_frames(frames);
    }
    if (finished) {
        refresh_stats_table();
        refresh_page_controls();
    }
}

void GraphPanel::on_range_dragged(MetricPage* page, double start, double now, bool finished) {
    // While the drag lasts, the boxes and the shading follow the pointer.
    const std::optional<int> first = page->lines().frame_at(start);
    const std::optional<int> last = page->lines().frame_at(now);
    if (first && last) {
        frame_controls_->set_dragged_range(*first, *last, finished);
    }
}

void GraphPanel::refresh_page_controls() {
    // The controls under the graph brought up to date for the page shown:
    // the Go to frame box bounded by what is drawn, so that it cannot ask
    // for a frame no line has, the range boxes likewise, and the Difference
    // box usable where the page shows two lines. The save buttons greyed or
    // not for it.
    if (stats_save_ != nullptr && graph_save_ != nullptr) {  // made after the first pages are
        stats_save_->refresh();
        graph_save_->refresh();
    }
    const auto page = pages_.find(std::string(current_metric().key));
    if (page == pages_.end()) {
        return;
    }
    auto [lo, hi] = page->second->lines().frame_range();
    hi = std::max(lo, hi);
    frame_controls_->set_bounds(lo, hi);
    const bool possible = page->second->difference_possible();
    difference_box_->setEnabled(possible);
    difference_box_->setToolTip(possible ? app::tr("Draws the first visible series minus the second, frame by frame, "
                                                   "in a band under the graph with its own scale.")
                                         : app::tr("Show exactly two series with this metric's data to draw their "
                                                   "difference."));
}

void GraphPanel::cap_panel_heights() {
    // The table held to four rows, measured from its own font and frame, so
    // that it fits at any text size or display scale. The room for the
    // sideways scroll bar is always kept, shown or not: each metric has its
    // own columns, so some metrics' tables scroll and others don't, and a
    // height that followed the bar moved the table and the graph below it
    // at a metric switch. (It also read the bar before the new columns were
    // laid out: a switch's height was the metric before's.)
    const int row_height = stats_table_->verticalHeader()->defaultSectionSize();
    const int header_height = stats_table_->horizontalHeader()->sizeHint().height();
    const int chrome = 2 * stats_table_->frameWidth() + stats_table_->horizontalScrollBar()->sizeHint().height();
    stats_table_->setMaximumHeight(header_height + visible_series_rows * row_height + chrome + 2);
}

const MetricDefinition& GraphPanel::current_metric() const {
    const int index = tabs_->currentIndex();
    return *shown_metrics_[static_cast<std::size_t>(index >= 0 ? index : 0)];
}

void GraphPanel::setup_stats_table() {
    const WidthsHeld held(*stats_table_->horizontalHeader());
    // The columns: the series, the mean of every metric with a tab (the
    // comparison being made, so always there), then the selected metric's
    // statistics in full.
    const MetricDefinition& metric = current_metric();
    // A frame range named on the table itself, as its numbers are the
    // range's: said only in the hint, frames 0 to 0 set by two clicks of the
    // range boxes' arrows went unseen, and that frame's statistics were taken
    // for the whole video's.
    const std::optional<std::pair<int, int>> range = selected_frames();
    QStringList headers{range ? app::tr("Series, frames {first} to {last}",
                                        {{"first", range->first}, {"last", range->second}})
                              : app::tr("Series")};
    for (const MetricDefinition* each : shown_metrics_) {
        headers.append(qt_text(each->label));
    }
    for (const char* label : {N_("Median"), N_("StDev"), N_("Min"), N_("Max")}) {
        headers.append(app::tr(label));
    }
    for (const char* share : tail_shares) {
        headers.append(worst_is_high(metric) ? app::tr("{share} High", {{"share", share}})
                                             : app::tr("{share} Low", {{"share", share}}));
    }
    for (const Threshold& threshold : metric.thresholds) {
        headers.append(threshold_label(threshold));
    }
    headers.append(QString());  // the remove button
    for (int column = 1; column < stats_table_->columnCount(); ++column) {
        stats_table_->setItemDelegateForColumn(column, nullptr);  // the remove column's, where it was
    }
    stats_table_->setColumnCount(static_cast<int>(headers.size()));
    stats_table_->setHorizontalHeaderLabels(headers);
    // The remove button first, at the start of a line's row, where it is
    // seen; at the end of a wide table it was off to the side, or scrolled
    // out of view. Moved in the header only: every column keeps its number.
    const int remove_column = stats_table_->columnCount() - 1;
    stats_table_->setItemDelegateForColumn(remove_column, remove_marks_);
    QHeaderView* columns = stats_table_->horizontalHeader();
    columns->moveSection(columns->visualIndex(remove_column), 0);
    for (int column = 0; column < remove_column; ++column) {
        columns->moveSection(columns->visualIndex(column), column + 1);  // the rest in their own order after it
    }
    stats_table_->verticalHeader()->setVisible(false);
    // A plane's column (MetricDefinition::plane_of) too only where a line
    // has its scores, as every metric's: shown_metrics_ holds no other.
    for (int column = first_mean_column(); column < mean_column_end(); ++column) {
        QTableWidgetItem* head = stats_table_->horizontalHeaderItem(column);
        if (head == nullptr) {
            continue;
        }
        const MetricDefinition& spec = *shown_metrics_[static_cast<std::size_t>(column - first_mean_column())];
        const bool selected = spec.key == metric.key;
        // The axis label carries the unit ("PSNR (dB)"), which the heading
        // leaves off to keep the column narrow.
        const QString axis = qt_text(spec.axis_label);
        head->setToolTip((spec.kind == MetricKind::sequence
                              ? app::tr("{axis_label} of the whole video (not the mean of its seconds).\n",
                                        {{"axis_label", axis}})
                              : app::tr("Mean {axis_label} over all scored frames.\n", {{"axis_label", axis}})) +
                         (selected ? app::tr("Showing its detailed statistics.")
                                   : app::tr("Click this column to show detailed {label} statistics.",
                                             {{"label", qt_text(spec.label)}})));
        // Link-coloured: the columns that can be clicked look it.
        head->setForeground(theme::color(selected ? "link_selected" : "link"));
        QFont font;
        font.setBold(selected);
        head->setFont(font);
    }
    QString hint = app::tr("Click a metric column for its full statistics — showing {label}.",
                           {{"label", qt_text(metric.label)}});
    if (range) {
        hint = app::tr("Statistics of frames {first} to {last}.", {{"first", range->first}, {"last", range->second}}) +
               " " + hint;
        if (metric.kind == MetricKind::sequence) {
            hint += " " + app::tr("{label}'s statistics are of the whole seconds that contain these frames.",
                                  {{"label", qt_text(metric.label)}});
        }
    }
    // With nothing scored the table names no metric either (show_metric_names):
    // no headings, and no "showing" line, which named the preferred metric.
    stats_table_->horizontalHeader()->setVisible(metrics_named_);
    stats_hint_->setText(metrics_named_ ? hint : QString());
    // In the attention colour (stale's amber) and bold while a range is set
    // (see the Series heading above); the style set only when that changes,
    // not at every refresh (a run's progress refreshes the table).
    if (stats_hint_->property("vmlRanged").toBool() != range.has_value()) {
        stats_hint_->setProperty("vmlRanged", range.has_value());
        theme::style(stats_hint_, range ? "color: {stale}; font-weight: 600;" : "color: {muted};");
    }
}

QTableWidgetItem* GraphPanel::series_name_item(const SeriesEntry& entry) const {
    // The first cell: colour square, tick box and name in one, which makes
    // the table the list of lines too.
    auto* item = new QTableWidgetItem(shown_label(entry));
    item->setFlags(Qt::ItemIsEnabled | Qt::ItemIsUserCheckable | Qt::ItemIsSelectable);
    item->setCheckState(entry.visible ? Qt::Checked : Qt::Unchecked);
    // The square is the legend: the line's colour, and its dashes if it has any.
    item->setData(Qt::DecorationRole,
                  look_swatch({.color = entry.color, .dash = entry.dash}, 12, stats_table_->devicePixelRatioF()));
    QFont font = item->font();
    font.setBold(true);
    item->setFont(font);
    item->setForeground(theme::readable(entry.color));
    const QString hint = app::tr("Click the square to change this video's color or line, on every graph.");
    // The whole name where the cell shows it shortened.
    item->setToolTip(shown_label(entry) == entry.label ? hint : entry.label + "\n\n" + hint);
    return item;
}

void GraphPanel::choose_video_color(int row) {
    if (const std::optional<int> id = series_id_at_row(row); id && entries_.contains(*id)) {
        colors_->choose(color_path(*entries_.at(*id).result), this);
    }
}

VideoLook GraphPanel::look_of(const ComparisonResult& result) { return colors_->look_for(color_path(result)); }

void GraphPanel::on_video_looks_changed() {
    // Every line whose video's look changed in its new one, its statistics
    // untouched.
    populating_stats_ = true;
    int row = 0;
    for (auto& [id, entry] : entries_) {
        const VideoLook look = colors_->look_for(color_path(*entry.result));
        if (look.color != entry.color || look.dash != entry.dash) {
            entry.color = look.color;
            entry.dash = look.dash;
            for (const auto& [key, page] : pages_) {
                page->chart().set_series_look(id, look);
            }
            if (!view_stale_) {  // a table behind the lines is filled again from them (refresh_view)
                QTableWidgetItem* item = series_name_item(entry);
                item->setData(Qt::UserRole, id);
                stats_table_->setItem(row, 0, item);
            }
        }
        ++row;
    }
    populating_stats_ = false;
}

std::optional<int> GraphPanel::series_id_at_row(int row) const {
    const QTableWidgetItem* item = stats_table_->item(row, 0);
    const QVariant id = item == nullptr ? QVariant() : item->data(Qt::UserRole);
    return id.isValid() ? std::optional(id.toInt()) : std::nullopt;
}

void GraphPanel::on_stats_cell_clicked(int row, int column) {
    // The last column's mark (shown first) removes a line of no Videos row;
    // a metric's mean shows its statistics.
    if (is_mean_column(column)) {
        show_metric_detail(column - first_mean_column());
        return;
    }
    if (column != stats_table_->columnCount() - 1) {
        return;
    }
    const std::optional<int> id = series_id_at_row(row);
    if (id && entries_.contains(*id) && removable(entries_.at(*id).identity)) {
        remove_runs({*id});
    }
}

bool GraphPanel::removable(const std::string& identity) const {
    const std::vector<std::string> rows = host_.row_identities();
    return std::find(rows.begin(), rows.end(), identity) == rows.end();
}

void GraphPanel::on_stats_header_clicked(int column) {
    if (is_mean_column(column)) {
        show_metric_detail(column - first_mean_column());
    }
}

void GraphPanel::show_metric_detail(int index) {
    // The metric the table details is the graph's own, rather than one of
    // its own: they are two views of one metric, and must not disagree.
    if (index >= 0 && index < static_cast<int>(shown_metrics_.size()) && index != tabs_->currentIndex()) {
        tabs_->setCurrentIndex(index);
    }
}

void GraphPanel::on_stats_item_changed(QTableWidgetItem* item) {
    // A line's tick box in the table shows or hides it.
    if (populating_stats_ || item->column() != 0) {
        return;
    }
    const QVariant id = item->data(Qt::UserRole);
    if (id.isValid()) {
        set_visible(id.toInt(), item->checkState() == Qt::Checked);
        // Not the table: refreshing it would replace this item while it is
        // still being changed.
        refresh_page_controls();
    }
}

void GraphPanel::add_run(const Run& run) {
    if (add_series(run)) {
        series_changed();
    }
}

void GraphPanel::add_runs(const std::vector<Run>& runs) {
    bool changed = false;
    for (const Run& run : runs) {
        changed = add_series(run) || changed;
    }
    if (changed) {
        series_changed();
    }
}

bool GraphPanel::add_series(const Run& run) {
    // Adds or updates a line; whether anything changed. A line showing this
    // very result under this label is left alone: the window replaces a
    // result to change it, never edits it, and drawing every line again at
    // each visit to the tab would take 0.7 s with six two-hour videos.
    std::string identity = run.identity;
    if (identity.empty()) {
        // Without a row's identity, one line per test video (its path resolved
        // once: resolved_paths.h).
        identity = "path:" + platform::path_text(resolved_path(run.result->distorted));
    }
    // A test video scored without the film grain its stream asks for says so:
    // its scores are not those of the video viewers see. A film grain twin's
    // name ("film [without film grain]") says so already.
    const QString name = run.label.isEmpty() ? text_of(run.result->distorted.stem()) : run.label;
    const QString label = effective_film_grain(run.result->distorted_info).scoring == GrainScoring::without &&
                                  !name.endsWith(QString::fromUtf8(film_grain_variant_suffix(false)))
                              ? app::tr("{name} (without film grain)", {{"name", name}})
                              : name;
    // A resolution test's or a direction companion's made-up path: the
    // colour of the video it is.
    const std::filesystem::path path = color_path(*run.result);
    const VideoLook look = colors_->look_for(path);
    for (auto& [id, existing] : entries_) {
        if (existing.identity != identity) {
            continue;
        }
        if (existing.result == run.result && existing.label == label) {
            return false;
        }
        if (VideoColors::path_key(color_path(*existing.result)) != VideoColors::path_key(path)) {
            existing.color = look.color;
            existing.dash = look.dash;
        }
        existing.result = run.result;
        existing.label = label;
        existing.name = name;
        existing.means = metric_means(*run.result);
        existing.identical = identical_frame_counts(*run.result);
        existing.drawn = false;  // drawn again on the pages by refresh_view
        return true;
    }
    const int id = next_id_++;
    SeriesEntry entry{run.result, label, look.color, true, identity, metric_means(*run.result),
                      identical_frame_counts(*run.result)};
    entry.name = name;
    entry.dash = look.dash;
    entries_.emplace(id, std::move(entry));
    return true;
}

void GraphPanel::series_changed() {
    // The lines' order and names at once, as runs() gives them; the view
    // that shows them may wait.
    apply_order();
    refresh_shown_names();
    view_changed();
    emit lines_changed();
}

void GraphPanel::view_changed() {
    view_stale_ = true;
    if (isVisible()) {
        refresh_view();
    }
}

void GraphPanel::refresh_view() {
    // Hidden, the tab leaves all of this for when it is shown: at start-up,
    // each saved result found laid the table out again and sized every
    // page's readout for every line (more than a fifth of the window's
    // start-up with 41 videos).
    if (!view_stale_) {
        return;
    }
    view_stale_ = false;
    for (const auto& [key, page] : pages_) {
        const MetricPage::Batch batch(*page);
        for (const auto& [id, entry] : entries_) {
            if (entry.drawn) {
                page->set_label(id, shown_label(entry));
            } else {
                page->set_curve(id, entry);
            }
        }
    }
    for (auto& [id, entry] : entries_) {
        entry.drawn = true;
    }
    // After the lines: a page this builds draws every line itself.
    select_available_metric();
    refresh_stats_table();
    refresh_page_controls();
    // A readout shown tells the lines as they are now, a line added or given
    // new scores too, as it does a line ticked on (set_visible).
    for (const auto& [key, page] : pages_) {
        page->refresh_readout(entries_);
    }
}

void GraphPanel::showEvent(QShowEvent* event) {
    QWidget::showEvent(event);
    refresh_view();
}

void GraphPanel::set_order(std::vector<std::string> identities) {
    order_ = std::move(identities);
    if (apply_order()) {
        view_changed();
    }
}

bool GraphPanel::apply_order() {
    // The lines given new ids in the order wanted, as every page and the
    // table go by id; whether any moved.
    std::map<std::string, std::size_t> position;
    for (std::size_t index = 0; index < order_.size(); ++index) {
        position.emplace(order_[index], index);
    }
    std::vector<int> wanted;
    for (const auto& [id, entry] : entries_) {
        wanted.push_back(id);
    }
    const auto place = [&](int id) {
        const auto found = position.find(entries_.at(id).identity);
        return std::pair(found == position.end() ? order_.size() : found->second, id);
    };
    if (std::is_sorted(wanted.begin(), wanted.end(), [&](int a, int b) { return place(a) < place(b); })) {
        return false;
    }
    std::stable_sort(wanted.begin(), wanted.end(), [&](int a, int b) { return place(a) < place(b); });
    std::map<int, int> renumbered;
    std::map<int, SeriesEntry> entries;
    for (const int old : wanted) {
        renumbered.emplace(old, next_id_);
        entries.emplace(next_id_++, std::move(entries_.at(old)));
    }
    entries_ = std::move(entries);
    for (const auto& [key, page] : pages_) {
        page->renumber(renumbered);
    }
    return true;
}

bool GraphPanel::remove_by_path(const std::filesystem::path& distorted) {
    // A test video's line, when its row goes: left, it would show a
    // comparison just discarded, with no row to remove it from.
    for (const auto& [id, entry] : entries_) {
        if (same_path(entry.result->distorted, distorted)) {
            remove_runs({id});
            return true;
        }
    }
    return false;
}

bool GraphPanel::remove_by_identity(const std::string& identity) {
    for (const auto& [id, entry] : entries_) {
        if (entry.identity == identity) {
            remove_runs({id});
            return true;
        }
    }
    return false;
}

void GraphPanel::remove_by_identities(const std::vector<std::string>& identities,
                                      const std::vector<std::filesystem::path>& paths) {
    // remove_by_identity for each, or for one not found remove_by_path for
    // the path beside it (a line added by path). The table, the frame range
    // and the pages brought up to date once: one at a time, three hundred
    // lines would take 12 s.
    std::map<std::string, int> by_identity;
    for (const auto& [id, entry] : entries_) {
        by_identity.emplace(entry.identity, id);
    }
    std::vector<int> chosen;
    for (std::size_t i = 0; i < identities.size(); ++i) {
        std::optional<int> id;
        if (const auto found = by_identity.find(identities[i]); found != by_identity.end()) {
            id = found->second;
        } else if (i < paths.size()) {
            for (const auto& [candidate, entry] : entries_) {
                if (std::find(chosen.begin(), chosen.end(), candidate) == chosen.end() &&
                    same_path(entry.result->distorted, paths[i])) {
                    id = candidate;
                    break;
                }
            }
        }
        if (id && std::find(chosen.begin(), chosen.end(), *id) == chosen.end()) {
            chosen.push_back(*id);
        }
    }
    remove_runs(chosen);
}

void GraphPanel::remove_runs(const std::vector<int>& series_ids) {
    std::vector<int> removed;
    for (const int id : series_ids) {
        const auto found = entries_.find(id);
        if (found == entries_.end()) {
            continue;
        }
        entries_.erase(found);
        removed.push_back(id);
    }
    if (removed.empty()) {
        return;
    }
    const bool none_left = entries_.empty();
    if (none_left) {
        frame_controls_->forget_range();  // a range of frames of no video
    }
    for (const auto& [key, page] : pages_) {
        page->remove_curves(removed);
        if (none_left) {
            page->set_selected_frames(std::nullopt);
        }
    }
    refresh_shown_names();
    view_changed();
    emit lines_changed();
}

void GraphPanel::set_video_name_rule(const VideoNameRule& rule) {
    name_rule_ = rule;
    refresh_shown_names();
    view_changed();
}

void GraphPanel::refresh_shown_names() {
    std::vector<QString> names;
    names.reserve(entries_.size());
    for (const auto& [id, entry] : entries_) {
        names.push_back(entry.name.isEmpty() ? entry.label : entry.name);
    }
    const std::vector<QString> shown = shown_video_names(names, name_rule_);
    std::size_t index = 0;
    for (auto& [id, entry] : entries_) {
        const QString& name = shown[index++];
        // The film grain note kept: it is not a part of the name.
        entry.shown = entry.name.isEmpty() || entry.label == entry.name
                          ? name
                          : app::tr("{name} (without film grain)", {{"name", name}});
    }
}

void GraphPanel::set_series_visible(int series_id, bool visible) {
    set_visible(series_id, visible);
    refresh_stats_table();
    refresh_page_controls();
}

void GraphPanel::set_visible(int series_id, bool visible) {
    const auto found = entries_.find(series_id);
    if (found == entries_.end() || found->second.visible == visible) {
        return;
    }
    found->second.visible = visible;
    for (const auto& [key, page] : pages_) {
        page->set_visible(series_id, visible);
        page->refresh_readout(entries_);
    }
}

void GraphPanel::refresh_theme() { view_changed(); }

void GraphPanel::refresh_stats_table() {
    const WidthsHeld held(*stats_table_->horizontalHeader());
    // A row per line (shown or not: the table is the list of lines, and a
    // hidden one needs its row to be ticked again), the mean of every metric
    // with a tab, and the selected metric's statistics.
    populating_stats_ = true;
    setup_stats_table();
    const MetricDefinition& metric = current_metric();
    const MetricPage* page = pages_.at(std::string(metric.key));
    const auto number_item = [](const QString& text) {
        // Right-aligned in a monospaced face: near-equal numbers (SSIM's
        // 0.9938 against 0.9699) differ in digits that line up.
        auto* item = new QTableWidgetItem(text);
        item->setTextAlignment(Qt::AlignRight | Qt::AlignVCenter);
        item->setFont(QFont(QString::fromLatin1(number_font_family), QFont().pointSize()));
        return item;
    };
    // A frame range's statistics (issue #17), or the whole video's.
    const std::optional<std::pair<int, int>> range = selected_frames();
    stats_table_->setRowCount(static_cast<int>(entries_.size()));
    std::set<std::string> with_rows;  // the lines of Videos rows, which have no remove mark
    for (std::string& identity : host_.row_identities()) {
        with_rows.insert(std::move(identity));
    }
    int row = 0;
    for (const auto& [id, entry] : entries_) {
        QTableWidgetItem* name = series_name_item(entry);
        name->setData(Qt::UserRole, id);
        stats_table_->setItem(row, 0, name);
        // Every metric's mean, its page built or not: a page not yet shown
        // must not decide what the comparison says.
        for (int column = first_mean_column(); column < mean_column_end(); ++column) {
            const MetricDefinition& spec = *shown_metrics_[static_cast<std::size_t>(column - first_mean_column())];
            const std::string key(spec.key);
            const auto mean = entry.means.find(key);
            const std::optional<double> value = range ? range_mean(*entry.result, spec, *range)
                                                : (mean == entry.means.end() ? std::nullopt : mean->second);
            QTableWidgetItem* item = number_item(qt_text(spec.format_value(value)));
            const auto [identical, count] = range ? identical_in_range(*entry.result, key, *range)
                                                  : identical_in_run(*entry.result, key, entry.identical);
            if (identical > 0) {
                item->setToolTip(infinite_frames_text(spec, identical, count));
            }
            if (range && spec.kind == MetricKind::sequence && entry.result->has_metric(key)) {
                item->setToolTip(app::tr("{label} scores whole videos only: it has no score for part of one.",
                                         {{"label", qt_text(spec.label)}}));
            }
            const bool selected = spec.key == metric.key;
            item->setBackground(selected ? theme::selected_column() : theme::color("mean_tint"));
            if (selected) {
                QFont font = item->font();
                font.setBold(true);
                item->setFont(font);
            } else {
                // After what the cell's own tooltip says, if anything.
                const QString click = app::tr("Click this column to show detailed {label} statistics.",
                                              {{"label", qt_text(spec.label)}});
                item->setToolTip(item->toolTip().isEmpty() ? click : item->toolTip() + "\n" + click);
            }
            stats_table_->setItem(row, column, item);
        }
        const int detail_start = mean_column_end();
        std::vector<QString> cells;
        if (const MetricCurve* curve = page->curve(id)) {
            // At the metric's own precision (SSIM's whole range is 0-1); the
            // mean has its own column.
            const std::vector<QString> stats =
                statistics_cells(range ? stats_of(scores_in_range(*curve, *range), metric) : curve->stats, metric);
            cells.assign(stats.begin() + 1, stats.end());
        } else {
            cells.assign(static_cast<std::size_t>(stats_table_->columnCount() - detail_start - 1), QString());
        }
        for (std::size_t i = 0; i < cells.size(); ++i) {
            // Bold as the selected metric's mean is: they are its statistics,
            // set apart from the other metrics' means.
            QTableWidgetItem* item = number_item(cells[i]);
            QFont font = item->font();
            font.setBold(true);
            item->setFont(font);
            stats_table_->setItem(row, detail_start + static_cast<int>(i), item);
        }
        // A plain item, handled by cellClicked: a button in the cell would be
        // drawn over the first column before the widths settled.
        // Its text as the Python app's table had it; drawn by remove_marks_.
        // A line of a Videos row has none: it is hidden with its tick box,
        // and goes with its row. Its cell is there all the same, empty, so
        // the column keeps its width.
        auto* remove = new QTableWidgetItem;
        remove->setFlags(Qt::ItemIsEnabled);
        if (!with_rows.contains(entry.identity)) {
            remove->setText(QStringLiteral("✕"));
            remove->setToolTip(app::tr("Remove {label} from the graph", {{"label", entry.label}}));
            remove->setData(Qt::AccessibleTextRole, remove->toolTip());
        }
        stats_table_->setItem(row, stats_table_->columnCount() - 1, remove);
        ++row;
    }
    populating_stats_ = false;
    cap_panel_heights();
}

// -------------------------------------------------------------- exports

std::vector<GraphPanel::ShownStats> GraphPanel::shown_stats() {
    const MetricDefinition& metric = current_metric();
    const MetricPage* page = pages_.at(std::string(metric.key));
    // The table's statistics: of a frame range when one is chosen (issue #17).
    const std::optional<std::pair<int, int>> range = selected_frames();
    std::vector<ShownStats> shown;
    for (const auto& [id, curve] : page->curves()) {
        const auto entry = entries_.find(id);
        if (!curve.visible || entry == entries_.end()) {
            continue;
        }
        std::optional<double> whole;
        if (metric.kind == MetricKind::sequence && !range) {
            // No whole-video score for part of a video.
            if (const auto overall = entry->second.means.find(std::string(metric.key));
                overall != entry->second.means.end()) {
                whole = overall->second;
            }
        }
        shown.push_back(
            {&entry->second, range ? stats_of(scores_in_range(curve, *range), metric) : curve.stats, whole});
    }
    return shown;
}

ExportTable GraphPanel::export_table() {
    // The exported image's table: its headings, and (label, look, cells)
    // for each line drawn on the chart.
    const MetricDefinition& metric = current_metric();
    const std::vector<ShownStats> shown = shown_stats();
    if (shown.empty()) {
        return {};
    }
    // The statistics' own names, in English as in the Python app's image.
    std::vector<QString> headers{app::tr("Series"), "Mean", "Median", "StDev", "Min", "Max"};
    for (const char* share : tail_shares) {
        headers.push_back(QString::fromLatin1(share) + (worst_is_high(metric) ? " High" : " Low"));
    }
    // The metric's bands, not the first line's: a line with no scored frame
    // has none.
    for (const Threshold& threshold : metric.thresholds) {
        headers.push_back(threshold_label(threshold));
    }
    const bool per_video = metric.kind == MetricKind::sequence;
    if (per_video) {
        // The first statistic would be the mean of the seconds, which is not
        // CVVDP's score: the whole video's JOD takes its place.
        headers[1] = app::tr("Whole video");
    }
    std::vector<std::tuple<QString, VideoLook, std::vector<QString>>> rows;
    for (const ShownStats& line : shown) {
        std::vector<QString> cells = statistics_cells(line.stats, metric);
        if (per_video) {
            cells[0] = qt_text(metric.format_value(line.whole));
        }
        rows.emplace_back(line.entry->label, VideoLook{.color = line.entry->color, .dash = line.entry->dash},
                          std::move(cells));
    }
    return {std::move(headers), std::move(rows)};
}

QString GraphPanel::export_title() const {
    const MetricDefinition& metric = current_metric();
    QString title = app::tr("{label} vs time", {{"label", qt_text(metric.label)}});
    if (metric.can_be_infinite()) {
        title += app::tr(" — ∞ plotted at {db:g} dB (display only)", {{"db", infinity_plot_db}});
    }
    if (const std::optional<std::pair<int, int>> frames = selected_frames()) {
        title += app::tr(" — frames {first} to {last}", {{"first", frames->first}, {"last", frames->second}});
    }
    return title;
}

QPixmap GraphPanel::render_export_image(const QString& title) {
    // The chart with its title, and the lines' statistics keyed by colour.
    refresh_view();  // drawn while the tab is hidden too (the tab bar's Export panel)
    return export_image(pages_.at(std::string(current_metric().key))->chart(), title.isEmpty() ? export_title() : title,
                        export_table(), font(), exports_.export_colours());
}

QPixmap GraphPanel::render_export_image(const std::string& key, const std::vector<std::string>& identities,
                                        QSize size) {
    // Only a metric with a tab: one a line has scores of (scored_metrics).
    refresh_view();  // drawn while the tab is hidden too (graph_bundle.h)
    const auto metric = std::find_if(shown_metrics_.begin(), shown_metrics_.end(),
                                     [&key](const MetricDefinition* each) { return each->key == key; });
    if (metric == shown_metrics_.end()) {
        return {};
    }
    const int shown_page = tabs_->currentIndex();
    tabs_->setCurrentIndex(static_cast<int>(metric - shown_metrics_.begin()));  // builds the page when first shown
    std::map<int, bool> was_visible;
    for (const auto& [id, entry] : entries_) {
        was_visible[id] = entry.visible;
    }
    for (const auto& [id, visible] : was_visible) {
        set_visible(id, identities.empty() || std::find(identities.begin(), identities.end(),
                                                        entries_.at(id).identity) != identities.end());
    }
    ChartWidget& chart = pages_.at(key)->chart();
    const QSize own = chart.size();
    chart.resize(size);
    QPixmap image = render_export_image();
    chart.resize(own);
    for (const auto& [id, visible] : was_visible) {
        set_visible(id, visible);
    }
    tabs_->setCurrentIndex(shown_page);
    return image;
}

std::vector<std::string> GraphPanel::scored_metrics() const {
    std::vector<std::string> keys;
    for (const MetricDefinition* metric : shown_metrics()) {
        const std::string key(metric->key);
        if (std::any_of(entries_.begin(), entries_.end(),
                        [&key](const auto& item) { return item.second.result->has_metric(key); })) {
            keys.push_back(key);
        }
    }
    return keys;
}

std::string saved_run_identity(const std::filesystem::path& file) {
    std::error_code error;
    const std::filesystem::path resolved =
        std::filesystem::weakly_canonical(std::filesystem::absolute(file, error), error);
    return "saved-file:" + platform::path_text(resolved);
}

void GraphPanel::on_add_saved_run() {
    // A saved run's line.
    const QString chosen = dialogs.open_file(
        app::tr("Import run file"),
        app::tr("Run files (*{suffix})",
                {{"suffix", QString::fromUtf8(result_suffix.data(), static_cast<int>(result_suffix.size()))}}));
    if (chosen.isEmpty()) {
        return;
    }
    const std::filesystem::path path = path_of(chosen);
    try {
        auto [result, label] = load_run(path);
        add_run({std::make_shared<const ComparisonResult>(std::move(result)), QString::fromStdString(label),
                 saved_run_identity(path)});
    } catch (const RunFileError& error) {
        exports_.notify_failed(app::tr("Not imported: {file}", {{"file", QFileInfo(chosen).fileName()}}),
                               tr_message(QString::fromStdString(error.what())));
    }
}

QString GraphPanel::export_stem() const {
    // Named after the test video whose line it shows (its label, as the line
    // is named), or after the reference when the lines are of several.
    const std::string key(current_metric().key);
    const SeriesEntry* first = nullptr;
    int lines = 0;
    for (const auto& [id, entry] : entries_) {  // in the order shown
        if (entry.visible && entry.result->has_metric(key)) {
            first = first ? first : &entry;
            ++lines;
        }
    }
    return !first ? QStringLiteral("comparison") : lines == 1 ? first->label : text_of(first->result->source.stem());
}

QString GraphPanel::statistics_stem() const {
    return export_stem() + "_" + QString::fromStdString(std::string(current_metric().key)) + "_statistics";
}

std::string GraphPanel::statistics_text(bool json) {
    const MetricDefinition& metric = current_metric();
    const std::string key(metric.key);
    std::string text;
    if (json) {
        // As the per-frame scores' JSON: the columns, then a list a row. The
        // columns are keys, not the table's translated headings: "label",
        // "mean" ("score", the whole video's, for a per-video metric), the
        // score summary's statistics, then the score bands; the cells
        // numbers (json_number), null where a line has no scored frame.
        using Json = nlohmann::ordered_json;
        const bool per_video = metric.kind == MetricKind::sequence;
        Json columns = Json::array({"label", per_video ? "score" : "mean"});
        for (const std::string& stat : score_stat_keys()) {
            columns.push_back(stat);
        }
        for (const Threshold& threshold : metric.thresholds) {
            columns.push_back(threshold_label(threshold).toStdString());
        }
        Json list = Json::array();
        for (const ShownStats& line : shown_stats()) {
            const bool scored = line.stats.count > 0;
            const std::optional<double> first = per_video ? line.whole
                                                : scored  ? std::optional<double>(line.stats.mean)
                                                          : std::nullopt;
            Json row = Json::array({line.entry->label.toStdString(), json_number(first)});
            for (const std::string& stat : score_stat_keys()) {
                row.push_back(scored ? json_number(score_stat(line.stats, stat)) : Json(nullptr));
            }
            for (std::size_t band = 0; band < metric.thresholds.size(); ++band) {
                row.push_back(scored && band < line.stats.thresholds.size()
                                  ? json_number(line.stats.thresholds[band].percentage)
                                  : Json(nullptr));
            }
            list.push_back(std::move(row));
        }
        const std::optional<std::pair<int, int>> range = selected_frames();
        nlohmann::ordered_json frames = nullptr;
        if (range) {
            frames = {{"first_frame", range->first}, {"last_frame", range->second}};
        }
        text = python_json_dumps(nlohmann::ordered_json{
                   {"metric", key}, {"frames", frames}, {"columns", columns}, {"rows", list}}) +
               "\n";
    } else {
        const auto [headers, rows] = export_table();
        const auto line = [](const std::vector<QString>& shown) {
            std::vector<std::string> cells;
            for (const QString& cell : shown) {
                cells.push_back(cell.toStdString());
            }
            return csv_line(cells);
        };
        text = line(headers);
        for (const auto& [label, colour, cells] : rows) {
            std::vector<QString> shown{label};
            append(shown, cells);
            text += line(shown);
        }
    }
    return text;
}

void GraphPanel::export_statistics(bool json) {
    if (export_table().second.empty()) {
        return;
    }
    const QString suggested = suggested_file_name(statistics_stem(), json ? ".json" : ".csv");
    const QString path = dialogs.save_file(app::tr("Export statistics"), suggested,
                                           json ? app::tr("JSON file (*.json)") : app::tr("CSV file (*.csv)"));
    if (path.isEmpty()) {
        return;
    }
    const std::string text = statistics_text(json);
    report_to(exports_.reporter(), save_as(path, [&text](const QString& out) { return write_export_file(out, text); }));
}

void GraphPanel::save_statistics() {
    if (export_table().second.empty()) {
        return;
    }
    const QuickSaves saves = exports_.quick_saves();
    saves.save_in_export_folder(
        data_files(statistics_stem(), saves.data_formats(),
                   [this](const std::string& format) { return statistics_text(format == "json"); }),
        exports_.reporter());
}

bool GraphPanel::shown_graph() const {
    const auto page = pages_.find(std::string(current_metric().key));
    return page != pages_.end() && page->second->chart().has_data();
}

QString GraphPanel::png_name() const {
    return suggested_file_name(export_stem() + "_" + QString::fromStdString(std::string(current_metric().key)), ".png");
}

void GraphPanel::save_graph() {
    // The graph as PNG alone (issue #261): the difference the band shows is
    // the Save as... menu's own item (on_export_difference).
    if (!shown_graph()) {
        return;
    }
    exports_.quick_saves().save_in_export_folder({image_file(png_name(), [this] { return render_export_image(); })},
                                                 exports_.reporter());
}

void GraphPanel::on_export_png() {
    const std::optional<QString> title = ask_graph_title(dialogs, app::tr("Export graph"), export_title());
    if (!title) {
        return;
    }
    const QString path = dialogs.save_file(app::tr("Export graph"), png_name(), app::tr("PNG image (*.png)"));
    report_to(exports_.reporter(), save_as(path, [this, &title](const QString& out) {
                  return write_image_file(out, render_export_image(*title).toImage());
              }));
}

void GraphPanel::on_export_difference() {
    // The difference the band shows, of the page in view: the two lines'
    // every metric, first minus second, as CSV, off the window's thread (a
    // feature-length run's is big).
    const std::optional<std::pair<int, int>> pair = difference_on_ ? shown_difference_pair() : std::nullopt;
    if (!pair) {
        return;
    }
    // The two lines' scores, held while the file is picked: a line can go
    // meanwhile (its video calculated again, another reference read).
    const std::shared_ptr<const ComparisonResult> first = entries_.at(pair->first).result;
    const std::shared_ptr<const ComparisonResult> second = entries_.at(pair->second).result;
    const QString path =
        dialogs.save_file(app::tr("Export the difference"), difference_name(*pair), app::tr("CSV file (*.csv)"));
    if (!path.isEmpty()) {
        write_difference(first, second, path);
    }
}

QString GraphPanel::difference_name(const std::pair<int, int>& pair) const {
    // Named after the two test videos, as the command line's --difference
    // names it: a line's label carries " (saved)" and the like. Two runs of
    // one video, or one with no file, keep the lines' labels.
    const SeriesEntry& first = entries_.at(pair.first);
    const SeriesEntry& second = entries_.at(pair.second);
    const std::string first_name = platform::path_text(first.result->distorted.stem());
    const std::string second_name = platform::path_text(second.result->distorted.stem());
    const bool by_video = !first_name.empty() && !second_name.empty() && first_name != second_name;
    return QString::fromStdString(
        safe_filename_stem(by_video ? difference_label(first_name, second_name)
                                    : difference_label(first.label.toStdString(), second.label.toStdString())) +
        ".csv");
}

void GraphPanel::write_difference(std::shared_ptr<const ComparisonResult> first,
                                  std::shared_ptr<const ComparisonResult> second, const QString& path) {
    // Off the window's thread (a feature-length run's is big), said on the
    // indicator once written.
    const QString description = app::tr("export {name}", {{"name", name_of(path_of(path))}});
    file_writes_->submit(
        description,
        [first = std::move(first), second = std::move(second), out = path_of(path)] {
            export_difference_csv(*first, *second, out);
        },
        [this, path, description](const QString& error) {
            report_to(exports_.reporter(),
                      error.isEmpty()
                          ? ExportOutcome{QStringList{path}, {}, {}}
                          : ExportOutcome{{},
                                          tr_message(error),
                                          app::tr("Could not {description}: {error}",
                                                  {{"description", description}, {"error", tr_message(error)}})});
        });
}

std::optional<std::pair<int, int>> GraphPanel::shown_difference_pair() const {
    const auto page = pages_.find(std::string(current_metric().key));
    return page == pages_.end() ? std::nullopt : page->second->lines().difference_pair();
}

std::vector<std::string> GraphPanel::selected_identities() {
    refresh_view();  // the table's rows as the lines are now
    std::set<int> rows;
    for (const QModelIndex& index : stats_table_->selectionModel()->selectedIndexes()) {
        rows.insert(index.row());
    }
    std::vector<std::string> identities;
    for (const int row : rows) {
        if (const QTableWidgetItem* item = stats_table_->item(row, 0)) {
            const auto entry = entries_.find(item->data(Qt::UserRole).toInt());
            if (entry != entries_.end()) {
                identities.push_back(entry->second.identity);
            }
        }
    }
    return identities;
}

void GraphPanel::fill_stats_menu(QMenu& menu, int row, StatsMenu& items) const {
    // The archive of the clicked line's video first, as the Videos table's
    // menu has it, where the window can export it on its own (not a line of
    // a saved run loaded), of what Settings' Exports include and named
    // after it; then the quick grabs. Every video's archive is the tab
    // bar's Export panel's.
    if (const QTableWidgetItem* item = stats_table_->item(row, 0)) {
        const auto entry = entries_.find(item->data(Qt::UserRole).toInt());
        if (entry != entries_.end()) {
            items.identity = entry->second.identity;
        }
    }
    const std::vector<std::string> chosen = host_.export_items();
    const bool anything = !export_contents(chosen).isEmpty();
    if (!items.identity.empty() && host_.video_exportable(items.identity)) {
        items.this_video = menu.addAction(export_action_text(ExportScope::this_video, chosen));
        items.this_video->setEnabled(anything);
    }
    add_quick_grabs(menu, items, false, true);
}

void GraphPanel::add_quick_grabs(QMenu& menu, StatsMenu& items, bool graph, bool statistics) const {
    // What the page shows: offered where it shows something.
    const auto page = pages_.find(std::string(current_metric().key));
    const bool shown = page != pages_.end() && page->second->chart().has_data();
    if (!shown) {
        return;
    }
    if (!menu.isEmpty()) {
        menu.addSeparator();
    }
    if (graph) {
        items.graph = menu.addAction(app::tr("Graph as PNG..."));
    }
    if (statistics) {
        items.statistics_csv = menu.addAction(app::tr("Statistics as CSV..."));
        items.statistics_json = menu.addAction(app::tr("Statistics as JSON..."));
    }
    if (difference_on_ && shown_difference_pair()) {
        // What the band shows, which no export of Settings' includes.
        items.difference = menu.addAction(app::tr("Difference as CSV..."));
    }
}

void GraphPanel::connect_menu(const StatsMenu& items) {
    if (items.this_video != nullptr) {
        connect(items.this_video, &QAction::triggered, this,
                [this, identity = items.identity] { emit video_export_requested(identity); });
    }
    if (items.graph != nullptr) {
        connect(items.graph, &QAction::triggered, this, [this] { on_export_png(); });
    }
    if (items.statistics_csv != nullptr) {
        connect(items.statistics_csv, &QAction::triggered, this, [this] { export_statistics(false); });
    }
    if (items.statistics_json != nullptr) {
        connect(items.statistics_json, &QAction::triggered, this, [this] { export_statistics(true); });
    }
    if (items.difference != nullptr) {
        connect(items.difference, &QAction::triggered, this, [this] { on_export_difference(); });
    }
}

void GraphPanel::fill_graph_menu(QMenu& menu, MetricPage& page, const QPoint& position, StatsMenu& items) {
    // The frame the readout reports there, as the pointer reads the chart
    // (ChartWidget::report_hover), over the band too. A line Video Compare
    // does not have (a saved line, a results file's) is offered as well:
    // show_in_video_compare says why it cannot be shown.
    const ChartWidget& chart = page.chart();
    std::vector<std::pair<const SeriesEntry*, int>> frames;
    if (const std::optional<double> keys_at = chart.keys_menu_time()) {
        // The keys' menu: the frame at their cursor, as their readout reports
        // it (the keys' infinite height, find_hover_index). A time read back
        // from the menu's pixel could be a frame or more off when frames are
        // narrower than a pixel (frame 1499 for 1500 on a long video).
        frames = page.frames_at(*keys_at, std::numeric_limits<double>::infinity(), entries_);
    } else if (chart.plot_rect().contains(position)) {
        frames = page.frames_at(chart.time_at(position.x()), chart.value_at(position.y()), entries_);
    }
    const auto add_open = [this](QMenu& into, const QString& text, std::string identity, int frame) {
        connect(into.addAction(text), &QAction::triggered, this,
                [this, identity = std::move(identity), frame] { emit video_compare_requested(identity, frame); });
    };
    if (frames.size() == 1) {
        add_open(menu, app::tr("Show frame {frame} in Video Compare", {{"frame", frames.front().second}}),
                 frames.front().first->identity, frames.front().second);
    } else if (!frames.empty()) {
        // Several lines: whose video, as the readout names them.
        QMenu* videos = menu.addMenu(app::tr("Show frame in Video Compare"));
        for (const auto& [entry, frame] : frames) {
            add_open(*videos, app::tr("{video}: frame {frame}", {{"video", shown_label(*entry)}, {"frame", frame}}),
                     entry->identity, frame);
        }
    }
    if (!frames.empty()) {
        menu.addSeparator();
    }
    add_quick_grabs(menu, items, true, false);
}

void GraphPanel::show_graph_menu(MetricPage& page, const QPoint& position) {
    // The graph's right-click: the frame there in Video Compare, the graph,
    // and the difference it shows.
    QMenu menu(this);
    StatsMenu items;
    fill_graph_menu(menu, page, position, items);
    if (menu.isEmpty()) {
        return;
    }
    connect_menu(items);
    menu.exec(page.chart().mapToGlobal(position));
}

void GraphPanel::show_stats_menu(const QPoint& position) {
    QMenu menu(this);
    StatsMenu items;
    fill_stats_menu(menu, stats_table_->rowAt(position.y()), items);
    if (menu.isEmpty()) {
        return;
    }
    connect_menu(items);
    menu.exec(stats_table_->viewport()->mapToGlobal(position));
}

std::vector<GraphPanel::Run> GraphPanel::runs() const {
    std::vector<Run> runs;
    for (const auto& [id, entry] : entries_) {
        runs.push_back({entry.result, entry.label, entry.identity, entry.shown});
    }
    return runs;
}

}  // namespace vml::app
