#include "graph_panel.h"

#include <QApplication>
#include <QButtonGroup>
#include <QCheckBox>
#include <QFileInfo>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QMenu>
#include <QPixmap>
#include <QPointer>
#include <QPushButton>
#include <QSplitter>
#include <QTabBar>
#include <QVBoxLayout>

#include <algorithm>
#include <limits>
#include <set>
#include <utility>

#include "chart.h"
#include "export_image.h"
#include "file_writes.h"
#include "formatting.h"
#include "keyboard.h"
#include "label_widgets.h"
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
#include "vml/metric_presentation.h"
#include "vml/csv_rows.h"
#include "vml/export_csv.h"
#include "vml/python_json.h"
#include "vml/results_summary.h"
#include "vml/run_file.h"
#include "vml/score_summary.h"
#include "vml/stats.h"

// Use app::tr() explicitly because inside a Q_OBJECT class, bare tr() resolves to Qt's QObject::tr().
namespace vml::app {

namespace {

// Metric-specific explanatory notes displayed below the graph.
const char* const infinity_note =
    N_("{label}: ∞ is plotted at {db:g} dB; stored scores and statistics retain infinity.");
const char* const cvvdp_note =
    N_("CVVDP: the curve is the JOD of each second, plotted at the middle of the second; the CVVDP column is the "
       "whole video's JOD, which is not the mean of its seconds. Median to Max describe the seconds.");

// Computes the summary figure for one series and metric (full run or selected frame range).
StatisticsTable::Figure figure_of(const SeriesEntry& entry, const MetricDefinition& metric,
                                  const std::optional<std::pair<int, int>>& frames) {
    const auto& results = entry.result->metric_results;
    const auto summary = frames ? range_summary(*entry.result, metric, *frames) : results.summary(metric.key);
    return {summary.score, summary.identical, summary.frames,
            frames && metric.kind == MetricKind::sequence && results.has(metric.key)};
}

// Clears the Y-axis label and sets a generic accessible name when no metric is scored yet.
void unname_chart(ChartWidget& chart) {
    chart.set_y_axis_label(QString());
    chart.setAccessibleName(app::tr("Graph"));
}

}  // namespace

GraphPanel::GraphPanel(VideoColors* colors, WriteQueue& writes, PanelExports& exports, Host& host, QWidget* parent)
    : QWidget(parent), exports_(exports), host_(host), colors_(colors) {
    dialogs = standard_dialogs(this);
    // Reorder metric tabs and table columns when the user changes metric order.
    connect(&metric_order_signal(), &MetricOrderSignal::changed, this, [this] {
        if (!entries_.empty()) {
            view_changed();
        }
    });
    connect(colors_, &VideoColors::looks_changed, this, [this] { on_video_looks_changed(); });
    // Created before metric pages so build_page() can read its initial range.
    frame_controls_ = new FrameControls;
    connect(frame_controls_, &FrameControls::frame_requested, this, [this](int frame) { on_frame_requested(frame); });
    connect(frame_controls_, &FrameControls::range_changed, this, [this](bool finished) { on_range_changed(finished); });
    // Frame/time conversion uses the active page's first visible curve.
    frame_controls_->set_timeline(FrameControls::Timeline{
        [this](int frame) -> std::optional<double> {
            const MetricPage* page = current_page();
            return page == nullptr ? std::nullopt : page->lines().time_of_frame(frame);
        },
        [this](double seconds, bool at_or_after) -> std::optional<int> {
            const MetricPage* page = current_page();
            return page == nullptr ? std::nullopt : page->lines().frame_at_time(seconds, at_or_after);
        }});
    // Write large CSV/JSON exports on the background WriteQueue to keep the UI responsive.
    file_writes_ = new FileWrites(writes, this);

    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(0, 0, 0, 0);
    // Match the 9 px outer margins of other tabs in VML Modern so cards align cleanly.
    theme::modern_margins(this, QMargins(9, 9, 9, 9));

    QWidget* stats_card = build_statistics_card();
    build_metric_tabs();
    root->insertWidget(0, build_metric_bar());
    QWidget* graph_card = build_graph_card();
    graph_card->setMinimumHeight(180);
    auto* split = new QSplitter(Qt::Vertical);
    split->setObjectName(QStringLiteral("graphSplitter"));
    split->setChildrenCollapsible(false);
    split->setHandleWidth(8);
    split->addWidget(stats_card);
    split->addWidget(graph_card);
    split->setStretchFactor(0, 0);
    split->setStretchFactor(1, 1);
    root->addWidget(split, 1);
    show_metric_names(false);  // Nothing scored yet.
    // Match visual top-to-bottom reading order despite the metric bar being inserted after construction.
    QWidget::setTabOrder(metric_pills_, stats_metrics_first_);
    QWidget::setTabOrder(stats_metrics_first_, stats_beside_metric_);
    QWidget::setTabOrder(stats_beside_metric_, stats_save_);
    QWidget::setTabOrder(stats_save_, stats_table_);
    QWidget::setTabOrder(stats_table_, graph_save_);
    root->addWidget(build_action_bar());

    metric_hint_ = new ElidedLabel;
    metric_hint_->set_text(app::tr("Calculate metrics or import a run file to view graphs."));
    root->addWidget(metric_hint_);

    stats_table_->show_columns(table_columns());
    refresh_stats_hint();
}

GraphPanel::~GraphPanel() = default;

QWidget* GraphPanel::build_statistics_card() {
    // Shared series/statistics table above the metric charts (capped at ~4 visible
    // rows before scrolling so the chart retains vertical space).
    auto* top = new QGroupBox;
    auto* top_layout = new QVBoxLayout(top);
    auto* top_title = title_label(app::tr("Series and statistics"));
    stats_hint_ = new ElidedLabel;
    theme::style(stats_hint_, "color: {muted};");
    // Quick-save button for statistics in configured data formats (issue #224).
    stats_save_ = new SaveButton(app::tr("Save statistics"), SaveKind::data);
    exports_.describe_data_save(*stats_save_, app::tr("the statistics shown"), [this] { return shown_graph(); });
    stats_save_->save = [this] {
        // save_data formats each requested file here, before queuing the writes.
        auto render = [this, lines = std::optional<std::vector<LineStatistics>>{}](const std::string& format) mutable {
            if (!lines) lines = shown_stats();
            return statistics_text(*lines, format == "json");
        };
        exports_.save_data(statistics_stem(), std::move(render));
    };
    stats_save_->save_as = [this](QMenu& menu) { add_statistics_items(menu); };
    // Segmented switch choosing where detailed statistics columns sit in the table.
    stats_metrics_first_ = new QPushButton(app::tr("Metrics first"));
    stats_beside_metric_ = new QPushButton(app::tr("Stats beside metric"));
    stats_metrics_first_->setObjectName(QStringLiteral("statsMetricsFirst"));
    stats_beside_metric_->setObjectName(QStringLiteral("statsBesideMetric"));
    stats_metrics_first_->setToolTip(
        app::tr("Show all metric averages side by side on the left, with the selected metric's detailed statistics "
                "at the end."));
    stats_beside_metric_->setToolTip(
        app::tr("Place the selected metric's detailed statistics right next to that metric's column."));
    auto* layout_segments = new QWidget;
    theme::set_role(layout_segments, "segments");
    auto* segments_layout = new QHBoxLayout(layout_segments);
    segments_layout->setContentsMargins(3, 3, 3, 3);
    segments_layout->setSpacing(2);
    auto* placement_group = new QButtonGroup(top);
    for (QPushButton* choice : {stats_metrics_first_, stats_beside_metric_}) {
        choice->setCheckable(true);
        placement_group->addButton(choice);
        segments_layout->addWidget(choice);
    }
    stats_metrics_first_->setChecked(true);
    connect(stats_beside_metric_, &QPushButton::toggled, this, [this](bool beside) {
        if (details_beside_metric_ == beside) {
            return;
        }
        details_beside_metric_ = beside;
        stats_table_->show_columns(table_columns());
    });

    auto* hint_row = new QHBoxLayout;
    hint_row->addWidget(top_title, 0, Qt::AlignVCenter);
    hint_row->addSpacing(8);
    hint_row->addWidget(layout_segments, 0, Qt::AlignVCenter);
    hint_row->addSpacing(12);
    hint_row->addWidget(stats_hint_, 1, Qt::AlignVCenter);
    hint_row->addWidget(stats_save_, 0, Qt::AlignVCenter);
    top_layout->addLayout(hint_row);
    stats_table_ = new StatisticsTable;
    stats_table_->setAccessibleName(app::tr("Series and statistics"));
    connect(stats_table_, &StatisticsTable::metric_clicked, this, &GraphPanel::show_metric_detail);
    connect(stats_table_, &StatisticsTable::look_clicked, this, &GraphPanel::choose_video_color);
    connect(stats_table_, &StatisticsTable::remove_clicked, this, [this](int line) {
        if (const auto entry = entries_.find(line); entry != entries_.end() && removable(entry->second.identity)) {
            remove_runs({line});
        }
    });
    connect(stats_table_, &StatisticsTable::line_ticked, this, [this](int line, bool ticked) {
        set_visible(line, ticked);
        // Do not rebuild stats_table_ here: the checkbox item is still finishing its toggle.
        refresh_page_controls();
    });
    connect(stats_table_, &QWidget::customContextMenuRequested, this,
            [this](const QPoint& position) { show_stats_menu(position); });
    top_layout->addWidget(stats_table_, 1);
    return top;
}

void GraphPanel::build_metric_tabs() {
    // One lazy tab per scored metric (initially just the preferred metric);
    // pages are built on first view to avoid allocating unused chart pixmaps.
    tabs_ = new QuietTabWidget;
    pass_ctrl_tab_up(tabs_);  // Ctrl+Tab switches top-level tabs; Ctrl+PgUp/PgDn switches metrics.
    theme::set_role(tabs_, "segmented");
    // Hide the native tab bar and present wrapping TabPills instead so no metric name is clipped.
    tabs_->tabBar()->hide();
    // Exclude tabs_ and its hidden tab bar from Tab focus so focus flows cleanly to the chart.
    tabs_->tabBar()->setFocusPolicy(Qt::NoFocus);
    tabs_->setFocusPolicy(Qt::NoFocus);
    const MetricDefinition& first = *find_metric(preferred_metric_);
    shown_metrics_ = {&first};
    tabs_->addTab(build_page(first), qt_text(first.label));
    connect(tabs_, &QTabWidget::currentChanged, this, [this](int index) { on_tab_changed(index); });
    metric_pills_ = new TabPills(tabs_->tabBar());
    metric_pills_->setAccessibleName(app::tr("Metrics"));
}

QWidget* GraphPanel::build_metric_bar() {
    // Top metric selector bar (matching Worst Frames); hidden until scores exist.
    QBoxLayout* pills_row = nullptr;
    QWidget* metric_bar = theme::container("toolbar", true, &pills_row);
    metric_bar->setObjectName("graphMetricBar");
    metric_label_ = new QLabel(app::tr("Metric"));
    metric_label_->setObjectName("graphMetricLabel");
    pills_row->addWidget(metric_label_, 0);
    pills_row->addWidget(metric_pills_, 1);
    return metric_bar;
}

QWidget* GraphPanel::build_graph_card() {
    // Card containing the chart title/hint row, Save graph button, and metric tab stack.
    QBoxLayout* graph_layout = nullptr;
    QWidget* graph_card = theme::container("card", false, &graph_layout);
    graph_card->setObjectName("graphCard");
    // Direct PNG save button (no dropdown; Graph as PNG / Difference as CSV live in the context menu).
    graph_save_ = new SaveButton(app::tr("Save graph"), SaveKind::picture);
    graph_save_->why_not = [this] { return shown_graph() ? QString() : nothing_shown_text(); };
    graph_save_->describe = [] {
        return app::tr("Save {what} in the export folder.", {{"what", app::tr("this graph as PNG")}});
    };
    // Saves the graph image only (issue #261); difference CSV is exported via add_difference_item().
    graph_save_->save = [this] { exports_.save_picture(png_name(), render_export_image()); };
    // Single header row: card title, elided interaction hint, and Save graph button.
    auto* graph_title = title_label(app::tr("Graph"));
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
    graph_layout->addWidget(tabs_);
    return graph_card;
}

MetricPage* GraphPanel::build_page(const MetricDefinition& metric) {
    auto* page = new MetricPage(metric);
    page->set_readout_style(readout_style_);
    page->set_difference(difference_on_);
    page->set_selected_frames(highlighted_frames());
    connect(&page->chart(), &ChartWidget::range_dragged, this,
            [this, page](double start, double now, bool finished) { on_range_dragged(page, start, now, finished); });
    page->chart().setContextMenuPolicy(Qt::CustomContextMenu);
    connect(&page->chart(), &QWidget::customContextMenuRequested, this,
            [this, page](const QPoint& position) { show_graph_menu(*page, position); });
    if (!metrics_named_) {
        unname_chart(page->chart());  // Keep axis unnamed until at least one metric is scored.
        page->set_metric_named(false);
    }
    pages_[std::string(metric.key)] = page;
    return page;
}

void GraphPanel::show_metric_names(bool named) {
    // When no scores exist, keep the empty placeholder page unnamed so an
    // unscored metric (possibly not even selected for the run) is not advertised
    // over a blank chart (issue #320).
    const bool changed = named != metrics_named_;
    metrics_named_ = named;
    if (changed) {
        stats_table_->show_columns(table_columns());
        refresh_stats_hint();
    }
    metric_pills_->setVisible(named);
    metric_label_->setVisible(named);
    metric_label_->parentWidget()->setVisible(named);  // Hide the whole bar when empty.
    for (const auto& [key, page] : pages_) {
        if (named) {
            page->chart().set_y_axis_label(axis_title(*find_metric(key)));  // Also updates accessible name.
        } else {
            unname_chart(page->chart());
        }
        page->set_metric_named(named);
    }
}

void GraphPanel::set_run_active(bool active) {
    run_active_ = active;
    update_metric_hint();  // Switch empty-state hint to "scores arriving" while running.
}

void GraphPanel::on_tab_changed(int index) {
    // Lazily build the selected metric page and sync table/controls to it.
    if (index < 0 || index >= static_cast<int>(shown_metrics_.size())) {
        return;
    }
    build_current_page();
    if (selecting_available_metric_) {
        return;  // refresh_view updates the hint, statistics and controls after selection.
    }
    preferred_metric_ = shown_metrics_[static_cast<std::size_t>(index)]->key;
    emit metric_changed(QString::fromStdString(preferred_metric_));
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
    // Insert the lazily created chart into the Tab order right after graph_save_.
    QWidget::setTabOrder(graph_save_, &page->chart());
    // Populate with all existing runs (which only update already-built pages).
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
            page->refresh_readout();  // Re-layout if visible; keep hidden readouts hidden.
        }
    }
}

void GraphPanel::set_preferred_metric(const std::string& key) {
    preferred_metric_ = find_metric(key) != nullptr ? key : "vmaf";
    view_changed();
}

void GraphPanel::update_metric_hint() {
    // Shows a concise one-line note below the graph: either the empty-state prompt,
    // or the active metric's summary plus any special plotting notes (infinity / CVVDP).
    const MetricDefinition& metric = current_metric();
    QStringList parts;
    if (scored_metrics().empty()) {
        // Show an in-progress hint instead of prompting to start a run while one is active.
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
    // Keep a fixed one-line minimum height so the chart does not jump vertically across metric switches.
    metric_hint_->setMinimumHeight(metric_hint_->fontMetrics().height());
    metric_hint_->set_text(parts.join(QLatin1Char(' ')));
}

void GraphPanel::select_available_metric() {
    // Syncs tabs to scored_metrics() (or {preferred} if none). Selects preferred
    // if available, else the first scored metric, without overwriting preferred_metric_.
    const MetricDefinition& preferred = *find_metric(preferred_metric_);
    std::vector<const MetricDefinition*> shown = scored_metrics();
    const bool scored = !shown.empty();
    if (!scored) {
        shown.push_back(&preferred);
    }
    const auto at = std::find(shown.begin(), shown.end(), &preferred);
    const int index = at == shown.end() ? 0 : static_cast<int>(at - shown.begin());
    if (shown != shown_metrics_) {
        set_metric_tabs(std::move(shown), index);
    } else {
        selecting_available_metric_ = true;
        tabs_->setCurrentIndex(index);
        selecting_available_metric_ = false;
    }
    show_metric_names(scored);
    update_metric_hint();
}

void GraphPanel::set_metric_tabs(std::vector<const MetricDefinition*> shown, int index) {
    // Rebuilds the tab strip while retaining built pages for metrics that remain
    // and preserving keyboard focus (and focus-ring visibility) inside tabs_.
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
    tabs_->setCurrentIndex(index);
    tabs_->blockSignals(blocked);
    metric_pills_->rebuild();  // Rebuild synchronously rather than waiting for the next event loop tick.
    build_current_page();
    if (focus != nullptr && focus->isVisible()) {
        focus->setFocus(Qt::OtherFocusReason);
        if (ringed) {
            keyboard::set_focus_visible(true);
        }
    }
}

QWidget* GraphPanel::build_action_bar() {
    // Wrapping toolbar below the graph: Import run file, FrameControls, and
    // Difference toggle. Uses WrapRow so long translations or large fonts wrap
    // cleanly instead of exceeding the minimum window width.
    auto* bar = new WrapRow;
    theme::set_role(bar, "toolbar");
    FlowLayout* layout = bar->flow();
    // Imports a run file directly onto the graphs without adding a row to the Videos tab.
    auto* add_button = new QPushButton(app::tr("Import run file..."));
    add_button->setToolTip(
        app::tr("Loads a previously exported JSON or CSV results file onto the graphs without adding a row to the "
                "Videos tab."));
    connect(add_button, &QPushButton::clicked, this, [this] { on_add_saved_run(); });
    layout->addWidget(add_button);
    layout->add_separator(theme::separator());
    layout->addWidget(frame_controls_);  // Created in constructor.
    layout->add_separator(theme::separator());
    // Enabled whenever the active metric page shows exactly two visible series.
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
    current_page()->show_frame(frame);
}

std::optional<std::pair<int, int>> GraphPanel::highlighted_frames() const { return frame_controls_->selected_frames(); }

void GraphPanel::on_range_changed(bool finished) {
    // Update range shading immediately on all built pages; defer expensive
    // table statistics recomputation until the drag finishes.
    const std::optional<std::pair<int, int>> frames = highlighted_frames();
    for (const auto& [key, page] : pages_) {
        page->set_selected_frames(frames);
    }
    if (finished) {
        refresh_stats_table();
        refresh_page_controls();
    }
}

void GraphPanel::on_range_dragged(MetricPage* page, double start, double now, bool finished) {
    // Live-update frame range boxes and shading while Shift+dragging on the chart.
    const std::optional<int> first = page->lines().frame_at(start);
    const std::optional<int> last = page->lines().frame_at(now);
    if (first && last) {
        frame_controls_->set_dragged_range(*first, *last, finished);
    }
}

void GraphPanel::refresh_page_controls() {
    // Sync save buttons, frame/range spinbox bounds, and Difference checkbox to the active page.
    if (stats_save_ != nullptr && graph_save_ != nullptr) {  // Guarded during initial construction.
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

const MetricDefinition& GraphPanel::current_metric() const {
    const int index = tabs_->currentIndex();
    return *shown_metrics_[static_cast<std::size_t>(index >= 0 ? index : 0)];
}

MetricPage* GraphPanel::current_page() const {
    const auto page = pages_.find(std::string(current_metric().key));
    return page == pages_.end() ? nullptr : page->second;
}

StatisticsTable::Columns GraphPanel::table_columns() const {
    return {shown_metrics_, &current_metric(), highlighted_frames(), metrics_named_, details_beside_metric_};
}

void GraphPanel::refresh_stats_hint() {
    const MetricDefinition& metric = current_metric();
    const std::optional<std::pair<int, int>> range = highlighted_frames();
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
    // Hide the "showing <metric>" hint when no scores exist (show_metric_names).
    stats_hint_->set_text(metrics_named_ ? hint : QString());
    // Highlight in amber/bold while a frame range is active; only restyle on state change.
    if (stats_hint_->property("vmlRanged").toBool() != range.has_value()) {
        stats_hint_->setProperty("vmlRanged", range.has_value());
        theme::style(stats_hint_, range ? "color: {stale}; font-weight: 600;" : "color: {muted};");
    }
}

void GraphPanel::choose_video_color(int line) {
    if (const auto entry = entries_.find(line); entry != entries_.end()) {
        colors_->choose(color_path(*entry->second.result), this);
    }
}

VideoLook GraphPanel::look_of(const ComparisonResult& result) { return colors_->look_for(color_path(result)); }

void GraphPanel::on_video_looks_changed() {
    // Update series colors/dashes in place without recomputing statistics.
    for (auto& [id, entry] : entries_) {
        const VideoLook look = colors_->look_for(color_path(*entry.result));
        if (look.color != entry.color || look.dash != entry.dash) {
            entry.color = look.color;
            entry.dash = look.dash;
            for (const auto& [key, page] : pages_) {
                page->chart().set_series_look(id, look);
            }
            if (!view_stale_) {  // Stale tables are rebuilt in refresh_view().
                stats_table_->set_look(id, look);
            }
        }
    }
}

bool GraphPanel::removable(const std::string& identity) const {
    const std::vector<std::string> rows = host_.row_identities();
    return std::find(rows.begin(), rows.end(), identity) == rows.end();
}

void GraphPanel::show_metric_detail(int index) {
    // Keep the statistics detail column and active graph tab in sync.
    if (index >= 0 && index < static_cast<int>(shown_metrics_.size()) && index != tabs_->currentIndex()) {
        tabs_->setCurrentIndex(index);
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
    // Inserts or updates a series; returns true if anything changed.
    // Skips unchanged (result, label) pairs to avoid costly redraws (~0.7 s for six 2-hour videos).
    std::string identity = run.identity;
    if (identity.empty()) {
        // Fallback identity for standalone runs: canonicalized test video path.
        identity = "path:" + platform::path_text(resolved_path(run.result->distorted));
    }
    const QString name = run.label.isEmpty() ? text_of(run.result->distorted.stem()) : run.label;
    const QString label = line_label(*run.result, name);
    // Map synthetic resolution-test / companion paths back to the underlying video's color key.
    const std::filesystem::path path = color_path(*run.result);
    const VideoLook look = colors_->look_for(path);
    if (const auto found = by_identity_.find(identity); found != by_identity_.end()) {
        SeriesEntry& existing = entries_.at(found->second);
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
        existing.drawn = false;  // Redrawn on pages in refresh_view().
        return true;
    }
    const int id = next_id_++;
    SeriesEntry entry{run.result, label, look.color, true, identity};
    entry.name = name;
    entry.dash = look.dash;
    by_identity_.emplace(std::move(identity), id);
    entries_.emplace(id, std::move(entry));
    return true;
}

void GraphPanel::series_changed() {
    // Update ordering and display names immediately (for runs()); defer widget redraw if hidden.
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
    // Deferred while hidden so startup loading of many saved results does not
    // repeatedly relayout tables and readouts (>20% of startup time with 41 videos).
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
    // After curves are updated so any newly built page draws them immediately.
    select_available_metric();
    refresh_stats_table();
    refresh_page_controls();
    // Refresh visible readouts so newly added/updated series appear immediately.
    for (const auto& [key, page] : pages_) {
        page->refresh_readout();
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
    // Reassigns ascending series IDs to match `order_`; returns true if any series moved.
    if (order_.empty() || entries_.size() < 2) return false;
    std::vector<int> wanted;
    wanted.reserve(entries_.size());
    std::set<int> listed;
    for (const auto& identity : order_) {
        const auto found = by_identity_.find(identity);
        if (found != by_identity_.end() && listed.insert(found->second).second) wanted.push_back(found->second);
    }
    // Lines without a table row follow in their current order.
    for (const auto& [id, entry] : entries_) {
        if (!listed.contains(id)) wanted.push_back(id);
    }
    if (std::ranges::is_sorted(wanted)) return false;
    std::map<int, int> renumbered;
    std::map<int, SeriesEntry> entries;
    for (const int old : wanted) {
        auto& entry = entries_.at(old);
        by_identity_.at(entry.identity) = next_id_;
        renumbered.emplace(old, next_id_);
        entries.emplace(next_id_++, std::move(entry));
    }
    entries_ = std::move(entries);
    for (const auto& [key, page] : pages_) {
        page->renumber(renumbered);
    }
    return true;
}

void GraphPanel::remove_by_identities(const std::vector<std::string>& identities,
                                      const std::vector<std::filesystem::path>& paths) {
    if (entries_.empty()) return;
    std::map<std::filesystem::path::string_type, std::vector<int>> by_path;
    std::set<int> selected;
    std::vector<int> chosen;
    for (std::size_t i = 0; i < identities.size(); ++i) {
        if (const auto found = by_identity_.find(identities[i]); found != by_identity_.end()) {
            if (selected.insert(found->second).second) chosen.push_back(found->second);
            continue;  // Even a repeated identity takes precedence over its path.
        }
        if (i >= paths.size()) continue;
        if (by_path.empty()) {
            // Only older runs need path matching. Pop the first unused line in display order.
            for (auto it = entries_.rbegin(); it != entries_.rend(); ++it) {
                by_path[same_path_key(it->second.result->distorted)].push_back(it->first);
            }
        }
        auto& candidates = by_path[same_path_key(paths[i])];
        while (!candidates.empty() && selected.contains(candidates.back())) candidates.pop_back();
        if (!candidates.empty()) {
            chosen.push_back(candidates.back());
            selected.insert(candidates.back());
            candidates.pop_back();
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
        by_identity_.erase(found->second.identity);
        entries_.erase(found);
        removed.push_back(id);
    }
    if (removed.empty()) {
        return;
    }
    const bool none_left = entries_.empty();
    if (none_left) {
        frame_controls_->forget_range();  // Clear range when no series remain.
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
        // Preserve the "(without film grain)" suffix outside video-name shortening.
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
        page->refresh_readout();
    }
}

void GraphPanel::refresh_theme() { view_changed(); }

void GraphPanel::refresh_stats_table() {
    // One row per series (including hidden ones so they can be re-checked),
    // showing all metric means and the selected metric's detailed statistics.
    const StatisticsTable::Columns columns = table_columns();
    const MetricPage& page = *current_page();
    std::set<std::string> with_rows;  // Series backed by Videos-tab rows (no remove button).
    for (std::string& identity : host_.row_identities()) {
        with_rows.insert(std::move(identity));
    }
    std::vector<StatisticsTable::Row> rows;
    for (const auto& [id, entry] : entries_) {
        StatisticsTable::Row row{.line = id,
                                 .statistics = {.label = entry.label, .look = {.color = entry.color, .dash = entry.dash}},
                                 .shown = shown_label(entry),
                                 .ticked = entry.visible,
                                 .removable = !with_rows.contains(entry.identity)};
        if (const MetricCurve* curve = page.curve(id)) {
            row.statistics = line_statistics(*curve, *entry.result, *columns.selected, columns.frames, entry.label,
                                             row.statistics.look);
            row.scored = true;
        }
        for (const MetricDefinition* metric : columns.metrics) {
            row.figures.push_back(figure_of(entry, *metric, columns.frames));
        }
        rows.push_back(std::move(row));
    }
    stats_table_->show_rows(columns, rows);
    refresh_stats_hint();
}

// ------------------------------------------------------------------ Exports

std::vector<LineStatistics> GraphPanel::shown_stats() {
    const MetricDefinition& metric = current_metric();
    const MetricPage* page = current_page();
    const auto frames = highlighted_frames();
    std::vector<LineStatistics> shown;
    for (const auto& [id, curve] : page->curves()) {
        const auto found = entries_.find(id);
        if (!curve.visible || found == entries_.end()) {
            continue;
        }
        const SeriesEntry& entry = found->second;
        shown.push_back(line_statistics(curve, *entry.result, metric, frames, entry.label,
                                        {.color = entry.color, .dash = entry.dash}));
    }
    return shown;
}

ExportTable GraphPanel::export_table() { return app::export_table(shown_stats(), current_metric()); }

QString GraphPanel::export_title() const { return graph_title(current_metric(), highlighted_frames()); }

std::function<QPixmap(const QString& title)> GraphPanel::graph_picture() {
    refresh_view();  // Ensure up-to-date when exported while the tab is hidden.
    const theme::ChartColours colours = exports_.export_colours();
    return [chart = current_page()->chart().render(colours), table = export_table(), font = font(),
            colours](const QString& title) { return export_image(chart, title, table, font, colours); };
}

QPixmap GraphPanel::render_export_image() { return graph_picture()(export_title()); }

std::vector<const MetricDefinition*> GraphPanel::scored_metrics() const {
    std::vector<const MetricDefinition*> scored = shown_metrics();
    std::erase_if(scored, [this](const MetricDefinition* metric) {
        return std::ranges::none_of(entries_, [key = std::string(metric->key)](const auto& item) {
            return item.second.result->has_metric(key);
        });
    });
    return scored;
}

std::string saved_run_identity(const std::filesystem::path& file) {
    std::error_code error;
    const std::filesystem::path resolved =
        std::filesystem::weakly_canonical(std::filesystem::absolute(file, error), error);
    return "saved-file:" + platform::path_text(resolved);
}

void GraphPanel::on_add_saved_run() {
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
    // Use the single visible test video's label, or the reference stem when multiple are visible.
    const std::string key(current_metric().key);
    const SeriesEntry* first = nullptr;
    int lines = 0;
    for (const auto& [id, entry] : entries_) {  // In table order.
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

std::string GraphPanel::statistics_text(const std::vector<LineStatistics>& lines, bool json) const {
    const MetricDefinition& metric = current_metric();
    const std::string key(metric.key);
    std::string text;
    if (json) {
        // Tabular JSON using untranslated schema keys ("label", "mean"/"score",
        // score_stat_keys(), threshold labels) with numeric values or null if unscored.
        using Json = nlohmann::ordered_json;
        const bool per_video = metric.kind == MetricKind::sequence;
        Json columns = Json::array({"label", per_video ? "score" : "mean"});
        if (has_harmonic_mean(metric.key)) {
            columns.push_back("harmonic_mean");
        }
        for (const std::string& stat : score_stat_keys()) {
            columns.push_back(stat);
        }
        for (const Threshold& threshold : metric.thresholds) {
            columns.push_back(threshold_label(threshold).toStdString());
        }
        Json list = Json::array();
        for (const LineStatistics& line : lines) {
            const bool scored = line.stats.count > 0;
            const std::optional<double> first = per_video ? line.whole
                                                : scored  ? std::optional<double>(line.stats.mean)
                                                          : std::nullopt;
            Json row = Json::array({line.label.toStdString(), json_number(first)});
            if (has_harmonic_mean(metric.key)) {
                row.push_back(scored ? json_number(line.stats.harmonic_mean) : Json(nullptr));
            }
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
        const std::optional<std::pair<int, int>> range = highlighted_frames();
        nlohmann::ordered_json frames = nullptr;
        if (range) {
            frames = {{"first_frame", range->first}, {"last_frame", range->second}};
        }
        text = python_json_dumps(nlohmann::ordered_json{
                   {"metric", key}, {"frames", frames}, {"columns", columns}, {"rows", list}}) +
               "\n";
    } else {
        const auto [headers, rows] = app::export_table(lines, metric);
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
    if (!shown_graph()) {
        return;
    }
    exports_.save_data_as(dialogs, app::tr("Export statistics"), statistics_stem(), json ? "json" : "csv",
                          [text = statistics_text(shown_stats(), json)] { return text; });
}

bool GraphPanel::shown_graph() const {
    MetricPage* page = current_page();
    return page != nullptr && page->chart().has_data();
}

QString GraphPanel::png_name() const {
    return suggested_file_name(export_stem() + "_" + QString::fromStdString(std::string(current_metric().key)), ".png");
}

void GraphPanel::on_export_png() {
    if (shown_graph()) {
        exports_.save_graph_as(dialogs, app::tr("Export graph"), png_name(), export_title(), graph_picture());
    }
}

void GraphPanel::on_export_difference() {
    // Exports all-metric (first - second) difference CSV on the background WriteQueue.
    const std::optional<std::pair<int, int>> pair = difference_on_ ? shown_difference_pair() : std::nullopt;
    if (!pair) {
        return;
    }
    // Pin both results before opening the save dialog in case entries_ mutates meanwhile.
    const std::shared_ptr<const ComparisonResult> first = entries_.at(pair->first).result;
    const std::shared_ptr<const ComparisonResult> second = entries_.at(pair->second).result;
    const QString path =
        dialogs.save_file(app::tr("Export the difference"), difference_name(*pair), app::tr("CSV file (*.csv)"));
    if (!path.isEmpty()) {
        write_difference(first, second, path);
    }
}

QString GraphPanel::difference_name(const std::pair<int, int>& pair) const {
    // Match CLI --difference naming (test video stems); fall back to series labels if stems match or are empty.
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
    // Write off the UI thread and report completion to the export indicator.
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
    const MetricPage* page = current_page();
    return page == nullptr ? std::nullopt : page->lines().difference_pair();
}

std::vector<std::string> GraphPanel::selected_identities() {
    refresh_view();  // Ensure table rows match current entries_.
    std::vector<std::string> identities;
    for (const int line : stats_table_->selected_lines()) {
        if (const auto entry = entries_.find(line); entry != entries_.end()) {
            identities.push_back(entry->second.identity);
        }
    }
    return identities;
}

void GraphPanel::fill_stats_menu(QMenu& menu, int row) {
    // Offer per-video ZIP export (if exportable by the host) followed by statistics/difference exports.
    const std::optional<int> line = stats_table_->line_at(row);
    if (const auto entry = line ? entries_.find(*line) : entries_.end();
        entry != entries_.end() && !entry->second.identity.empty() &&
        host_.video_exportable(entry->second.identity)) {
        const std::vector<std::string> chosen = host_.export_items();
        QAction* this_video = menu.addAction(export_action_text(ExportScope::this_video, chosen));
        this_video->setEnabled(!export_contents(chosen).isEmpty());
        connect(this_video, &QAction::triggered, this,
                [this, identity = entry->second.identity] { emit video_export_requested(identity); });
        menu.addSeparator();
    }
    add_statistics_items(menu);
}

void GraphPanel::add_statistics_items(QMenu& menu) {
    if (!shown_graph()) {
        return;
    }
    connect(menu.addAction(app::tr("Statistics as CSV...")), &QAction::triggered, this,
            [this] { export_statistics(false); });
    connect(menu.addAction(app::tr("Statistics as JSON...")), &QAction::triggered, this,
            [this] { export_statistics(true); });
    add_difference_item(menu);
}

void GraphPanel::add_difference_item(QMenu& menu) {
    if (difference_on_ && shown_difference_pair()) {
        connect(menu.addAction(app::tr("Difference as CSV...")), &QAction::triggered, this,
                [this] { on_export_difference(); });
    }
}

void GraphPanel::fill_graph_menu(QMenu& menu, MetricPage& page, const QPoint& position) {
    // Offer "Show frame in Video Compare" for the frame under the cursor (even
    // for imported runs — MainWindow explains if it cannot be opened), plus graph exports.
    const ChartWidget& chart = page.chart();
    std::vector<std::pair<const MetricCurve*, int>> frames;
    if (const std::optional<double> keys_at = chart.keys_menu_time()) {
        // Keyboard context menu: use the exact cursor timestamp directly so sub-pixel
        // frame spacing does not round to an adjacent frame.
        frames = page.frames_at(*keys_at, std::numeric_limits<double>::infinity());
    } else if (chart.plot_rect().contains(position)) {
        frames = page.frames_at(chart.time_at(position.x()), chart.value_at(position.y()));
    }
    const auto add_open = [this](QMenu& into, const QString& text, std::string identity, int frame) {
        connect(into.addAction(text), &QAction::triggered, this,
                [this, identity = std::move(identity), frame] { emit video_compare_requested(identity, frame); });
    };
    if (frames.size() == 1) {
        add_open(menu, app::tr("Show frame {frame} in Video Compare", {{"frame", frames.front().second}}),
                 frames.front().first->identity, frames.front().second);
    } else if (!frames.empty()) {
        // Multiple curves: group under a submenu by curve label.
        QMenu* videos = menu.addMenu(app::tr("Show frame in Video Compare"));
        for (const auto& [line, frame] : frames) {
            add_open(*videos, app::tr("{video}: frame {frame}", {{"video", line->label}, {"frame", frame}}),
                     line->identity, frame);
        }
    }
    if (!frames.empty()) {
        menu.addSeparator();
    }
    if (shown_graph()) {
        connect(menu.addAction(app::tr("Graph as PNG...")), &QAction::triggered, this, [this] { on_export_png(); });
        add_difference_item(menu);
    }
}

void GraphPanel::show_graph_menu(MetricPage& page, const QPoint& position) {
    QMenu menu(this);
    fill_graph_menu(menu, page, position);
    if (!menu.isEmpty()) {
        menu.exec(page.chart().mapToGlobal(position));
    }
}

void GraphPanel::show_stats_menu(const QPoint& position) {
    QMenu menu(this);
    fill_stats_menu(menu, stats_table_->rowAt(position.y()));
    if (!menu.isEmpty()) {
        menu.exec(stats_table_->viewport()->mapToGlobal(position));
    }
}

std::vector<GraphPanel::Run> GraphPanel::runs() const {
    std::vector<Run> runs;
    for (const auto& [id, entry] : entries_) {
        runs.push_back({entry.result, entry.label, entry.identity, entry.shown});
    }
    return runs;
}

}  // namespace vml::app
