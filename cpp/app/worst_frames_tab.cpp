#include "worst_frames_tab.h"
#include "worst_frames_parts.h"

#include <QAbstractItemView>
#include <QBoxLayout>
#include <QComboBox>
#include <QHeaderView>
#include <QLabel>
#include <QMenu>
#include <QPalette>
#include <QPushButton>
#include <QEvent>
#include <QFontMetrics>
#include <QScopeGuard>
#include <QScrollBar>
#include <QShortcut>
#include <QSizePolicy>
#include <QSpinBox>
#include <QSignalBlocker>
#include <QTabBar>
#include <QTableWidget>
#include <QTableWidgetItem>
#include <QToolButton>
#include <QVBoxLayout>

#include <algorithm>
#include <set>
#include <cmath>
#include <limits>
#include <iterator>
#include <span>

#include "chart.h"
#include "graph_legend.h"
#include "label_widgets.h"
#include "popup_panel.h"
#include "export_image.h"
#include "i18n.h"
#include "in_place_name.h"
#include "metric_graph.h"
#include "metric_order.h"
#include "tab_widgets.h"
#include "table_widgets.h"
#include "theme.h"
#include "widgets.h"
#include "window_helpers.h"
#include "vml/frame_times.h"
#include "vml/python_json.h"
#include "vml/time_format.h"

namespace vml::app {

using worst_frames_parts::cell;

namespace {

// Reserves sort-indicator width from the start (section -1) so clicking a
// header does not widen columns under the cursor. Sorting is managed manually
// via sort_list() rather than setSortingEnabled().
void sortable_heading(QTableWidget* table) {
    QHeaderView* heading = table->horizontalHeader();
    heading->setSectionsClickable(true);
    heading->setSortIndicatorShown(true);
    heading->setSortIndicator(-1, Qt::AscendingOrder);
}

// Builds a single-selection, read-only table. Large lists pass `measured = false`
// and resize once via fit_list() to avoid O(N^2) per-cell measurements.
QTableWidget* make_table(bool measured = true) {
    auto* table = new QTableWidget;
    // Tab moves focus out of the table; arrow keys navigate rows.
    table->setTabKeyNavigation(false);
    make_read_only(table);
    table->setSelectionBehavior(QAbstractItemView::SelectRows);
    table->setSelectionMode(QAbstractItemView::SingleSelection);
    // Keep rows single-line so elision works instead of clipping wrapped lines.
    table->setWordWrap(false);
    table->horizontalHeader()->setSectionResizeMode(measured ? QHeaderView::ResizeToContents
                                                             : QHeaderView::Interactive);
    return table;
}

// Returns conditions whose metric key is not in `keys`.
std::vector<WeakCondition> conditions_not_on(const std::vector<WeakCondition>& conditions,
                                             const std::vector<std::string>& keys) {
    std::vector<WeakCondition> left;
    for (const WeakCondition& condition : conditions) {
        if (std::find(keys.begin(), keys.end(), condition.key) == keys.end()) {
            left.push_back(condition);
        }
    }
    return left;
}

// Total width required to display all columns without horizontal scrolling.
int natural_width(const QTableWidget* table) {
    return table->horizontalHeader()->length() + 2 * table->frameWidth() + table->verticalScrollBar()->sizeHint().width();
}

}  // namespace

// --------------------------------------------------------------- Construction

WorstFramesTab::WorstFramesTab(Dialogs dialogs, PanelExports& exports, QWidget* parent)
    : QWidget(parent), exports_(exports), dialogs_(std::move(dialogs)) {
    connect(&metric_order_signal(), &MetricOrderSignal::changed, this, [this] { reorder_metrics(); });
    auto* root = new QHBoxLayout(this);

    // Videos selector card (video name, segment count, worst score).
    QBoxLayout* side = nullptr;
    QWidget* videos_card = theme::container("card", false, &side);
    videos_card->setObjectName("worstVideos");
    auto* videos_title = title_label(app::tr("Videos"));
    side->addWidget(videos_title);
    videos_table_ = make_table();
    not_exported(videos_table_);  // navigation list, not exportable table data
    videos_table_->setColumnCount(3);
    videos_table_->setHorizontalHeaderLabels({app::tr("Video"), app::tr("Segments"), app::tr("Worst")});
    videos_table_->horizontalHeader()->setSectionResizeMode(0, QHeaderView::Stretch);
    // Middle-elide long names so distinguishing suffixes (CRF/encoder) stay visible.
    videos_table_->setTextElideMode(Qt::ElideMiddle);
    connect(videos_table_, &QTableWidget::currentCellChanged, this, [this](int row, int, int, int) {
        if (!building_ && row >= 0 && static_cast<std::size_t>(row) < videos_.size()) {
            wanted_ = ref_of(videos_[static_cast<std::size_t>(row)]);
            choose_video(row);
        }
    });
    side->addWidget(videos_table_);

    // Left column: videos list, weak-segment conditions editor, and Details card.
    inputs_ = new QWidget;
    auto* inputs = new QVBoxLayout(inputs_);
    inputs->setContentsMargins(0, 0, 0, 0);
    inputs->addWidget(videos_card);
    inputs->addWidget(build_conditions());
    inputs->addWidget(build_details());
    inputs->addStretch(1);

    // Right column: metric pills toolbar, chart card, and Worst/Segments tables.
    work_ = new QWidget;
    auto* work = new QVBoxLayout(work_);
    work->setContentsMargins(0, 0, 0, 0);
    work->addWidget(build_toolbar());
    QBoxLayout* graph = nullptr;
    QWidget* graph_card = theme::container("card", false, &graph);
    graph_card->setObjectName("worstGraph");
    video_title_ = new ElidedLabel;
    video_title_->set_elide_mode(Qt::ElideMiddle);
    theme::set_role(video_title_, "title");
    video_title_->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Fixed);
    auto* graph_head = new QHBoxLayout;
    graph_head->addWidget(video_title_, 1);
    // Info button opening GraphLegend popup.
    legend_button_ = new QToolButton;
    legend_button_->setObjectName(QStringLiteral("worstGraphLegend"));
    legend_button_->setAutoRaise(true);
    legend_button_->setToolTip(app::tr("What the graph shows"));
    legend_button_->setAccessibleName(app::tr("Graph legend"));
    legend_button_->setIcon(info_icon(palette().color(QPalette::WindowText), devicePixelRatioF()));
    PopupPanel::open_on_press(legend_button_, [this] { open_legend(); });
    graph_head->addWidget(legend_button_);
    auto* graph_save = new SaveButton(app::tr("Save graph"), SaveKind::picture);
    graph_save->why_not = [this] { return graph_shown() ? QString() : nothing_shown_text(); };
    graph_save->describe = [] { return quick_save_tooltip(app::tr("this graph as PNG"), {}); };
    graph_save->save = [this] { exports_.save_picture(graph_name(), graph_picture()(graph_title())); };
    graph_save->save_as = [this](QMenu& menu) { fill_graph_menu(menu); };
    saves_.push_back(graph_save);
    graph_head->addWidget(graph_save);
    graph->addLayout(graph_head);
    // Keep chart tall enough for readable axis labels even at minimum window height.
    chart_ = new ChartWidget;
    chart_->setMinimumHeight(least_graph_height);
    connect(chart_, &ChartWidget::hovered, this, [this](double time, double) { hover_at(time); });
    connect(chart_, &ChartWidget::left, this, [this] { hover_left(); });
    graph_save->offer_on(chart_);
    graph->addWidget(chart_, 1);
    work->addWidget(graph_card, 1);
    work->addWidget(build_lists(), 1);
    // Fixed 3:8 width split between left inputs column and right work area.
    split_ = new QWidget;
    auto* split_row = new QHBoxLayout(split_);
    split_row->setContentsMargins(0, 0, 0, 0);
    split_row->addWidget(inputs_, 3);
    split_row->addWidget(work_, 8);
    work_->installEventFilter(this);
    root->addWidget(split_, 1);

    empty_note_ = new QLabel(app::tr("No video has scores yet: calculate metrics on the Videos tab, or open saved "
                                     "results in Metric Graphs."));
    empty_note_->setWordWrap(true);
    empty_note_->setAlignment(Qt::AlignCenter);
    theme::style(empty_note_, "color: {muted};");
    root->addWidget(empty_note_, 1);

    building_ = false;
    refresh();
}

QWidget* WorstFramesTab::build_toolbar() {
    QBoxLayout* row = nullptr;
    QWidget* bar = theme::container("toolbar", true, &row);
    bar->setObjectName("worstToolbar");
    row->addWidget(new QLabel(app::tr("Metric")));
    // Wrapping TabPills backed by a hidden QTabBar so metric names never clip.
    metric_bar_ = new WatchedTabBar(bar);
    metric_bar_->hide();
    metric_pills_ = new TabPills(metric_bar_);
    metric_pills_->setAccessibleName(app::tr("Metrics"));
    step_by_ctrl_page(metric_bar_, metric_pills_);  // Ctrl+PgDn / Ctrl+PgUp navigation
    connect(metric_bar_, &QTabBar::currentChanged, this, [this](int index) {
        if (!building_ && index >= 0) {
            const std::string key = metric_bar_->tabData(index).toString().toStdString();
            preferred_ = key;
            choose_metric(key);
            emit metric_chosen(key);
        }
    });
    row->addWidget(metric_pills_, 1);
    return bar;
}

void WorstFramesTab::fill_worst_menu(QMenu& menu) {
    if (!worst_shown()) {
        return;
    }
    // Export listed dips with frame, time, and all metric scores.
    connect(menu.addAction(app::tr("Worst frames as CSV...")), &QAction::triggered, this,
            [this] { save_worst_as("csv"); });
    connect(menu.addAction(app::tr("Worst frames as JSON...")), &QAction::triggered, this,
            [this] { save_worst_as("json"); });
}

void WorstFramesTab::fill_graph_menu(QMenu& menu) {
    if (graph_shown()) {
        connect(menu.addAction(app::tr("Graph as PNG...")), &QAction::triggered, this, [this] { save_graph_as(); });
    }
}

void WorstFramesTab::fill_segments_menu(QMenu& menu) {
    if (!segments_shown()) {
        return;
    }
    // Export weak segments matching the active conditions.
    connect(menu.addAction(app::tr("Weak segments as JSON...")), &QAction::triggered, this,
            [this] { save_segments_as("json"); });
    connect(menu.addAction(app::tr("Weak segments as CSV...")), &QAction::triggered, this,
            [this] { save_segments_as("csv"); });
}

QWidget* WorstFramesTab::build_conditions() {
    // Conditions card: profile selector/save buttons, SegmentRulesEditor
    // (rebuilt per video in choose_video()), and summary/condition counts.
    QBoxLayout* column = nullptr;
    QWidget* card = theme::container("card", false, &column);
    card->setObjectName("worstConditions");
    auto* title = title_label(app::tr("Conditions"));
    column->addWidget(title);
    auto* profile_row = new QHBoxLayout;
    const QString profile_tip =
        app::tr("Saved set of weak-segment thresholds and rules. Switch profiles to check different quality targets, "
                "or edit the conditions below.");
    auto* profile_label = new QLabel(app::tr("Profile:"));
    profile_label->setToolTip(profile_tip);
    profile_row->addWidget(profile_label);
    profile_combo_ = new QComboBox;
    profile_combo_->setToolTip(profile_tip);
    connect(profile_combo_, &QComboBox::currentIndexChanged, this, [this] {
        if (!building_) {
            start_from_profile();
            refresh();
        }
    });
    // Inline name editor overlaid on `profile_combo_` for "Save as new profile".
    profile_name_ = new InPlaceName(profile_combo_);
    profile_row->addWidget(profile_name_);
    preset_button_ = new QPushButton(app::tr("From preset"));
    preset_button_->setToolTip(app::tr("Replaces the current conditions with a built-in preset for a specific video "
                                       "type. Click Save to profile to keep them."));
    preset_button_->setMenu(new QMenu(preset_button_));
    profile_row->addWidget(preset_button_);
    save_button_ = new QPushButton(app::tr("Save to profile"));
    save_button_->setToolTip(app::tr("Saves these conditions and options to the selected profile in Settings > Weak "
                                     "segments."));
    connect(save_button_, &QPushButton::clicked, this, [this] {
        saved_ = rules_to_save();
        preset_loaded_ = false;  // preset rules are now saved in the profile
        if (SegmentProfile* profile = picked_profile()) {
            profile->rules = saved_;
        }
        emit rules_saved(profile_name(), saved_);
        show_saved_state();
    });
    profile_row->addStretch(1);
    column->addLayout(profile_row);
    column->addWidget(profile_name_->problem_line());
    auto* save_row = new QHBoxLayout;
    save_row->addWidget(save_button_);
    save_new_button_ = new QPushButton(app::tr("Save as new profile"));
    connect(save_new_button_, &QPushButton::clicked, this, [this] {
        profile_name_->ask(
            QString(),
            [this](const QString& name) { return profile_name_problem(profiles_, name); },
            [this](const QString& name) {
                const std::string text = name.toStdString();
                saved_ = rules_to_save();
                preset_loaded_ = false;
                profiles_.push_back({text, saved_});
                {
                    const QSignalBlocker blocker(profile_combo_);  // avoid reloading rules
                    profile_combo_->addItem(qt_text(text), qt_text(text));
                    profile_combo_->setCurrentIndex(profile_combo_->count() - 1);
                }
                emit rules_saved(text, saved_);  // MainWindow persists and calls set_segment_profiles()
                show_saved_state();
            });
    });
    save_row->addWidget(save_new_button_);
    save_row->addStretch(1);
    column->addLayout(save_row);
    editor_holder_ = new QWidget;
    auto* holder = new QVBoxLayout(editor_holder_);
    holder->setContentsMargins(0, 0, 0, 0);
    column->addWidget(editor_holder_);
    saved_note_ = muted_note();
    column->addWidget(saved_note_);
    summary_ = new QLabel;
    summary_->setWordWrap(true);
    column->addWidget(summary_);
    conditions_note_ = new QLabel;
    conditions_note_->setWordWrap(true);
    conditions_note_->setObjectName("conditionsNote");
    theme::style(conditions_note_, "color: {muted};");
    column->addWidget(conditions_note_);
    return card;
}

QWidget* WorstFramesTab::build_details() {
    // Details card: monospaced readout for hovered chart frame or selected list row.
    QBoxLayout* column = nullptr;
    QWidget* card = theme::container("card", false, &column);
    card->setObjectName("worstDetails");
    auto* title = title_label(app::tr("Details"));
    column->addWidget(title);
    details_hint_ = muted_note();
    details_ = new QLabel;
    details_->setObjectName("worstDetailsText");
    details_->setTextFormat(Qt::PlainText);
    QFont font{QString::fromLatin1(number_font_family)};
    font.setStyleHint(QFont::Monospace);
    details_->setFont(font);
    details_->setAlignment(Qt::AlignLeft | Qt::AlignTop);
    // Ignore horizontal sizeHint so long lines clip rather than widening the column.
    details_->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);
    details_->setMinimumHeight(2 * QFontMetrics(font).lineSpacing());
    details_->hide();
    column->addWidget(details_);
    column->addWidget(details_hint_);
    return card;
}

QTableWidget* WorstFramesTab::make_list(std::optional<ListSort>& sort, void (WorstFramesTab::*fill)(const SegmentRules&)) {
    QTableWidget* table = make_table(false);  // resized once per fill in fit_list()
    sortable_heading(table);
    const auto sort_by = [this, table, &sort, fill](int column) {
        const QTableWidgetItem* heading = table->horizontalHeaderItem(column);
        if (heading == nullptr) {
            return;
        }
        // Three-state cycle: ascending -> descending -> default order.
        if (!sort || sort->heading != heading->text()) {
            sort = ListSort{heading->text(), Qt::AscendingOrder};
        } else if (sort->order == Qt::AscendingOrder) {
            sort->order = Qt::DescendingOrder;
        } else {
            sort.reset();
        }
        (this->*fill)(rules());
        select_kept();  // keep the previously selected item selected after resorting
    };
    quick_clicks_count(table->horizontalHeader());
    connect(table->horizontalHeader(), &QHeaderView::sectionClicked, this, sort_by);
    connect(table, &QTableWidget::cellDoubleClicked, this, [this](int, int) { open_selected(); });
    // Keyboard Enter/Return opens the selected row in Video Compare (same as double-click).
    for (const Qt::Key key : {Qt::Key_Return, Qt::Key_Enter}) {
        auto* enter = new QShortcut(QKeySequence(key), table, nullptr, nullptr, Qt::WidgetShortcut);
        enter->setAutoRepeat(false);  // trigger once even if held
        connect(enter, &QShortcut::activated, this, [this, table] {
            if (!table->selectedItems().isEmpty()) {
                open_selected();
            }
        });
    }
    return table;
}

QWidget* WorstFramesTab::build_lists() {
    auto* lists = new QWidget;
    lists_layout_ = new QBoxLayout(QBoxLayout::LeftToRight, lists);
    lists_layout_->setContentsMargins(0, 0, 0, 0);
    lists_layout_->addWidget(build_worst_card(), 2);
    lists_layout_->addWidget(build_segments_card(), 3);
    return lists;
}

QWidget* WorstFramesTab::build_worst_card() {
    QBoxLayout* worst = nullptr;
    worst_card_ = theme::container("card", false, &worst);
    worst_card_->setObjectName("worstList");
    auto* worst_head = new QHBoxLayout;
    auto* worst_title = title_label(app::tr("Worst frames"));
    worst_head->addWidget(worst_title);
    worst_head->addStretch(1);
    count_combo_ = new QComboBox;
    count_combo_->setToolTip(app::tr("Maximum number of lowest-scoring individual frames to list in this table."));
    for (const int count : worst_frame_counts) {
        count_combo_->addItem(ntr("{count} dip", "{count} dips", count), count);
    }
    count_combo_->addItem(app::tr("Custom..."), 0);  // reveals `count_spin_`
    count_spin_ = new QSpinBox;
    count_spin_->setRange(1, most_worst_frames);
    count_spin_->setKeyboardTracking(false);  // commit typed values on Enter/focus-out
    count_spin_->setToolTip(app::tr("How many dips to list, up to {count}.", {{"count", most_worst_frames}}));
    count_spin_->setAccessibleName(app::tr("Dips listed"));
    count_spin_->hide();
    connect(count_combo_, &QComboBox::currentIndexChanged, this, [this](int index) {
        if (index < 0 || building_) {
            return;
        }
        const int preset = count_combo_->itemData(index).toInt();
        count_spin_->setVisible(preset == 0);
        if (preset == 0) {
            // Initialize custom spin box with the current dip count and focus it.
            const QSignalBlocker blocker(count_spin_);
            count_spin_->setValue(count_);
            count_spin_->setFocus();
            count_spin_->selectAll();
            return;
        }
        apply_count(preset);
    });
    connect(count_spin_, &QSpinBox::valueChanged, this, [this](int count) {
        if (!building_) {
            apply_count(count);
        }
    });
    worst_head->addWidget(count_combo_);
    worst_head->addWidget(count_spin_);
    auto* worst_save = new SaveButton(app::tr("Save frames"), SaveKind::data);
    exports_.describe_data_save(*worst_save, app::tr("the worst frames listed"), [this] { return worst_shown(); });
    worst_save->save = [this] {
        exports_.save_data(worst_stem(), [this](const std::string& format) { return worst_text(format); });
    };
    worst_save->save_as = [this](QMenu& menu) { fill_worst_menu(menu); };
    saves_.push_back(worst_save);
    worst_head->addWidget(worst_save);
    worst->addLayout(worst_head);
    worst_table_ = make_list(worst_sort_, &WorstFramesTab::fill_worst);
    worst_save->offer_on(worst_table_);
    connect(worst_table_, &QTableWidget::itemSelectionChanged, this, [this] {
        const WorstFrame* selected = selected_worst();
        mark_picked(selected != nullptr ? std::optional(selected->frame) : std::nullopt);
        if (selected == nullptr) {
            if (!filling_ && segments_table_->selectedItems().isEmpty()) {
                kept_.reset();  // user cleared selection explicitly
            }
            return;
        }
        kept_ = Kept{chosen_.identity, false, std::string(metric_->key), selected->frame};
        {
            const QSignalBlocker blocker(segments_table_);
            segments_table_->clearSelection();
        }
        chart_->set_highlight(std::nullopt);
        chart_->bring_into_view(selected->time);
        chart_->set_cursor_time(selected->time);
        show_details();
    });
    worst->addWidget(worst_table_, 1);
    worst_note_ = muted_note();
    worst->addWidget(worst_note_);
    return worst_card_;
}

QWidget* WorstFramesTab::build_segments_card() {
    QBoxLayout* segments = nullptr;
    segments_card_ = theme::container("card", false, &segments);
    segments_card_->setObjectName("segmentsList");
    auto* segments_head = new QHBoxLayout;
    auto* segments_title = title_label(app::tr("Weak segments"));
    segments_head->addWidget(segments_title);
    segments_head->addStretch(1);
    auto* segments_save = new SaveButton(app::tr("Save segments"), SaveKind::data);
    exports_.describe_data_save(*segments_save, app::tr("the weak segments listed"),
                                [this] { return segments_shown(); });
    segments_save->save = [this] {
        const auto* video = chosen_video();
        if (!video || !editor_) return;
        const auto saves = exports_.quick_saves();
        const auto formats = saves.data_formats();
        if (formats.empty()) return;
        // Report rules can omit unscored conditions. Scan once for all requested formats.
        auto file = video_segments_file(*video->result, rules(), std::ranges::find(formats, "json") != formats.end(),
                                        std::ranges::find(formats, "csv") != formats.end());
        auto files = data_files(video->label + "." + qt_text(file.suffix), formats, [&file](const auto& format) {
            return std::move(format == "json" ? file.json : file.csv);
        });
        saves.save_in_export_folder(std::move(files), exports_.reporter());
    };
    segments_save->save_as = [this](QMenu& menu) { fill_segments_menu(menu); };
    saves_.push_back(segments_save);
    segments_head->addWidget(segments_save);
    segments->addLayout(segments_head);
    segments_table_ = make_list(segments_sort_, &WorstFramesTab::fill_segments);
    segments_save->offer_on(segments_table_);
    connect(segments_table_, &QTableWidget::itemSelectionChanged, this, [this] {
        const WeakSegment* selected = selected_segment();
        if (selected == nullptr) {
            if (!filling_ && worst_table_->selectedItems().isEmpty()) {
                kept_.reset();
            }
            return;
        }
        {
            const QSignalBlocker blocker(worst_table_);
            worst_table_->clearSelection();
        }
        kept_ = Kept{chosen_.identity, true, {}, selected->first_frame};
        chart_->set_highlight(std::pair(selected->start_time, selected->end_time));
        chart_->set_cursor_time(std::nullopt);
        chart_->bring_into_view(selected->start_time);
        show_details();
    });
    segments->addWidget(segments_table_, 1);
    return segments_card_;
}

// --------------------------------------------------------------------- Inputs

WorstFramesTab::VideoRef WorstFramesTab::ref_of(const WeakFramesVideo& video) {
    return {video.identity, video.result->distorted, video.result->source};
}

void WorstFramesTab::set_videos(std::vector<WeakFramesVideo> videos, std::optional<std::pair<int, int>> range) {
    // Keep only videos with at least one scored metric.
    std::erase_if(videos, [](const WeakFramesVideo& video) {
        return video.result == nullptr || std::none_of(metrics().begin(), metrics().end(), [&](const MetricDefinition& m) {
                   return score_samples(video.result->metric_results, m.key).has_value();
               });
    });
    // Fast path: if videos/results/labels are unchanged, only refresh series looks
    // (avoids ~30 ms rebuild with 40+ videos when switching tabs).
    const auto same_line = [](const WeakFramesVideo& a, const WeakFramesVideo& b) {
        return a.identity == b.identity && a.result == b.result && a.label == b.label && a.shown == b.shown;
    };
    if (!videos_.empty() && std::equal(videos.begin(), videos.end(), videos_.begin(), videos_.end(), same_line)) {
        for (std::size_t index = 0; index < videos.size(); ++index) {
            videos_[index].look = videos[index].look;
        }
        chart_->set_series_look(0, line_look());
        set_range(range);
        return;
    }
    range_ = range;  // Rebuilding the lists below already refreshes the chart and both tables.
    std::set<std::string> listed;  // previously listed identities
    for (const WeakFramesVideo& video : videos_) {
        listed.insert(video.identity);
    }
    videos_ = std::move(videos);
    // Match by identity first; if gone (e.g. video was re-scored with a new
    // identity), fall back to a unique newly added line with the same (file,
    // reference) pair so sibling CVVDP display rows are never confused (#221).
    const auto find = [this, &listed](const VideoRef& ref) {
        const auto by_identity = std::ranges::find(videos_, ref.identity, &WeakFramesVideo::identity);
        if (by_identity != videos_.end() || ref.file.empty()) {
            return by_identity;
        }
        const auto alike = [&](const WeakFramesVideo& video) {
            return video.result->distorted == ref.file && video.result->source == ref.reference &&
                   !listed.contains(video.identity);
        };
        const auto first = std::find_if(videos_.begin(), videos_.end(), alike);
        return first != videos_.end() && std::count_if(videos_.begin(), videos_.end(), alike) == 1 ? first
                                                                                                    : videos_.end();
    };
    const auto wanted = find(wanted_);
    const int index = videos_.empty() ? -1 : wanted == videos_.end() ? 0 : static_cast<int>(wanted - videos_.begin());
    split_->setVisible(!videos_.empty());
    empty_note_->setVisible(videos_.empty());
    {
        const QSignalBlocker blocker(videos_table_);
        videos_table_->setRowCount(static_cast<int>(videos_.size()));
        for (std::size_t i = 0; i < videos_.size(); ++i) {
            // Display shortened name with full name in tooltip.
            auto* name = cell(videos_[i].shown.isEmpty() ? videos_[i].label : videos_[i].shown, false);
            name->setToolTip(videos_[i].label);
            videos_table_->setItem(static_cast<int>(i), 0, name);
        }
    }
    fit_videos_height();
    if (index >= 0) {
        const WeakFramesVideo& video = videos_[static_cast<std::size_t>(index)];
        const bool same = editor_ != nullptr && find(chosen_) - videos_.begin() == index;
        {
            const QSignalBlocker blocker(videos_table_);
            videos_table_->setCurrentCell(index, 0);
        }
        if (same && wanted_.file == video.result->distorted && wanted_.reference == video.result->source) {
            wanted_.identity = video.identity;  // track re-scored video's new identity
        }
        if (same && metric_keys(*video.result) == keys_) {
            chosen_.identity = video.identity;
            refresh();  // keep current rules while refreshing scores
        } else {
            choose_video(index);
        }
    } else {
        chosen_.identity.clear();
        metric_ = nullptr;
        refresh();
    }
}

void WorstFramesTab::set_range(std::optional<std::pair<int, int>> range) {
    if (range != range_) {
        range_ = range;
        refresh();
    }
}

void WorstFramesTab::set_segment_profiles(std::vector<SegmentProfile> profiles, const std::string& in_use) {
    profiles_ = std::move(profiles);
    if (profiles_.empty()) {
        profiles_.push_back({"", SegmentRules{}});
    }
    bool started = false;
    {
        const QSignalBlocker blocker(profile_combo_);  // preserve current unsaved edits
        const QString picked = profile_combo_->currentData().toString();
        const bool first = profile_combo_->count() == 0;
        profile_combo_->clear();
        for (const SegmentProfile& profile : profiles_) {
            profile_combo_->addItem(profile.name.empty() ? app::tr("Default") : qt_text(profile.name),
                                    qt_text(profile.name));
        }
        // Match profile names case-insensitively; fall back to `in_use` if deleted.
        int index = first ? -1 : profile_combo_->findData(picked, Qt::UserRole, Qt::MatchFixedString);
        if (index < 0) {
            index = profile_combo_->findData(qt_text(in_use), Qt::UserRole, Qt::MatchFixedString);
        }
        started = first;
        profile_combo_->setCurrentIndex(std::max(index, 0));
    }
    if (started && editor_ != nullptr) {
        start_from_profile();
        refresh();
        return;
    }
    const SegmentProfile* profile = picked_profile();
    saved_ = profile != nullptr ? profile->rules : SegmentRules{};
    saved_.ranges.clear();
    // Sync unshown conditions from the updated profile unless a preset was loaded.
    if (!preset_loaded_ && editor_ != nullptr) {
        unshown_ = conditions_not_on(saved_.conditions, keys_);
        editor_->set_remembered(saved_.conditions);
    }
    show_saved_state();
}

void WorstFramesTab::set_worst_count(int count) {
    if (count < 1) {
        count = worst_frame_counts.front();
    }
    count = std::min(count, most_worst_frames);
    const auto found = std::find(worst_frame_counts.begin(), worst_frame_counts.end(), count);
    const bool custom = found == worst_frame_counts.end();
    {
        const QSignalBlocker blocker(count_combo_);
        count_combo_->setCurrentIndex(custom ? static_cast<int>(worst_frame_counts.size())
                                             : static_cast<int>(found - worst_frame_counts.begin()));
        const QSignalBlocker spin_blocker(count_spin_);
        count_spin_->setValue(count);
        count_spin_->setVisible(custom);
    }
    count_ = count;
    refresh_worst(rules());
}

// ------------------------------------------------------------------ Selection

void WorstFramesTab::choose_video(int index) {
    if (index < 0 || static_cast<std::size_t>(index) >= videos_.size()) {
        return;
    }
    const WeakFramesVideo& video = videos_[static_cast<std::size_t>(index)];
    chosen_ = ref_of(video);
    if (wanted_.identity.empty()) {
        wanted_ = chosen_;
    }
    keys_ = metric_keys(*video.result);
    // Reserve height for metric lines so Details does not jump during hover,
    // capped so scoring many metrics does not crush the controls above.
    const int reserved = static_cast<int>(keys_.size() + 5) * details_->fontMetrics().lineSpacing();
    details_->setMinimumHeight(std::min(reserved, theme::scaled(220)));
    // Pick preferred metric if present, else keep current metric, else first available.
    const std::string previous = metric_ != nullptr ? std::string(metric_->key) : std::string();
    const std::string key = has_metric(preferred_) ? preferred_
                            : has_metric(previous) ? previous
                            : keys_.empty()        ? ""
                                                   : keys_.front();
    metric_ = key.empty() ? nullptr : &metric_definition(key);
    fill_metric_bar();
    // Rebuild the rules editor for this video's scored metrics.
    const SegmentRules shown = editor_ != nullptr ? editor_->rules() : SegmentRules{};
    delete editor_;
    editor_ = new SegmentRulesEditor(keys_, true);
    editor_->wrap_long_options();
    connect(editor_, &SegmentRulesEditor::changed, this, [this] { refresh(); });
    editor_holder_->layout()->addWidget(editor_);
    // Splice dynamically created editor into the Tab chain right after Save as new profile.
    editor_->follow_in_tab_order(save_new_button_);
    const auto on_its_metrics = [this](const WeakCondition& condition) { return has_metric(condition.key); };
    // Enable only presets that have at least one condition on this video's metrics.
    QMenu* presets = preset_button_->menu();
    presets->clear();
    presets->setToolTipsVisible(true);
    for (const SegmentPreset& preset : segment_presets()) {
        QAction* action = presets->addAction(app::tr(preset.name));
        const bool usable = std::ranges::any_of(preset.rules.conditions, on_its_metrics);
        action->setEnabled(usable);
        action->setToolTip(usable ? app::tr(preset.about)
                                  : app::tr(preset.about) + " " +
                                        app::tr("This video has no scores of the metrics it uses."));
        connect(action, &QAction::triggered, this, [this, &preset] { load_preset(preset); });  // static registry ref
    }
    const bool keep = !shown.conditions.empty() && std::ranges::all_of(shown.conditions, on_its_metrics);
    if (keep) {
        // Re-absorb any previously unshown conditions that apply to this video.
        SegmentRules taken = shown;
        std::vector<WeakCondition> still_unshown;
        for (const WeakCondition& condition : unshown_) {
            if (on_its_metrics(condition)) {
                taken.conditions.push_back(condition);
            } else {
                still_unshown.push_back(condition);
            }
        }
        unshown_ = std::move(still_unshown);
        editor_->set_remembered(saved_.conditions);
        editor_->set_rules(taken);
    } else {
        start_from_profile();
    }
    refresh();
}

// Rebuilds the metric tabs and pills in `keys_` order, selecting `metric_`.
void WorstFramesTab::fill_metric_bar() {
    {
        const QSignalBlocker blocker(metric_bar_);
        while (metric_bar_->count() > 0) {
            metric_bar_->removeTab(0);
        }
        for (const std::string& key : keys_) {
            const int tab = metric_bar_->addTab(qt_text(metric_definition(key).short_label));
            metric_bar_->setTabData(tab, qt_text(key));
            if (metric_ != nullptr && key == metric_->key) {
                metric_bar_->setCurrentIndex(tab);
            }
        }
    }
    metric_pills_->rebuild();  // rebuild explicitly since bar signals were blocked
}

// Reorders metric pills and editor options after global metric-order changes.
void WorstFramesTab::reorder_metrics() {
    const WeakFramesVideo* video = chosen_video();
    if (video == nullptr || editor_ == nullptr) {
        return;
    }
    keys_ = metric_keys(*video->result);
    fill_metric_bar();
    editor_->set_keys(keys_);  // does not emit changed()
    refresh();
}

void WorstFramesTab::prefer_metric(const std::string& key) {
    preferred_ = key;
    if (metric_ == nullptr || metric_->key != key) {
        choose_metric(key);  // applies if the current video has this metric
    }
}

void WorstFramesTab::choose_metric(const std::string& key) {
    if (!has_metric(key)) {
        return;
    }
    metric_ = &metric_definition(key);
    {
        const QSignalBlocker blocker(metric_bar_);
        for (int tab = 0; tab < metric_bar_->count(); ++tab) {
            if (metric_bar_->tabData(tab).toString().toStdString() == key) {
                metric_bar_->setCurrentIndex(tab);
            }
        }
    }
    metric_pills_->rebuild();  // rebuild explicitly since bar signals were blocked
    // Only the plotted scores changed. Segments depend on the rules and frame range.
    if (!building_) refresh_metric(rules());
}

std::string WorstFramesTab::profile_name() const { return profile_combo_->currentData().toString().toStdString(); }

SegmentProfile* WorstFramesTab::picked_profile() {
    const auto profile = std::ranges::find(profiles_, profile_name(), &SegmentProfile::name);
    return profile == profiles_.end() ? nullptr : &*profile;
}

bool WorstFramesTab::has_metric(const std::string& key) const { return std::ranges::count(keys_, key) != 0; }

void WorstFramesTab::start_from_profile() {
    if (editor_ == nullptr) {
        return;
    }
    const SegmentProfile* profile = picked_profile();
    saved_ = profile != nullptr ? profile->rules : SegmentRules{};
    saved_.ranges.clear();
    unshown_ = conditions_not_on(saved_.conditions, keys_);
    preset_loaded_ = false;
    editor_->set_remembered(saved_.conditions);
    editor_->set_rules(saved_);
    if (editor_->condition_count() == 0 && metric_ != nullptr) {
        // Profile has no condition on this video's metrics; seed with a default condition.
        if (const MetricDefinition* metric = starting_metric(keys_, metric_->key)) {
            SegmentRules start = saved_;
            start.conditions = {default_weak_condition(*metric)};
            editor_->set_rules(start);
        }
    }
}

void WorstFramesTab::load_preset(const SegmentPreset& preset) {
    // Replace all rules (including unshown ones for Save to profile) with the preset.
    unshown_ = conditions_not_on(preset.rules.conditions, keys_);
    preset_loaded_ = true;
    editor_->set_remembered(preset.rules.conditions);
    editor_->set_rules(preset.rules);
    refresh();
}

SegmentRules WorstFramesTab::rules() const {
    SegmentRules rules = editor_ != nullptr ? editor_->rules() : SegmentRules{};
    if (range_) {
        rules.ranges.push_back({range_->first, range_->second});
    }
    return rules;
}

SegmentRules WorstFramesTab::rules_to_save() const {
    SegmentRules saving = editor_ != nullptr ? editor_->rules() : SegmentRules{};
    saving.conditions.insert(saving.conditions.end(), unshown_.begin(), unshown_.end());
    return saving;
}

const WeakFramesVideo* WorstFramesTab::chosen_video() const {
    const auto found = std::ranges::find(videos_, chosen_.identity, &WeakFramesVideo::identity);
    return found == videos_.end() ? nullptr : &*found;
}


// --------------------------------------------------------------------- Layout

void WorstFramesTab::fit_videos_height() { fit_table_height(videos_table_, 5); }

void WorstFramesTab::arrange_lists() {
    // Lay out side-by-side when both tables fit without horizontal scrolling;
    // otherwise stack vertically.
    if (lists_layout_ == nullptr || work_ == nullptr) {
        return;
    }
    const int room = work_->width();
    const int padding = 60;  // card margins + inter-card spacing
    const int needed = worst_width_ + segments_width_ + padding;
    const QBoxLayout::Direction direction = needed <= room ? QBoxLayout::LeftToRight : QBoxLayout::TopToBottom;
    if (lists_layout_->direction() != direction) {
        lists_layout_->setDirection(direction);
    }
}

void WorstFramesTab::fit_list(QTableWidget* table, int& width) {
    // Resize once per fill rather than on resize events (~27 ms for 1000 rows; #180).
    table->horizontalHeader()->resizeSections(QHeaderView::ResizeToContents);
    width = natural_width(table);
    arrange_lists();
}

bool WorstFramesTab::eventFilter(QObject* watched, QEvent* event) {
    if (watched == work_ && event->type() == QEvent::Resize) {
        arrange_lists();
    }
    return QWidget::eventFilter(watched, event);
}

}  // namespace vml::app
