// MainWindow UI construction: tabs, Videos workspace controls, title buttons, and tab order.
#include "comparison_file_controller.h"
#include "main_window.h"
#include "options_controller.h"
#include "run_controller.h"
#include "waiting_note.h"
#include "main_window_hosts.h"

#include <QAction>
#include <QCheckBox>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QMenu>
#include <QPushButton>
#include <QTimer>
#include <QVBoxLayout>

#include <utility>

#include "bd_rate_panel.h"
#include "bitrate_panel.h"
#include "chart.h"
#include "click_twice.h"
#include "cvvdp_display_dialog.h"
#include "export_queue.h"
#include "exports.h"
#include "ffmpeg_presence.h"
#include "file_writes.h"
#include "frame_compare_panel.h"
#include "graph_panel.h"
#include "i18n.h"
#include "keyboard.h"
#include "label_widgets.h"
#include "layout_widgets.h"
#include "metric_list.h"
#include "metric_order.h"
#include "options_panel.h"
#include "popup_panel.h"
#include "quick_save.h"
#include "remembered_videos.h"
#include "result_tabs.h"
#include "run_status.h"
#include "run_waits.h"
#include "saved_results_panel.h"
#include "series_colors.h"
#include "settings_panel.h"
#include "theme.h"
#include "title_bar.h"
#include "update_offer.h"
#include "video_lines.h"
#include "video_names.h"
#include "window_exports.h"
#include "window_helpers.h"
#include "window_shortcuts.h"
#include "worst_frames_tab.h"
#include "vml/append.h"
#include "vml/metrics.h"
#include "vml/segment_profiles.h"

// Always qualify app::tr() here: Q_OBJECT introduces QObject::tr(), which
// would shadow app::tr() and bypass the app's translation catalog.
namespace vml::app {

// --------------------------------------------------------------- Construction

void MainWindow::build_ui() {
#ifdef _WIN32
    // Install VML Modern's custom title bar as the menu widget before the
    // window is first shown (TitleBar::prepare).
    if (TitleBar::wanted()) {
        title_bar_ = new TitleBar(this);
        title_bar_->prepare();
        setMenuWidget(title_bar_);
    }
#endif
    auto* central = new QWidget;
    setCentralWidget(central);
    auto* root = new QVBoxLayout(central);

    ffmpeg_->build_banner_row(root);

    // Every tab except Video Compare wraps its content in ScrollingPage.
    tabs_ = new QuietTabWidget;
    root->addWidget(tabs_, 1);

    build_status_row(root);
    build_videos_tab();
    build_graph_tab();
    build_worst_frames_tab();
    build_video_compare_tab();
    // Wire ResultTabs once Graph, Worst Frames, and Video Compare exist.
    result_tabs_ = std::make_unique<ResultTabs>(ResultTabs::Window{
        .rows = rows_,
        .settings = settings_,
        .settings_changed = [this] { settings_changed(); },
        .tabs = *tabs_,
        .graph = *graph_panel_,
        .worst = *worst_tab_,
        .compare = *frame_compare_panel_,
        .colors = *video_colors_,
        .notify_info = [this](const QString& text) { notify_info(text); },
        .rows_shown = [this] { remembered_->changed(); },
    });
    build_bitrate_tab();
    build_bd_rate_tab();
    build_saved_results_tab();
    build_settings_tab();
    connect(tabs_, &QTabWidget::currentChanged, this, [this](int index) { on_tab_changed(index); });
    build_tab_corner();
    // Wire WindowExports once all panels and the Export button exist.
    window_exports_ = std::make_unique<WindowExports>(WindowExports::Window{
        .window = *this,
        .rows = rows_,
        .settings = settings_,
        .exports = *exports_,
        .dialogs = dialogs_,
        .graph = *graph_panel_,
        .saved_results = *saved_results_panel_,
        .bitrate = *bitrate_panel_,
        .tabs = *tabs_,
        .table = videos_->table(),
        .export_button = *tab_export_button_,
        .settled =
            [this](const RowData& row_data, const std::vector<std::string>& failed) {
                return settled_for_export(metrics_.requested_metrics(row_data),
                                          metrics_.reusable_metric_keys(row_data), failed);
            },
        .saved_facts = [this](const RowData& row_data,
                              const ComparisonResult& shown) { return saved_facts(row_data, shown); },
        .machine = [this] { return run_controller_->current_machine(); },
        .settings_changed = [this] { settings_changed(); },
    });
    make_title_buttons();
    put_tab_order_ends();
    // Start focus on the tab bar so Ctrl+Tab and arrow keys work immediately
    // (otherwise Qt focuses VML Modern's title bar progress button).
    tabs_->tabBar()->setFocus(Qt::OtherFocusReason);
    name_tabs_by(tabs_);  // Sync "Go to tab" action labels with tab titles.
    shortcuts_ = std::make_unique<WindowShortcuts>(WindowShortcuts::Window{
        .window = *this,
        .tabs = *tabs_,
        .table = videos_->table(),
        .settings = settings_,
        .buttons = {.add_files = *add_files_button_,
                    .choose_reference = *source_browse_button_,
                    .import_run = *load_button_,
                    .calculate = *run_button_,
                    .pause = *pause_button_,
                    .cancel = *cancel_button_,
                    .export_all = *tab_export_button_,
                    .remove_selected = *remove_selected_button_},
        .built_settings_panel = [this] { return settings_panel_; },
        .open_shortcut_settings =
            [this] {
                settings_panel().show_shortcuts_section();
                tabs_->setCurrentWidget(settings_page_);
            },
    });
    // Wire RunWaits once Calculate, Cancel, and the waiting note exist.
    waits_ = std::make_unique<RunWaits>(RunWaits::Window{
        .window = *this,
        .run = *run_button_,
        .cancel = *cancel_button_,
        .note = *reads_note_,
        .status = *status_label_,
        .status_to_restore = [this] { return status_to_restore(); },
        .show_status = [this](const QString& text) { show_status(text); },
        .restore_status = [this](const QString& before) { restore_status(before); },
        .start_again = [this] { run_controller_->on_run_clicked(false); },
        .notify_info = [this](const QString& text) { notify_info(text, note_from::run); },
    });
    add_dev_tools();
}

void MainWindow::build_tab_corner() {
    // Top-right corner of the tab bar: Export button (preceded by title buttons
    // when no custom title bar is used). Status and action feedback live below.
    if (tab_corner_ != nullptr) {
        return;
    }
    tab_corner_ = new QWidget;
    auto* corner = new QHBoxLayout(tab_corner_);
    corner->setContentsMargins(0, 0, 0, 0);
    corner->setSpacing(6);
    // Top/right margin prevents VML Modern's 1px tab-pane overlap from clipping
    // the Export button's rounded top/right border (no bottom margin so the
    // bottom border isn't clipped in the tight corner height).
    theme::modern_margins(tab_corner_, QMargins(0, 1, 2, 0));
    tab_export_button_ = new QPushButton(app::tr("Export"));
    tab_export_button_->setObjectName("tabExportButton");
    tab_export_button_->setIcon(export_icon(tab_export_button_));
    tab_export_button_->setIconSize(QSize(20, 16));  // 16x16 glyph plus 4px trailing gap.
    tab_export_button_->setToolTip(app::tr("Export everything for these videos: results, per-frame scores, graphs, "
                                           "worst frames and weak segments, as Settings > Storage > Exports include "
                                           "says."));
    PopupPanel::open_on_press(tab_export_button_, [this] { window_exports_->open_panel(); });
    corner->addWidget(tab_export_button_);
    tabs_->setCornerWidget(tab_corner_, Qt::TopRightCorner);
    tab_corner_->show();
}

void MainWindow::build_status_row(QVBoxLayout* root) {
    // Single status bar below the tabs: elided status text on the left (place_status_line),
    // ExportIndicator on the right, visible from every tab.
    auto* status_row = new QHBoxLayout;
    // Align status text horizontally with the running-video lines above it.
    const int edge = style()->pixelMetric(QStyle::PM_LayoutLeftMargin);
    const bool from_right = layoutDirection() == Qt::RightToLeft;  // Layouts don't mirror explicit margins.
    status_row->setContentsMargins(from_right ? 0 : edge, 0, from_right ? edge : 0, 0);
    status_label_ = new ElidedLabel;
    status_label_->setObjectName("statusLine");
    QSizePolicy keeps_place = status_label_->sizePolicy();
    keeps_place.setRetainSizeWhenHidden(true);  // The indicator stays at the right on every tab.
    status_label_->setSizePolicy(keeps_place);
    status_row->addWidget(status_label_, 1);
    status_row->addWidget(export_indicator_);
    root->addLayout(status_row);
#ifdef VML_NATIVE_PLAYBACK
    // Pre-warm native playback on hover over the Video Compare tab (~130 ms
    // setup) so first frames appear faster when the user clicks.
    tabs_->tabBar()->setMouseTracking(true);
    tabs_->tabBar()->installEventFilter(this);
#endif
}

std::function<std::string()> MainWindow::export_dir_setting() const {
    return [this] { return settings_.export_dir; };
}

void MainWindow::build_videos_tab() {
    auto* videos_page = new QWidget;
    auto* videos_layout = new QVBoxLayout(videos_page);
    videos_layout->setContentsMargins(0, 0, 0, 0);
    // Stack table above options (no splitter, which let either section collapse)
    // so the video table gets the full window width and all spare vertical space.
    videos_layout->addWidget(build_files_panel(), 1);
    // Detect installed GPU vendors so OptionsPanel shows relevant GPU controls.
    detected_gpu_vendors_ = detected_gpu_vendors();
    options_panel_ = new OptionsPanel(detected_gpu_vendors_);
    show_device_rows();
    connect(options_panel_, &OptionsPanel::field_edited, this,
            [this](PanelField field) { options_controller_->on_panel_field_edited(field); });
    connect(options_panel_, &OptionsPanel::model_chosen, this,
            [this](int index) { options_controller_->on_model_changed(index); });
    connect(options_panel_, &OptionsPanel::cvvdp_preset_chosen, this,
            [this](int index) { options_controller_->on_cvvdp_preset_chosen(index); });
    connect(options_panel_, &OptionsPanel::cvvdp_resize_toggled, this,
            [this](bool checked) { options_controller_->on_cvvdp_resize_toggled(checked); });
    connect(options_panel_, &OptionsPanel::cvvdp_add_requested, this,
            [this] { options_controller_->on_cvvdp_add_preset(); });
    connect(options_panel_, &OptionsPanel::cvvdp_edit_requested, this,
            [this] { options_controller_->on_cvvdp_edit_display(); });
    connect(options_panel_, &OptionsPanel::cvvdp_delete_requested, this,
            [this] { options_controller_->on_cvvdp_delete_preset(); });
    connect(options_panel_, &OptionsPanel::cvvdp_other_display_requested, this,
            [this] { options_controller_->on_cvvdp_other_display_requested(); });
    connect(options_panel_, &OptionsPanel::scale_direction_chosen, this,
            [this](int index) { options_controller_->on_scale_direction_combo_changed(index); });
    connect(options_panel_, &OptionsPanel::film_grain_chosen, this,
            [this](bool with) { options_controller_->on_film_grain_chosen(with); });
    dialogs_ = standard_dialogs(this, export_dir_setting());
    videos_layout->addWidget(options_panel_, 0);
    // Keep run controls and live progress lines pinned below the scroll area so
    // they stay visible at minimum window height.
    auto* videos_tab = new QWidget;
    auto* videos_tab_layout = new QVBoxLayout(videos_tab);
    videos_tab_layout->setContentsMargins(0, 0, 0, 0);
    videos_tab_layout->addWidget(new ScrollingPage(videos_page), 1);
    videos_tab_layout->addWidget(build_run_panel(), 0);
    tabs_->addTab(videos_tab, app::tr("Videos"));
}

void MainWindow::build_graph_tab() {
    video_colors_ = new VideoColors(this);
    // Initialize graph line palette, custom per-video looks, and line width.
    video_colors_->set_palette(graph_palette_named(settings_.graph_palette));
    video_colors_->load_picked(settings_.graph_video_looks);
    set_chart_line_width(line_width_named(settings_.graph_line_width));
    connect(video_colors_, &VideoColors::picks_changed, this, [this] {
        settings_.graph_video_looks = video_colors_->picked_json();
        settings_changed();
    });
    // Sync Worst Frames immediately if visible (otherwise synced when opened).
    connect(video_colors_, &VideoColors::looks_changed, this, [this] {
        if (worst_tab_ != nullptr && tabs_->currentWidget() == worst_tab_) {
            result_tabs_->sync_worst_frames();
        }
    });
    graph_panel_ = new GraphPanel(video_colors_, session_.writes(), hosts_->chart_exports, hosts_->graph);
    graph_panel_->dialogs = standard_dialogs(graph_panel_, export_dir_setting());
    graph_panel_->set_preferred_metric(settings_.graph_metric);
    graph_panel_->set_video_name_rule(video_name_rule(settings_));
    graph_panel_->set_readout_style(
        readout_style(settings_.graph_readout, settings_.graph_readout_corner, settings_.graph_readout_flip));
    set_readout_text(readout_text_of(settings_.readout_text, settings_.readout_text_custom));
    tabs_->addTab(new ScrollingPage(graph_panel_), app::tr("Metric Graphs"));
}

void MainWindow::sync_segment_profiles() {
    auto [profiles, active] = selected_segment_profiles(settings_);
    const auto name = profiles[active].name;
    frame_compare_panel_->set_segment_rules(profiles[active].rules);
    worst_tab_->set_segment_profiles(std::move(profiles), name);
}

void MainWindow::build_worst_frames_tab() {
    // Worst Frames tab: worst individual frames and weak segments (#24).
    worst_tab_ = new WorstFramesTab(dialogs_, hosts_->chart_exports);
    worst_tab_->set_worst_count(settings_.graph_worst_frames);
    if (settings_.sync_metric_across_tabs) {
        worst_tab_->prefer_metric(settings_.graph_metric);
    }
    connect(worst_tab_, &WorstFramesTab::rules_saved, this, [this](const std::string& profile, const SegmentRules& rules) {
        store_segment_profile(settings_, profile, rules);
        settings_changed();
    });
    connect(worst_tab_, &WorstFramesTab::count_changed, this, [this](int count) {
        settings_.graph_worst_frames = count;
        settings_changed();
        if (frame_compare_panel_ != nullptr) {
            frame_compare_panel_->set_worst_count(count);  // Sync Video Compare's worst-frame stepper.
        }
    });
    connect(worst_tab_, &WorstFramesTab::open_requested, this,
            [this](const std::string& identity, int frame, const WorstFrameList& list) {
                result_tabs_->show_in_video_compare(identity, frame, list);
            });
    tabs_->addTab(new ScrollingPage(worst_tab_), app::tr("Worst Frames"));
}

void MainWindow::build_video_compare_tab() {
    frame_compare_panel_ =
        new FrameComparePanel(preview_color_mode_from(settings_.frame_preview_color_mode),
                              settings_.compare_decoded_videos, session_.work(), hosts_->frame_compare);
    connect(frame_compare_panel_, &FrameComparePanel::worst_stop_shown, worst_tab_, &WorstFramesTab::keep_worst_frame);
    // Sync worst-frame count, weak-segment rules, and active metric with other tabs.
    frame_compare_panel_->set_worst_count(settings_.graph_worst_frames);
    sync_segment_profiles();
    if (settings_.sync_metric_across_tabs) {
        frame_compare_panel_->prefer_metric(settings_.graph_metric);
    }
    connect(frame_compare_panel_, &FrameComparePanel::color_mode_changed, this, [this](const QString& mode) {
        settings_.frame_preview_color_mode = mode.toStdString();  // Persist preview colour mode.
        settings_changed();
    });
    frame_compare_panel_->set_video_name_rule(video_name_rule(settings_));
    frame_compare_panel_->set_loop_seconds(settings_.compare_loop_before_ms / 1000.0,
                                           settings_.compare_loop_after_ms / 1000.0);
    // Restore persisted loop toggle state.
    frame_compare_panel_->set_loop_on(settings_.compare_loop);
    connect(frame_compare_panel_, &FrameComparePanel::loop_changed, this, [this](bool on) {
        settings_.compare_loop = on;
        settings_changed();
    });
    connect(frame_compare_panel_, &FrameComparePanel::loop_seconds_changed, this, [this](double before, double after) {
        settings_.compare_loop_before_ms = static_cast<int>(std::lround(before * 1000));
        settings_.compare_loop_after_ms = static_cast<int>(std::lround(after * 1000));
        settings_changed();
    });
    // Report still-frame export results on the status indicator rather than a dialog.
    connect(frame_compare_panel_, &FrameComparePanel::still_saved, this,
            [this](const QStringList& files) { exports_->report({files, {}, {}}); });
    connect(frame_compare_panel_, &FrameComparePanel::still_failed, this,
            [this](const QString& error) { exports_->report({{}, tr_message(error), tr_message(error)}); });
    tabs_->addTab(frame_compare_panel_, app::tr("Video Compare"));
}

void MainWindow::build_bitrate_tab() {
    // Maintains its own file list; completed runs auto-add their videos (on_job_finished).
    bitrate_panel_ = new BitratePanel(video_colors_, session_.work(), hosts_->chart_exports, hosts_->bitrate);
    bitrate_panel_->dialogs = standard_dialogs(bitrate_panel_, export_dir_setting());
    // Resolve exported-graph colours dynamically at each export write.
    export_queue_ = new ExportQueue({
        .parent = this,
        .bitrate = *bitrate_panel_,
        .style = [this] { return BundleStyle{video_colors_, hosts_->chart_exports.export_colours()}; },
        .submit = [this](const QString& description, std::function<QStringList()> write, bool quiet,
                         const QString& note, const QString& lacking) {
            exports_->submit(description, std::move(write), quiet, note, lacking, true);
        },
        .show_saving = [this](const QString& why) { export_indicator_->show_saving(why); },
        .resume_saving = [this] { export_indicator_->resume_saving(); },
    });
    export_indicator_->still_saving = [this] { return export_queue_->saving(); };
    // Forward per-video export requests from Metric Graphs' statistics menu.
    connect(graph_panel_, &GraphPanel::video_export_requested, this, [this](const std::string& identity) {
        window_exports_->export_graph({identity});
    });
    connect(graph_panel_, &GraphPanel::video_compare_requested, this,
            [this](const std::string& identity, int frame) { result_tabs_->show_in_video_compare(identity, frame, {}); });
    tabs_->addTab(new ScrollingPage(bitrate_panel_), app::tr("Bitrate Viewer"));
}

void MainWindow::build_bd_rate_tab() {
    // Pull runs from Metric Graphs, syncing them first.
    bd_rate_panel_ = new BdRatePanel(
        [this] {
            result_tabs_->sync_graph();
            return graph_panel_->runs();
        },
        hosts_->chart_exports);
    bd_rate_panel_->dialogs = standard_dialogs(bd_rate_panel_, export_dir_setting());
    // Keep BD-rate's "Add videos" button state in sync with plotted runs.
    connect(graph_panel_, &GraphPanel::lines_changed, bd_rate_panel_, &BdRatePanel::scored_videos_changed);
    tabs_->addTab(new ScrollingPage(bd_rate_panel_), app::tr("BD-rate"));
}

void MainWindow::build_saved_results_tab() {
    saved_results_panel_ = new SavedResultsPanel(settings_, dialogs_, *file_writes_, hosts_->saved_results);
    connect(saved_results_panel_, &SavedResultsPanel::listed, this, [this] { hosts_->saved_results.forget_videos(); });
    connect(saved_results_panel_, &SavedResultsPanel::open_requested, this,
            [this](const std::vector<LoadedSavedResult>& results) {
                // Plot opened saved results as distinct lines alongside live table rows.
                std::vector<GraphPanel::Run> runs;
                runs.reserve(results.size());
                for (const LoadedSavedResult& saved : results) {
                    runs.push_back({saved.result, app::tr("{name} (saved)", {{"name", saved.label}}),
                                    "saved:" + platform::path_text(saved.folder)});
                }
                if (!runs.empty()) {
                    graph_panel_->add_runs(runs);
                    tabs_->setCurrentIndex(tab_graph);
                }
            });
    connect(saved_results_panel_, &SavedResultsPanel::export_requested, this,
            [this](SavedResultsPanel::Export kind, const std::vector<LoadedSavedResult>& results) {
                window_exports_->export_saved_results(kind, results);
            });
    connect(saved_results_panel_, &SavedResultsPanel::deleted, this, [this] {
        if (settings_panel_ != nullptr) {
            settings_panel_->refresh_status();
        }
    });
    connect(saved_results_panel_, &SavedResultsPanel::columns_changed, this, [this] {
        settings_.saved_results_column_widths = saved_results_panel_->column_widths();
        settings_.saved_results_hidden_columns = saved_results_panel_->hidden_columns();
        settings_changed();
    });
    tabs_->addTab(new ScrollingPage(saved_results_panel_), app::tr("Saved Results"));
}

void MainWindow::build_settings_tab() {
    settings_page_ = new ScrollingPage(new QWidget);  // Populated lazily in settings_panel().
    tabs_->addTab(settings_page_, app::tr("Settings"));
    connect(saved_results_panel_, &SavedResultsPanel::scores_settings_requested, this, [this] {
        settings_panel().show_saved_results_section();
        tabs_->setCurrentWidget(settings_page_);
    });
}

SettingsPanel& MainWindow::settings_panel() {
    if (settings_panel_ != nullptr) {
        return *settings_panel_;
    }
    settings_panel_ = new SettingsPanel(settings_, *file_writes_, dialogs_, hosts_->settings);
    connect(settings_panel_, &SettingsPanel::restart_needed, this, [this](const QString& what) { offer_restart(what); });
    connect(settings_panel_, &SettingsPanel::import_restart_requested, this, [this] {
        restart_for_import_ = true;
        restart_on_close_ = true;
        close();
        if (!closing_) {
            restart_for_import_ = false;  // Close was cancelled; imported settings apply on next launch.
            restart_on_close_ = false;
        }
    });
    connect(settings_panel_, &SettingsPanel::defaults_changed, this, [this] { on_default_settings_changed(); });
    connect(settings_panel_, &SettingsPanel::decoded_videos_changed, frame_compare_panel_,
            &FrameComparePanel::set_decoded_videos);
    connect(settings_panel_, &SettingsPanel::ffmpeg_folder_changed, ffmpeg_.get(), [this] { ffmpeg_->recheck(); });
    connect(settings_panel_, &SettingsPanel::shortcuts_requested, shortcuts_.get(),
            [this] { shortcuts_->show_list(); });
    connect(settings_panel_, &SettingsPanel::keyboard_shortcuts_changed, shortcuts_.get(),
            [this] { shortcuts_->use_settings(); });
    shortcuts_->use_settings();  // Update Keyboard shortcuts button tooltip (e.g. F1).
    // When metric sync is enabled, align Worst Frames and Video Compare to Metric Graphs.
    connect(settings_panel_, &SettingsPanel::metric_sync_turned_on, result_tabs_.get(),
            [this] { result_tabs_->metric_sync_turned_on(); });
    connect(settings_panel_, &SettingsPanel::saved_results_cleared, this, [this] { on_saved_results_cleared(); });
    // Apply current run-lock state to the newly constructed Settings panel.
    settings_panel_->set_run_active(run_controller_->active());
    settings_page_->setWidget(settings_panel_);  // Replaces and deletes the placeholder widget.
    // Re-fix tab order so lazily built Settings controls precede the status bar.
    put_tab_order_ends();
    settings_panel_->setAutoFillBackground(false);  // Let the tab pane background show through.
    return *settings_panel_;
}

void MainWindow::put_tab_order_ends() {
    // Keep Tab focus in visual reading order: title buttons -> tab bar ->
    // corner widgets -> active tab contents -> status bar indicator. Needed
    // because corner/status widgets are built early and Settings is built lazily.
    std::vector<QWidget*> status;
    std::vector<QWidget*> corner;
    std::vector<QWidget*> export_button;
    QWidget* last = nullptr;  // Last focusable control outside corner and status bar.
    for (QWidget* widget = nextInFocusChain(); widget != this; widget = widget->nextInFocusChain()) {
        if (widget->focusPolicy() == Qt::NoFocus) {
            continue;
        }
        if (export_indicator_->isAncestorOf(widget)) {
            status.push_back(widget);
        } else if (tab_corner_->isAncestorOf(widget)) {
            // Order corner widgets visually: title buttons (if placed here), then Export.
            const bool title = title_buttons_ != nullptr && title_buttons_->isAncestorOf(widget);
            (title ? corner : export_button).push_back(widget);
        } else {
            last = widget;
        }
    }
    append(corner, export_button);
    const auto chain = [](QWidget* after, const std::vector<QWidget*>& widgets) {
        for (QWidget* widget : widgets) {
            if (after != nullptr) {
                QWidget::setTabOrder(after, widget);
            }
            after = widget;
        }
    };
    chain(last, status);
    // Place corner widgets immediately after the tab bar and its scroll arrows.
    QWidget* bar = tabs_->tabBar();
    while (bar->nextInFocusChain() != this && tabs_->tabBar()->isAncestorOf(bar->nextInFocusChain())) {
        bar = bar->nextInFocusChain();
    }
    chain(bar, corner);
}

void MainWindow::show_theme_in_title() {
    title_buttons_->set_theme(QString::fromStdString(settings_.theme), QString::fromStdString(settings_.light_look),
                              QString::fromStdString(settings_.dark_look));
}

void MainWindow::make_title_buttons() {
    if (tabs_ == nullptr) {
        return;  // Still constructing the window; called again after build_tab_corner().
    }
    if (title_buttons_ != nullptr) {
        return;
    }
#ifdef _WIN32
    if (title_bar_ != nullptr) {
        title_buttons_ = title_bar_->buttons();
    }
#endif
    if (title_buttons_ == nullptr) {
        // Without a custom title bar (non-Windows or high-contrast theme),
        // place title buttons in the tab-bar corner to the left of Export.
        title_buttons_ = new TitleButtons;
        static_cast<QBoxLayout*>(tab_corner_->layout())->insertWidget(0, title_buttons_);
        tab_corner_->layout()->setAlignment(title_buttons_, Qt::AlignBottom);  // Align with the tab pane edge.
        title_buttons_->show();
    }
    show_theme_in_title();
    status_->show_badge();
    connect(title_buttons_, &TitleButtons::progress_clicked, this, [this] { tabs_->setCurrentIndex(0); });
    connect(title_buttons_, &TitleButtons::progress_panel_opening, this, [this] { status_->show_badge(); });
    connect(title_buttons_, &TitleButtons::theme_chosen, this, [this](const QString& value) {
        settings_panel().choose_theme(value);
        show_theme_in_title();
    });
    connect(title_buttons_, &TitleButtons::look_chosen, this, [this](bool dark, const QString& value) {
        settings_panel().choose_look(dark, value);
        show_theme_in_title();
    });
    connect(title_buttons_, &TitleButtons::theme_menu_opening, this, [this] { show_theme_in_title(); });
    // Update badge popup is wired in UpdateOffer::offer().
}


QWidget* MainWindow::build_files_panel() {
    // Unboxed container holding the reference card and the test-videos card.
    files_box_ = new QGroupBox;
    theme::set_role(files_box_, "unboxed");
    auto* files_layout = new QVBoxLayout(files_box_);

    QBoxLayout* reference_layout = nullptr;
    files_layout->addWidget(theme::container("card", false, &reference_layout));
    add_reference_row(reference_layout);
    auto* tests_card = new QWidget;
    tests_card->setObjectName("testsCard");
    theme::set_role(tests_card, "card");
    auto* tests_layout = new QVBoxLayout(tests_card);
    tests_layout->setContentsMargins(0, 0, 0, 0);
    QBoxLayout* table_area = nullptr;
    tests_layout->addWidget(theme::container("padding", false, &table_area), 1);
    // Group the table heading and table with an explicit gap so the metric
    // picker button doesn't touch the table header.
    auto* table_block = new QVBoxLayout;
    table_block->setSpacing(0);
    table_block->addLayout(build_table_heading());
    // Spacer widget whose layout margin scales dynamically with text size.
    auto* heading_gap = new QWidget;
    heading_gap->setObjectName("tableHeadingGap");
    heading_gap->setSizePolicy(QSizePolicy::Preferred, QSizePolicy::Fixed);
    new QVBoxLayout(heading_gap);
    theme::modern_margins(heading_gap, QMargins(0, 8, 0, 0));
    table_block->addWidget(heading_gap);
    build_test_table();
    table_block->addWidget(&videos_->table(), 1);
    table_area->addLayout(table_block, 1);
    // Wrap footer buttons onto a second line on narrow windows / long locales (#KI-38).
    auto* footer_strip = new WrapRow;
    theme::set_role(footer_strip, "footer");
    theme::modern_margins(footer_strip, QMargins(14, 8, 14, 8));  // Match theme::container footer padding.
    footer_strip->setObjectName("testsFooter");
    tests_layout->addWidget(footer_strip);
    files_layout->addWidget(tests_card, 1);
    const std::vector<QWidget*> file_buttons = add_file_buttons(footer_strip->flow());

    // Lock action buttons individually during a run rather than disabling the
    // parent QGroupBox, which would also disable the table's scrollbar.
    file_action_widgets_ = {source_browse_button_};
    append(file_action_widgets_, file_buttons);
    file_action_widgets_.push_back(metrics_button_);
    return files_box_;
}

// Build the Reference video input row (path edit, Browse button, and media info).
void MainWindow::add_reference_row(QBoxLayout* layout) {
    auto* source_row = new QHBoxLayout;
    auto* title = title_label(app::tr("Reference"));
    title->setContentsMargins(0, 0, 10, 0);
    source_row->addWidget(title);
    // Supports typing/pasting paths (confirmed on Enter or focus-out) and drag-and-drop.
    source_edit_ = new QLineEdit;
    source_edit_->setPlaceholderText(app::tr("Drop a video here, paste its path, or click Browse"));
    source_edit_->setAccessibleName(app::tr("Reference"));
    connect(source_edit_, &QLineEdit::editingFinished, this, [this] { on_source_path_entered(); });
    source_edit_->installEventFilter(this);
    source_browse_button_ = new QPushButton(app::tr("Browse"));
    connect(source_browse_button_, &QPushButton::clicked, this, [this] { on_browse_source(); });
    source_row->addWidget(source_edit_, 1);
    source_row->addWidget(source_browse_button_);
    layout->addLayout(source_row);
    source_info_label_ = new QLabel(app::tr("No reference selected."));
    theme::style(source_info_label_, "color: {muted};");
    layout->addWidget(source_info_label_);
}

// Build the Test videos card heading row (title, hint, metric picker, and Save button).
QHBoxLayout* MainWindow::build_table_heading() {
    metrics_button_ = new QPushButton(app::tr("Add/remove metrics"));
    metrics_button_->setToolTip(
        app::tr("Choose which metrics appear in the test-video table. A hidden metric is not calculated; scores "
                "already saved for it come back when it is shown again. Also available by right-clicking the column "
                "headers."));
    PopupPanel::open_on_press(metrics_button_, [this] {
        show_metrics_panel(metrics_button_->mapToGlobal(metrics_button_->rect().bottomLeft()),
                           metrics_button_->mapToGlobal(metrics_button_->rect().bottomRight()), metrics_button_);
    });
    auto* table_heading = new QHBoxLayout;
    auto* title = title_label(app::tr("Test videos"));
    title->setContentsMargins(0, 0, 10, 0);  // Gap between title and hint.
    table_heading->addWidget(title, 0, Qt::AlignBottom);
    auto* table_hint = new QLabel(
        app::tr("Test videos to compare against the reference. Check rows to calculate; select rows to edit their "
                "settings below. Metric header shortcuts apply to all rows.") +
        " " +
        app::tr("Drop video files here to add them, drag rows to reorder them, and click a column heading to sort."));
    // Wrap so long translations don't inflate the window's minimum width.
    table_hint->setWordWrap(true);
    theme::set_role(table_hint, "hint");
    table_heading->addWidget(table_hint, 1, Qt::AlignBottom);
    // Shows visible/total metric count (updated by apply_metric_visibility).
    metrics_count_label_ = new QLabel;
    theme::style(metrics_count_label_, "color: {muted};");
    metrics_count_label_->setContentsMargins(10, 0, 4, 0);
    table_heading->addWidget(metrics_count_label_, 0, Qt::AlignBottom | Qt::AlignRight);
    table_heading->addWidget(metrics_button_, 0, Qt::AlignBottom);
    // Quick-save button for selected rows (or all scored rows if none selected, #224).
    videos_save_ = new SaveButton(app::tr("Save results"), SaveKind::data);
    videos_save_->why_not = [this] {
        return window_exports_->export_menu_rows().empty() ? nothing_scored_text()
               : quick_formats(settings_).empty()               ? no_format_text()
                                                                  : QString();
    };
    videos_save_->describe = [this] {
        return quick_save_tooltip(window_exports_->rows_save_text(), quick_formats(settings_));
    };
    videos_save_->save = [this] { window_exports_->save_rows_results(); };
    videos_save_->save_as = [this](QMenu& menu) { window_exports_->fill_videos_quick_menu(menu); };
    table_heading->addWidget(videos_save_, 0, Qt::AlignBottom);
    return table_heading;
}

void MainWindow::build_test_table() {
    videos_ = std::make_unique<VideosTable>(VideosTable::Window{
        .rows = rows_,
        .removal_locked =
            [this] { return remove_selected_button_ != nullptr && !remove_selected_button_->isEnabled(); },
        .highlighted = [this] { return highlight_check_->isChecked(); },
        .before_best_worst = [this] { videos_save_->refresh(); },
    });
    VideosTable* videos = videos_.get();
    connect(videos, &VideosTable::metric_moved, this,
            [this](const std::vector<std::string>& order) { apply_metric_order(order); });
    connect(videos, &VideosTable::header_tick_toggled, this,
            [this](int column, bool checked) { on_metric_column_toggled(column, checked); });
    connect(videos, &VideosTable::remove_clicked, this, [this](int row) { remove_distorted_rows({row}); });
    connect(videos, &VideosTable::header_menu_requested, this,
            [this](const QPoint& global) { show_metrics_panel(global); });
    connect(videos, &VideosTable::menu_requested, this, [this](const QPoint& position) { show_table_menu(position); });
    connect(videos, &VideosTable::selection_changed, this,
            [this] { options_controller_->on_table_selection_changed(); });
    connect(videos, &VideosTable::metric_ticked, this,
            [this](int row, int column, bool checked) { on_metric_ticked(row, column, checked); });
    connect(videos, &VideosTable::files_dropped, this,
            [this](const QStringList& paths) { on_files_dropped_on_table(paths); });
    connect(videos, &VideosTable::rows_dragged, this,
            [this](const QList<int>& rows, int target) { on_rows_dragged(rows, target); });
    connect(videos, &VideosTable::heading_clicked, this, [this](int column) { on_header_clicked(column); });
    connect(videos, &VideosTable::list_changed, this, &MainWindow::on_list_changed);
    rows_removed_timer_.setSingleShot(true);
    rows_removed_timer_.setInterval(0);
    connect(&rows_removed_timer_, &QTimer::timeout, this, [this] {
        result_tabs_->sync_frame_compare();
        bitrate_viewer_follows_videos();
    });
    // Seed column header checkboxes from the same defaults new rows receive.
    QMap<int, bool> header_ticks;
    for (const MetricColumn& item : metric_columns()) {
        if (!metric_definition(item.key).is_plane()) {  // Plane metrics follow their parent metric.
            header_ticks.insert(item.column,
                                default_metric_ticked(default_options_, default_extra_metric_keys_, item.column));
        }
    }
    videos_->build(header_ticks, [this] { apply_metric_visibility(); });
}

void MainWindow::apply_metric_order(std::vector<std::string> order) {
    if (ordered_metrics(order) == ordered_metrics({})) {
        order.clear();  // Store empty for default order so newly added metrics slot in naturally.
    }
    if (order == settings_.metric_order) {
        return;
    }
    settings_.metric_order = std::move(order);
    settings_changed();
    set_metric_order(settings_.metric_order);  // Notify all metric lists via metric_order_signal.
}

// Build the table footer buttons and Highlight checkbox; returns buttons locked during a run.
std::vector<QWidget*> MainWindow::add_file_buttons(FlowLayout* buttons) {
    auto* add_button = new QPushButton(app::tr("Add files"));
    add_files_button_ = add_button;
    connect(add_button, &QPushButton::clicked, this, [this] { on_add_distorted(); });
    auto* add_resample_button = new QPushButton(app::tr("Add resolution test"));
    add_resample_button_ = add_resample_button;
    add_resample_button->setToolTip(
        app::tr("Calculates selected metrics for downscaling the reference to a lower resolution and scaling it back "
                "up -- no separate test file needed."));
    connect(add_resample_button, &QPushButton::clicked, this, [this] { on_add_resample_test(); });
    auto* remove_button = new QPushButton(app::tr("Remove selected"));
    remove_selected_button_ = remove_button;
    theme::set_role(remove_button, "quiet");  // Borderless text-button style in VML Modern.
    connect(remove_button, &QPushButton::clicked, this, [this] { on_remove_distorted(); });
    remove_all_button_ = new QPushButton(app::tr("Remove all"));
    theme::set_role(remove_all_button_, "quiet");
    connect(remove_all_button_, &QPushButton::clicked, this, [this] { on_remove_all_distorted(); });
    start_over_button_ = new QPushButton(app::tr("Start over"));
    theme::set_role(start_over_button_, "quiet");
    start_over_button_->setToolTip(app::tr("Clears the reference and removes every test video, for a new "
                                           "comparison. Saved results are kept."));
    connect(start_over_button_, &QPushButton::clicked, this, [this] { on_start_over(); });
    // Shows Start over's two-click warning when armed, or a note about items
    // removed by a reference change (length warnings live on run_notice_).
    footer_note_ = new QLabel;
    footer_note_->setObjectName("videosFooterNote");
    footer_note_->setTextFormat(Qt::PlainText);
    theme::set_role(footer_note_, "hint");
    footer_note_->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);  // Never inflate window width.
    click_twice_ = new ClickTwice(this);
    connect(click_twice_, &ClickTwice::changed, this, [this] { show_footer_note(); });
    // Import a saved run file as a table row (locked during runs since it may change the reference).
    load_button_ = new QPushButton(app::tr("Import run file..."));
    load_button_->setToolTip(
        app::tr("Loads a previously exported JSON or CSV results file so you can view its scores and graphs "
                "without recalculating."));
    connect(load_button_, &QPushButton::clicked, this, [this] { on_load_saved_run(); });
    // Save/open comparison list files (CLI --save-list / --list format; locked during runs).
    auto* comparison_button = new QPushButton(app::tr("Comparison file"));
    comparison_button->setToolTip(
        app::tr("Save the current reference, test videos, and metric choices to a comparison list file "
                "(compatible with the CLI --list option), or open a saved one."));
    auto* comparison_menu = new QMenu(comparison_button);
    comparison_menu->addAction(app::tr("Save comparison..."), this, [this] { comparison_files_->save(); });
    comparison_menu->addAction(app::tr("Open comparison..."), this, [this] { comparison_files_->open(); });
    comparison_button->setMenu(comparison_menu);
    // Keep adding, removing, and trailing controls grouped together when wrapping.
    auto* adding = new QHBoxLayout;
    adding->setContentsMargins(0, 0, 0, 0);
    adding->addWidget(add_button);
    adding->addWidget(add_resample_button);
    adding->addWidget(load_button_);
    adding->addWidget(comparison_button);
    buttons->addLayout(adding);
    buttons->add_separator(theme::separator());  // Separator between add and remove groups (hidden at line breaks).
    auto* removing = new QHBoxLayout;
    removing->setContentsMargins(0, 0, 0, 0);
    removing->addWidget(remove_button);
    removing->addWidget(remove_all_button_);
    removing->addWidget(start_over_button_);
    buttons->addLayout(removing);
    auto* end = new QHBoxLayout;
    end->setContentsMargins(0, 0, 0, 0);
    end->addSpacing(8);
    end->addWidget(footer_note_, 1);  // Fill remaining space on the footer row.
    // Disarm "Start over" if the user clicks any other footer action.
    for (QPushButton* other : {add_button, add_resample_button, load_button_, remove_button, remove_all_button_}) {
        connect(other, &QPushButton::clicked, click_twice_, &ClickTwice::disarm);
    }
    connect(comparison_menu, &QMenu::aboutToShow, click_twice_, &ClickTwice::disarm);
    highlight_check_ = new QCheckBox(app::tr("Highlight best/worst scores"));
    highlight_check_->setToolTip(
        app::tr("Highlights the highest score in green and lowest score in red for each metric column when "
                "comparing multiple test videos."));
    highlight_check_->setChecked(settings_.highlight_best_worst);
    connect(highlight_check_, &QCheckBox::toggled, this, [this](bool on) { on_highlight_toggled(on); });
    end->addWidget(highlight_check_);
    buttons->add_end(end);
    // Re-check run-tick state whenever table rows or cell checkboxes change.
    QAbstractItemModel* model = videos_->table().model();
    const auto table_changed = [this] {
        status_->check_ticks_soon();
        // Clear the "removed by reference change" footer note on insert or removal.
        if (!removed_note_.isEmpty()) {
            removed_note_.clear();
            removed_note_tip_.clear();
            show_footer_note();
        }
    };
    connect(model, &QAbstractItemModel::rowsInserted, this, table_changed);
    connect(model, &QAbstractItemModel::rowsRemoved, this, table_changed);
    // Sorting or dragging changes the order in the completed run's tick snapshot.
    connect(model, &QAbstractItemModel::layoutChanged, status_.get(), &RunStatus::check_ticks_soon);
    connect(model, &QAbstractItemModel::modelReset, status_.get(), &RunStatus::check_ticks_soon);
    connect(model, &QAbstractItemModel::dataChanged, this, [this](const QModelIndex&, const QModelIndex&,
                                                                const QList<int>& roles) {
        // Repainting best/worst scores cannot change the run selection. Empty roles mean any change.
        if (roles.size() == 1 && (roles.front() == Qt::BackgroundRole || roles.front() == Qt::ForegroundRole)) return;
        status_->check_ticks_soon();
    });
    // Refresh Save results button availability when the table selection changes.
    connect(videos_->table().selectionModel(), &QItemSelectionModel::selectionChanged, this,
            [this] { videos_save_->refresh(); });
    return {add_button,    add_resample_button, load_button_,      comparison_button,
            remove_button, remove_all_button_,  start_over_button_};
}

QWidget* MainWindow::build_run_panel() {
    auto* panel = new QWidget;
    auto* layout = new QVBoxLayout(panel);

    auto* run_row = new QHBoxLayout;
    run_button_ = new QPushButton(app::tr("Calculate metrics"));
    theme::set_role(run_button_, "primary");
    connect(run_button_, &QPushButton::clicked, this,
            [this] { run_controller_->on_run_clicked(true); });  // Ignore clicked(bool).
    pause_button_ = new QPushButton(app::tr("Pause"));
    pause_button_->setEnabled(false);
    pause_button_->setCheckable(true);
    // Connect toggled rather than clicked: screen readers activate checkable
    // buttons via toggle actions that do not emit clicked().
    connect(pause_button_, &QPushButton::toggled, this,
            [this](bool paused) { run_controller_->on_pause_toggled(paused); });
    cancel_button_ = new QPushButton(app::tr("Cancel"));
    cancel_button_->setEnabled(false);
    connect(cancel_button_, &QPushButton::clicked, this, [this] { run_controller_->on_cancel_clicked(); });
    run_row->addWidget(run_button_);
    run_row->addWidget(pause_button_);
    run_row->addWidget(cancel_button_);
    // Shown while a queued run waits for probes or GPU checks (wait_for_reads).
    reads_note_ = new WaitingNote;
    run_row->addSpacing(8);
    run_row->addWidget(reads_note_);
    // Inline warning for length mismatches or run refusals beside Calculate metrics.
    run_row->addSpacing(12);
    run_notice_ = new WarningNote;
    run_notice_->setObjectName("runNotice");
    run_row->addWidget(run_notice_, 1);
    layout->addLayout(run_row);

    layout->addWidget(video_lines_);
    layout->addStretch(1);
    return panel;
}


}  // namespace vml::app
