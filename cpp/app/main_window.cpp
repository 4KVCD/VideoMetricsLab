#include "comparison_file_controller.h"
#include "export_indicator.h"
#include "main_window.h"
#include "main_window_alignment.h"
#include "main_window_hosts.h"
#include "options_controller.h"
#include "run_controller.h"
#include "saved_results_panel.h"
#include "vml/session.h"
#include "vml/settings_keys.h"
#include "waiting_note.h"

#include "quick_save.h"
#include "remembered_videos.h"
#include "popup_panel.h"
#include "result_tabs.h"
#include "run_notifications.h"
#include "run_status.h"
#include "run_waits.h"

#include <QMenu>
#include <QAction>
#include <QApplication>
#include <QCheckBox>
#include <QCloseEvent>
#include <QEvent>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QPalette>
#include <QProcess>
#include <QPushButton>
#include <QScreen>
#include <QStyleHints>
#if defined(__linux__) && QT_VERSION >= QT_VERSION_CHECK(6, 10, 0)
#include <QAccessibilityHints>
#endif
#include <QTimer>
#include <QVBoxLayout>

#include <chrono>
#include <cmath>
#include <tuple>
#include <utility>

#include "bd_rate_panel.h"
#include "bitrate_panel.h"
#include "export_queue.h"
#include "exports.h"
#include "cvvdp_display_dialog.h"
#include "ffmpeg_presence.h"
#include "file_writes.h"
#include "frame_compare_panel.h"
#include "graph_panel.h"
#include "worst_frames_tab.h"
#include "i18n.h"
#include "label_widgets.h"
#include "keyboard.h"
#include "layout_widgets.h"
#include "metric_list.h"
#include "metric_order.h"
#include "options_panel.h"
#include "chart.h"
#include "series_colors.h"
#include "settings_panel.h"
#include "stream_records.h"
#include "theme.h"
#include "video_lines.h"
#include "video_names.h"
#include "window_exports.h"
#include "window_shortcuts.h"
#include "click_twice.h"
#include "title_bar.h"
#include "update_offer.h"
#include "vml/app_log.h"
#include "vml/append.h"
#include "vml/ffmpeg_tools.h"
#include "vml/hardware_decoding.h"
#include "vml/isolated.h"
#include "vml/metrics.h"
#include "vml/platform/system.h"
#include "vml/segment_profiles.h"
#include "vml/vship.h"
#include "window_helpers.h"

// Always qualify app::tr() here: Q_OBJECT introduces QObject::tr(), which
// would shadow app::tr() and bypass the app's translation catalog.
namespace vml::app {

namespace {

const app_log::Logger logger("vml.main_window");

// Default initial size when none is saved: 1440x900, capped at 90% of the
// screen's available area so it fits on scaled 1080p laptops (minimum size
// 1070x650 still applies).
QSize default_window_size(const QScreen* screen) {
    const QSize preferred(1440, 900);
    if (screen == nullptr) {
        return preferred;
    }
    const QSize room = screen->availableGeometry().size();
    return preferred.boundedTo(QSize(room.width() * 9 / 10, room.height() * 9 / 10));
}

// Clamp the unshown window inside the available area of its target screen
// (falling back to the primary screen) so a saved position from another
// monitor or DPI never opens partly off-screen.
void fit_on_its_screen(QWidget& window) {
    QScreen* screen = QGuiApplication::screenAt(window.geometry().center());
    if (screen == nullptr) {
        screen = QGuiApplication::primaryScreen();
    }
    if (screen == nullptr) {
        return;
    }
    const QRect fitted = fit_inside(window.geometry(), screen->availableGeometry());
    window.resize(fitted.size());
    window.move(fitted.topLeft());
}

}  // namespace

// ====================================================================== Window

MainWindow::MainWindow(Settings settings, Session& session, std::future<ToolsStatus> tools_checked)
    : settings_(std::move(settings)),
      given_settings_(settings_),
      settings_writer_(settings_),
      session_(session),
      comparison_files_(std::make_unique<ComparisonFileController>(*this)),
      options_controller_(std::make_unique<OptionsController>(*this)),
      run_controller_(std::make_unique<RunController>(*this)),
      alignment_(make_alignment_state()) {
    setWindowTitle(QStringLiteral("VideoMetricsLab %1").arg(VML_VERSION));
    // Apply settings first so metric order, FFmpeg path, and row defaults are
    // set before tool checks or rows are created.
    set_metric_order(settings_.metric_order);  // Must run before any metric list is built.
    log_settings();
    [[maybe_unused]] const bool restored = restore_geometry();  // Used on Windows only.
    // Defaults for newly added rows; each row owns its own options copy.
    default_options_ = options_from_settings();
    settings_options_ = default_options_;
    default_extra_metric_keys_ = settings_.default_extra_metrics();
    hidden_metrics_ = hidden_metrics_of(settings_);

    // Construct run clock and progress widgets before build_ui() lays them out.
    clock_ = seconds_now;
    video_lines_ = new VideoLines(static_cast<int>(max_videos_in_flight), this);  // Placed in build_ui().
    status_ = std::make_unique<RunStatus>(RunStatus::Window{
        .book = run_controller_->book(),
        .lines = *video_lines_,
        .clock = clock_,
        .show_status = [this](const QString& text) { show_status(text); },
        .badge = [this] { return title_buttons_; },
        .run_active = [this] { return run_controller_->active(); },
        .row_index_of = [this](const RowData* row_data) { return rows_.index_of(row_data); },
        .ticks = [this] { return run_controller_->run_ticks(); },
        .clear_summary = [this] {
            const bool was_shown =
                !run_controller_->summary().isEmpty() && status_label_->full_text() == run_controller_->summary();
            run_controller_->clear_summary();
            if (was_shown) refresh_idle_status();
        },
    });
    // Background file writer for saved scores; failures report on the status
    // line rather than stealing focus with a modal dialog.
    file_writes_ = new FileWrites(session_.writes(), this);
    // Right-aligned status indicator for exports and action feedback (placed in build_ui()).
    export_indicator_ = new ExportIndicator;  // Details appear in a tooltip, not a dialog.
    notifications_ = std::make_unique<RunNotifications>(RunNotifications::Window{
        .window = *this,
        .indicator = *export_indicator_,
        .notify_failed = [this](const QString& line, const QString& from) { notify_failed(line, {}, from); },
    });
    exports_ = std::make_unique<Exports>(Exports::Parts{
        .settings = settings_,
        .dialogs = dialogs_,
        .writes = *file_writes_,
        .indicator = *export_indicator_,
        .queue_bundle = [this](PendingBundle bundle) { export_queue_->queue(std::move(bundle)); },
        .bitrate =
            [this](const std::filesystem::path& file, bool reference, const ComparisonResult& result,
                   const std::optional<std::filesystem::path>& saved_folder) {
                return window_exports_->bitrate_stats_of(file, reference, result, saved_folder);
            },
        .when_read =
            [this](std::vector<std::filesystem::path> files, std::function<void()> then) {
                return export_queue_->when_read(std::move(files), std::move(then));
            },
    });
    update_offer_ = new UpdateOffer({this, settings_, [this] { settings_changed(); }, [this] { return title_buttons_; },
                                     [this] { return cache_folder(); },
                                     [this] { return tabs_->currentIndex() != tab_frame_compare; }});
    stream_records_ = std::make_shared<StreamRecords>();
    // Marshal background stream-recording status updates onto the UI thread.
    stream_records_->set_reporting(
        [this](const std::filesystem::path& test) {
            QMetaObject::invokeMethod(
                this,
                [this, name = name_of(test)] {
                    show_stream_record_status(
                        app::tr("Recording stream fingerprint for {name} so remuxed copies reuse scores\xE2\x80\xA6",
                                {{"name", name}}));
                },
                Qt::QueuedConnection);
        },
        [this] { QMetaObject::invokeMethod(this, [this] { end_stream_record_status(); }, Qt::QueuedConnection); });
    connect(file_writes_, &FileWrites::write_failed, this, [this](const QString& description, const QString& error) {
        notify_failed(app::tr("Could not {description}: {error}", {{"description", description}, {"error", error}}));
    });

    // FFmpeg presence banner and startup tool check (run after build_ui()).
    ffmpeg_ = std::make_unique<FfmpegPresence>(
        FfmpegPresence::Window{
            .window = *this,
            .settings = settings_,
            .session = session_,
            .dialogs = dialogs_,
            .gpu_vendors = detected_gpu_vendors_,
            .built_settings_panel = [this] { return settings_panel_; },
            .save_settings =
                [this] {
                    save_settings();
                    when_settings_saved([this](const SettingsWriter::Failure& failure) {
                        if (failure) {
                            // Still applied for this session.
                            notify_failed(tr_message(QString::fromStdString(*failure)), {}, note_from::settings_save);
                        }
                    });
                },
            .notify_done = [this](const QString& text) { notify_done(text); },
            .notify_info = [this](const QString& text) { notify_info(text); },
            .tools_checked =
                [this] {
                    if (waits_ != nullptr) {
                        waits_->ffmpeg_checked();
                    }
                },
        },
        std::move(tools_checked));

    // Create before build_ui() since UI construction can trigger row callbacks.
    remembered_ = std::make_unique<RememberedVideos>(RememberedVideos::Window{
        .settings = settings_,
        .settings_changed = [this] { settings_changed(); },
        .rows = rows_,
        .reference_text =
            [this] {
                const auto pending = read_batches_.pending_reference();
                return (pending.isEmpty() ? shown_source_path() : pending).toStdString();
            },
        .reference_reading = [this] { return reading_reference(); },
        .run_active = [this] { return run_controller_->active(); },
        .closing = [this] { return closing_; },
        .choose_reference = [this](const std::filesystem::path& path) { choose_source(path); },
        .add_tests = [this](const std::vector<std::filesystem::path>& paths) { add_test_videos(paths); },
        .notify_info = [this](const QString& text) { notify_info(text); },
    });
    // Show keyboard focus ring (VML Modern) when navigating with keys.
    keyboard::install();
    hosts_ = std::make_unique<PanelHosts>(*this);  // Created before panels that reference them.
    build_ui();
#ifdef _WIN32
    // Restore exact Win32 window placement once the native frame exists (showEvent).
    if (restored && title_bar_ != nullptr) {
        title_bar_->restore_place(settings_.window_place);
    }
#endif
    // Minimum 1070x650 (or larger if content requires): 1070 prevents a
    // horizontal scrollbar on the Options panel in longer locales (e.g. en-XL).
    setMinimumSize(QSize(1070, 650).expandedTo(minimumSizeHint()));
    theme_refresh_due_ = false;
    // React to light/dark scheme changes from Settings or the OS.
    connect(QGuiApplication::styleHints(), &QStyleHints::colorSchemeChanged, this, [this] { theme_changed(); });
#if defined(__linux__) && QT_VERSION >= QT_VERSION_CHECK(6, 10, 0)
    if (const auto* accessibility = QGuiApplication::styleHints()->accessibility()) {
        connect(accessibility, &QAccessibilityHints::contrastPreferenceChanged, this, [this] { theme_changed(); });
    }
#endif
    use_saved_scores_settings();
    ffmpeg_->check(true);  // Startup check: verify both tools exist and FFmpeg version is sufficient.
    // Subscribe before adding any rows so metric availability updates once the
    // background Vship GPU probe finishes.
    on_vship_probe_finished([this] {
        QMetaObject::invokeMethod(this, [this] { on_vship_checked(); }, Qt::QueuedConnection);
    });
    // Restore remembered videos after ffmpeg_->check() so remux lookups have tool paths.
    remembered_->restore();
    options_controller_->on_table_selection_changed();
    if (!settings_.unopened.empty()) {
        // Settings failed to open; defaults are active and saves are blocked to avoid overwriting.
        notify_failed(tr_message(QString::fromStdString(settings_.unopened)));
    } else if (!settings_.damaged.empty()) {
        notify_failed(tr_message(QString::fromStdString(settings_.damaged)));
    }
}

void MainWindow::log_settings() const {
    const DeviceChoices devices = with_bundled_vships(settings_.default_devices);
    std::string elsewhere;
    for (const std::string_view key : metrics_with_a_device()) {
        if (devices.of(key) != MetricDevice::gpu) {
            elsewhere += (elsewhere.empty() ? " but " : ", ") + std::string(key) + " (" +
                         std::string(metric_device_word(devices.of(key))) + ")";
        }
    }
    logger.info(std::string("Settings: GPU decode ") + (settings_.default_gpu_decode ? "on" : "off") +
                ", VVC decoded on the " + (settings_.vvc_decode_on_gpu ? "GPU" : "CPU") +
                ", metrics on the GPU" + elsewhere + ", " +
                (settings_.more_gpu_metrics_at_once ? "twice as many at once" : "as many at once as fit a typical GPU") +
                ", saved results " + (settings_.use_cache ? "reused" : "not reused") + " (" +
                (settings_.cache_dir.empty() ? std::string("default folder") : settings_.cache_dir) + ")");
}

bool MainWindow::restore_geometry() {
    // Restore saved window position and/or size according to user preferences.
    // Returns true only when both position and size were restored.
    const bool position = settings_.remember_window_position;
    const bool size = settings_.remember_window_size;
    const bool read = (position || size) && !settings_.window_geometry.empty() &&
                      restoreGeometry(QByteArray::fromBase64(QByteArray::fromStdString(settings_.window_geometry)));
    if (read && position && !size) {
        // Remember position only: keep saved corner at the default size (unmaximized).
        setWindowState(windowState() & ~(Qt::WindowMaximized | Qt::WindowFullScreen));
        resize(default_window_size(screen()));
        fit_on_its_screen(*this);  // Ensure the resized window stays on-screen.
        fit_frame_due_ = true;
    } else if (read && size && !position) {
        // Remember size only: keep saved size/maximized state, centred on the primary screen.
        const Qt::WindowStates state = windowState();
        setWindowState(state & ~(Qt::WindowMaximized | Qt::WindowFullScreen));
        if (QScreen* room = QGuiApplication::primaryScreen(); room != nullptr) {
            setScreen(room);
            move(room->availableGeometry().center() - QPoint(width() / 2, height() / 2));
        }
        fit_on_its_screen(*this);  // Prevent title bar from clipping above a smaller screen.
        fit_frame_due_ = true;
        setWindowState(state);
    }
    if (!read) {
        // Fallback when no geometry blob exists or cannot be read: use saved
        // dimensions if non-default, otherwise the screen-bounded default size.
        const Settings defaults;
        const bool saved_size = size &&
                                (settings_.window_width != defaults.window_width ||
                                 settings_.window_height != defaults.window_height);
        resize(saved_size ? QSize(settings_.window_width, settings_.window_height) : default_window_size(screen()));
        // Center after resizing: Qt's initial placement used the pre-resize
        // geometry, which pushed a 1440x900 window off-screen on 4K @ 175% (#173).
        if (const QScreen* room = screen(); room != nullptr) {
            move(room->availableGeometry().center() - QPoint(width() / 2, height() / 2));
        }
    }
    return read && position && size;
}

MainWindow::~MainWindow() {
    closing_ = true;                    // Guard teardown even when destroyed without closeEvent.
    on_vship_probe_finished(nullptr);   // Unregister probe callback before destroying widgets.
    remembered_->forget_window();       // Drop pending restore callbacks.
    // Hide while widgets are still intact (hiding shifts focus, which triggers
    // source_edit_'s editingFinished handler).
    hide();
    // Cancel in-flight probes/lookups without waiting (tasks_ drops late callbacks).
    stop_background_reads();
    // Stop any active run and its child processes.
    run_controller_->cancel_if_running();
    run_controller_->wait_if_running();
    if (run_controller_->active()) {
        run_controller_->set_run_ui_active(false);  // Release system keep-awake lock.
    }
    // Disconnect signals before member destruction tears down child widgets.
    tabs_->disconnect(this);
    videos_->table().selectionModel()->disconnect(this);
    videos_->table().model()->disconnect(this);
}

void MainWindow::changeEvent(QEvent* event) {
    // React to palette updates (which arrive after colorSchemeChanged) and
    // ThemeChange (which fires when toggling Windows high-contrast themes).
    if (event->type() == QEvent::PaletteChange || event->type() == QEvent::ApplicationPaletteChange ||
        event->type() == QEvent::ThemeChange) {
        theme_changed();
    }
    QMainWindow::changeEvent(event);
}

void MainWindow::theme_changed() {
    // Coalesce bursts of palette/theme events; ignored during construction.
    if (!theme_refresh_due_) {
        theme_refresh_due_ = true;
        QTimer::singleShot(0, this, [this] { apply_theme_colours(); });
        // Refit content columns for the new style's padding and font metrics.
        videos_->refit_content_columns();
    }
}

void MainWindow::apply_theme_colours() {
    theme_refresh_due_ = false;
    // Skip redundant refreshes when both colorSchemeChanged and PaletteChange fire.
    const QPalette palette = QApplication::palette();
    const std::tuple<bool, unsigned, unsigned> applied{theme::is_dark(), palette.window().color().rgba(),
                                                       palette.highlight().color().rgba()};
    const std::optional<theme::SystemColours> contrast = theme::system_contrast();
    if (theme_applied_ == applied && contrast_applied_ == contrast) {
        return;
    }
    theme_applied_ = applied;
    contrast_applied_ = contrast;
    theme::refresh();
    make_title_buttons();  // Ensure title buttons exist when switching into VML Modern.
    if (title_buttons_ != nullptr) {
        show_theme_in_title();
        status_->show_badge();  // Refresh badge muted text colour.
    }
    videos_->recolour();
    videos_->apply_best_worst();    // Re-apply theme greens/reds on score cells.
    graph_panel_->refresh_theme();  // Refresh per-cell table colours too.
    bd_rate_panel_->refresh_theme();
    if (settings_panel_ != nullptr) {
        settings_panel_->refresh_theme();  // Refresh Appearance accent swatches.
    }
}

void MainWindow::show_status(const QString& text) {
    status_label_->set_text(text);  // Sets tooltip automatically when elided.
}

void MainWindow::place_status_line() { status_label_->setVisible(shown_tab_ == tab_videos || closing_); }

void MainWindow::notify_done(const QString& text) { export_indicator_->show_note(text); }

void MainWindow::notify_when_saved(const QString& text) {
    when_settings_saved([this, text](const SettingsWriter::Failure& failure) {
        if (!failure) {
            notify_done(text);
        }
    });
}

void MainWindow::notify_info(const QString& text, const QString& from) {
    export_indicator_->show_note(text, ExportIndicator::Note::info, {}, from);
}

bool MainWindow::reject_edit_during_run() {
    // Report on the indicator because active runs overwrite the status line every second.
    if (run_controller_->active()) {
        notify_info(not_during_a_run_text());
    }
    return run_controller_->active() || closing_;
}

std::vector<int> MainWindow::rows_to_change(const RowsModel::Held& held) {
    return reject_edit_during_run() ? std::vector<int>() : rows_.still_listed(held);
}

bool MainWindow::ask_to_change(const QString& title, const QString& text) {
    return dialogs_.ask(title, text) && !reject_edit_during_run();
}

void MainWindow::notify_failed(const QString& text, const QString& details, const QString& from) {
    export_indicator_->show_note(text, ExportIndicator::Note::failed, details, from);
}

void MainWindow::settings_changed(SettingsEditedIn where, const std::set<std::string>& imported) {
    const std::set<std::string> changed = changed_settings(given_settings_, settings_);
    if (changed.empty() && imported.empty() && !settings_writer_.failure()) {
        return;
    }
    save_settings(imported);
    when_settings_saved([this](const SettingsWriter::Failure& failure) {
        if (failure) {
            // Next settings edit retries the save and replaces this error note.
            notify_failed(tr_message(QString::fromStdString(*failure)), {}, note_from::settings_save);
        }
    });
    // Propagate setting changes to every view that displays them.
    if (changed_any(changed, weak_segment_keys)) {
        sync_segment_profiles();
    }
    if (changed_any(changed, video_name_keys)) {
        graph_panel_->set_video_name_rule(video_name_rule(settings_));
        frame_compare_panel_->set_video_name_rule(video_name_rule(settings_));
        if (tabs_->currentWidget() == worst_tab_) {
            result_tabs_->sync_worst_frames();  // Otherwise synced when next opened.
        }
    }
    if (changed.contains("graph_video_looks") && settings_.graph_video_looks != video_colors_->picked_json()) {
        video_colors_->load_picked(settings_.graph_video_looks);  // Loaded from an imported settings file.
    }
    if (changed_any(changed, graph_line_keys)) {
        video_colors_->set_palette(graph_palette_named(settings_.graph_palette));
        set_chart_line_width(line_width_named(settings_.graph_line_width));
    }
    if (changed_any(changed, graph_readout_keys)) {
        graph_panel_->set_readout_style(
            readout_style(settings_.graph_readout, settings_.graph_readout_corner, settings_.graph_readout_flip));
    }
    if (changed_any(changed, readout_text_keys)) {
        set_readout_text(readout_text_of(settings_.readout_text, settings_.readout_text_custom));
    }
    if (changed_any(changed, saved_score_keys)) {
        saved_results_panel_->scores_settings_changed();
    }
    // Only refresh SettingsPanel for external edits so we don't clobber active typing.
    if (settings_panel_ != nullptr && where == SettingsEditedIn::window) {
        settings_panel_->show_settings(changed);
    }
}

void MainWindow::save_settings(const std::set<std::string>& imported) {
    settings_writer_.save(settings_, imported);
    given_settings_ = settings_;
}

void MainWindow::when_settings_saved(std::function<void(const SettingsWriter::Failure&)> then) {
    settings_writer_.when_saved([this, then = std::move(then)](const SettingsWriter::Failure& failure) {
        QMetaObject::invokeMethod(
            this,
            [this, then, failure] {
                if (!closing_) {
                    then(failure);
                }
            },
            Qt::QueuedConnection);
    });
}

void MainWindow::report_unsaved_settings() {
    if (!settings_.unopened.empty() || qApp->isSavingSession()) {
        return;  // Unopened error was already shown at startup; skip on session shutdown.
    }
    std::set<std::string> unsaved = settings_writer_.unsaved();
    for (const char* place : {"window_width", "window_height", "window_geometry", "window_place"}) {
        unsaved.erase(place);
    }
    if (unsaved.empty()) {
        return;
    }
    Message message;
    message.kind = MessageKind::failure;
    message.title = app::tr("Settings");
    message.headline = tr_message(QString::fromStdString(*settings_writer_.failure()));
    dialogs_.message(message);
}

bool MainWindow::save_settings_now(const std::set<std::string>& imported) {
    // Wait longer than transient external file locks (SettingsWriter).
    constexpr std::chrono::milliseconds limit = std::chrono::seconds(10);
    settings_changed(SettingsEditedIn::settings_panel, imported);
    if (!settings_writer_.wait_until_saved(limit)) {
        notify_failed(tr_message(QStringLiteral("Could not save settings: settings.json is still being written")), {},
                      note_from::settings_save);
        return false;
    }
    return !settings_writer_.failure();
}

bool MainWindow::nativeEvent(const QByteArray& type, void* message, qintptr* result) {
#ifdef _WIN32
    if (title_bar_ != nullptr && title_bar_->native_event(message, result)) {
        return true;
    }
#endif
    return QMainWindow::nativeEvent(type, message, result);
}

void MainWindow::showEvent(QShowEvent* event) {
#ifdef _WIN32
    if (title_bar_ != nullptr) {
        title_bar_->attach();  // Native HWND exists once showEvent fires.
        title_bar_->measure_place();
    }
#endif
    QMainWindow::showEvent(event);
}

void MainWindow::setVisible(bool visible) {
    QMainWindow::setVisible(visible);
#ifdef _WIN32
    if (visible && title_bar_ != nullptr) {
        title_bar_->apply_place();
    }
    // Fit the visible Win32 frame inside the screen work area after TitleBar::attach().
    if (visible && fit_frame_due_) {
        fit_frame_due_ = false;
        QTimer::singleShot(0, this, [this] { fit_shown_frame(this); });
    }
#endif
}

// ------------------------------------------------------------------- Settings

VmafOptions MainWindow::options_from_settings() const {
    // Starting defaults for new rows; individual rows are edited in OptionsPanel.
    VmafOptions options;
    settings_.take_default_routes(options);
    settings_.take_default_metrics(options);
    return options;
}

void MainWindow::on_default_settings_changed() {
    use_saved_scores_settings();  // Apply immediately so active runs see updated cache settings.
    // Merge only the fields that changed in Settings, preserving recent
    // OptionsPanel choices (model, subsample, scaler) for newly added rows.
    const VmafOptions now = options_from_settings();
    take_changed_defaults(default_options_, settings_options_, now);
    settings_options_ = now;
    default_extra_metric_keys_ = settings_.default_extra_metrics();
    // Film grain default applies to all unchosen existing videos too; defer
    // row/panel updates until the active run finishes (on_run_ended).
    run_controller_->note_defaults_changed();
    if (alignment_settings_changed()) {
        refresh_length_note();  // Start or stop content-alignment checks as needed.
    }
    if (!run_controller_->active()) {
        start_cache_lookup(options_controller_->apply_film_grain_default());
        options_controller_->show_panel_film_grain();
        if (options_controller_->target_rows().empty()) {
            options_controller_->write_panel_options(default_options_);  // Sync column header ticks to new defaults.
        }
    }
}

// --------------------------------------------------------------- Update check

void MainWindow::fit_to_style() {
    videos_->fit_to_headings();
    bd_rate_panel_->fit_to_style();
}

void MainWindow::check_for_updates() { update_offer_->check(); }

bool MainWindow::cvvdp_default_automatic() const {
    return !cvvdp_preset_named(settings_.cvvdp_default_preset, settings_.cvvdp_presets_json);
}

CvvdpPreset MainWindow::new_row_cvvdp_preset() const {
    if (std::optional<CvvdpPreset> chosen =
            cvvdp_preset_named(settings_.cvvdp_default_preset, settings_.cvvdp_presets_json)) {
        return *chosen;
    }
    return automatic_cvvdp_preset(rows_.reference() ? &*rows_.reference() : nullptr);
}

void MainWindow::follow_reference_cvvdp() {
    // Update display and preset name on rows tracking Automatic CVVDP
    // (preserving each row's resize_to_display choice).
    const CvvdpPreset& preset = automatic_cvvdp_preset(rows_.reference() ? &*rows_.reference() : nullptr);
    for (const std::shared_ptr<RowData>& row_data : rows_) {
        if (row_data->cvvdp_automatic) {
            row_data->cvvdp.display = preset.settings.display;
            row_data->cvvdp_preset = preset.name;
        }
    }
    // Refresh OptionsPanel in case a selected row's display changed.
    options_controller_->refresh_selected_if_any();
}

}  // namespace vml::app
