// MainWindow shutdown, close deferral, and restart lifecycle.
#include "main_window.h"

#include <QApplication>
#include <QCloseEvent>
#include <QProcess>
#include <QTimer>

#include <chrono>

#include "bitrate_panel.h"
#include "export_queue.h"
#include "file_writes.h"
#include "frame_compare_panel.h"
#include "i18n.h"
#include "main_window_alignment.h"
#include "remembered_videos.h"
#include "run_controller.h"
#include "run_notifications.h"
#include "run_status.h"
#include "run_waits.h"
#include "saved_results_panel.h"
#include "settings_panel.h"
#include "stream_records.h"
#include "title_bar.h"
#include "vml/isolated.h"
#include "vml/session.h"
#include "window_helpers.h"

// Always qualify app::tr() here: Q_OBJECT introduces QObject::tr(), which
// would shadow app::tr() and bypass the app's translation catalog.
namespace vml::app {

void MainWindow::close_when_idle() {
    if (closing_) {
        close();
    }
}

bool MainWindow::working() const {
    return !read_batches_.empty() || tasks_.busy() || bars_ahead_.busy() || frame_compare_panel_->busy() ||
           bitrate_panel_->busy() || asked_children_ending() > 0;
}

void MainWindow::closeEvent(QCloseEvent* event) {
    if (!ask_close_during_run(event)) {
        return;
    }
    // Defer closing until background work stops so workers don't write into
    // destroyed widgets; cancel everything and re-trigger close once idle.
    if (!closing_) {
        start_closing();
    }
    if (hold_close(event)) {
        return;
    }
    report_unsaved_settings();
    restart_if_asked();
    QMainWindow::closeEvent(event);
}

bool MainWindow::ask_close_during_run(QCloseEvent* event) {
    // Confirm before aborting an active run (skip during OS session shutdown).
    if (!closing_ && run_controller_->active() && settings_.confirm_close_during_run && !qApp->isSavingSession()) {
        const std::optional<CloseAnswer> answer = dialogs_.ask_close_during_run();
        if (!answer) {
            event->ignore();  // User chose to keep running.
            return false;
        }
        if (answer->dont_ask_again) {
            settings_.confirm_close_during_run = false;
            settings_changed();
        }
    }
    return true;
}

void MainWindow::start_closing() {
    closing_ = true;
    close_clock_.start();
    // If no run is active, hide the window immediately while decoders/reads
    // wind down so Video Compare doesn't flash black before closing; restore
    // visibility only if shutdown takes noticeably long (see hold_close).
    closing_unseen_ = !run_controller_->running();
    closing_since_ = clock_();
    if (closing_unseen_) {
        setWindowOpacity(0.0);
    }
    // Flush pending Settings edits before cancelling background tasks (saving
    // can trigger a cache lookup that stop_background_reads() then cancels).
    // SettingsPanel is lazily constructed, so skip if never opened.
    if (settings_panel_ != nullptr) {
        settings_panel_->save_pending_edit();
    }
    // Save window geometry and remembered videos immediately (OS shutdown may
    // terminate the process before async cleanup finishes).
    remember_on_close();
    settings_writer_.wait_until_saved(settings_save_wait);
    waits_->stop_all();  // Prevent queued runs from starting.
    run_controller_->cancel_if_running();
    frame_compare_panel_->cancel();
    bitrate_panel_->cancel();
    // Flush pending exports without waiting for unfinished bitrate reads; any
    // graph rendering continues across hold_close() ticks.
    export_queue_->write_ready(true);
    stream_records_->set_reporting({}, {});  // Stop posting status updates to the window.
    stream_records_->stop();                 // Unfinished stream records resume on next save.
    cancel_stream_check();
    stop_background_reads();
}

bool MainWindow::hold_close(QCloseEvent* event) {
    // Wait for pending settings/cache writes and UI-thread export rendering
    // (don't block this thread while exports are actively drawing on it).
    const bool drawing = export_queue_->drawing();
    const std::chrono::milliseconds wait(drawing ? 0 : 500);
    const bool written = session_.writes().wait_until_idle(wait) && settings_writer_.wait_until_saved(wait);
    // Also wait briefly after work stops for any run-end notification to send
    // (clock starts once `busy` clears so slow cancellations don't eat the window).
    const bool busy = working() || run_controller_->running() || !written || drawing;
    if (busy) {
        close_clock_.restart();
    }
    const bool notifying = notifications_->pending() > 0 && close_clock_.elapsed() < notification_close_wait_ms;
    // Reveal the window if invisible shutdown exceeds unseen_close_limit_s so
    // the app doesn't look hung with a hidden window.
    const bool unseen_too_long = busy && clock_() - closing_since_ >= unseen_close_limit_s;
    if (closing_unseen_ && (busy || notifying) &&
        (run_controller_->running() || !written || notifying || unseen_too_long)) {
        closing_unseen_ = false;
        setWindowOpacity(1.0);  // Show closing status message below.
    }
    if (closing_unseen_ && busy) {
        QTimer::singleShot(200, this, [this] { close_when_idle(); });
        event->ignore();
        return true;
    }
    if (busy || notifying) {
        // Pin the closing message on the status line so run ticks don't overwrite it.
        const QString message = busy ? app::tr("Finishing up; the window will close automatically.")
                                     : app::tr("Sending run notification; the window will close automatically.");
        status_->hold(message);
        show_status(message);
        place_status_line();
        QTimer::singleShot(200, this, [this] { close_when_idle(); });
        event->ignore();
        return true;
    }
    return false;
}

void MainWindow::remember_on_close() {
    // Persist window geometry (normal size + Qt geometry blob) and remembered
    // videos unless restarting to apply freshly imported settings.
    const bool keep_window = settings_.remember_window_position || settings_.remember_window_size;
    if (keep_window && !restart_for_import_) {
        settings_.window_geometry = saveGeometry().toBase64().toStdString();
#ifdef _WIN32
        settings_.window_place = title_bar_ != nullptr ? title_bar_->place() : std::string();
#endif
        const QRect normal = normalGeometry().isValid() ? normalGeometry() : geometry();
        settings_.window_width = normal.width();
        settings_.window_height = normal.height();
    }
    if ((keep_window || settings_.remember_videos) && !restart_for_import_) {
        // Don't overwrite remembered videos while startup restore is still in flight.
        if (!remembered_->still_reopening()) {
            remembered_->store();
        }
        save_settings();  // Any write failure is reported in report_unsaved_settings().
    }
}

void MainWindow::restart_if_asked() {
    if (restart_on_close_) {
        // Relaunch with the same executable, arguments, and environment (preserving
        // portable profile vars) once all state has been flushed.
        QProcess restarted;
        restarted.setProgram(QCoreApplication::applicationFilePath());
        restarted.setArguments(QCoreApplication::arguments().mid(1));
        if (restart_dev_language_) {
            QProcessEnvironment environment = QProcessEnvironment::systemEnvironment();
            if (restart_dev_language_->isEmpty()) {
                environment.remove(QStringLiteral("VML_DEV_LANGUAGE"));
            } else {
                environment.insert(QStringLiteral("VML_DEV_LANGUAGE"), *restart_dev_language_);
            }
            restarted.setProcessEnvironment(environment);
        }
        restarted.startDetached();
    }
}

void MainWindow::offer_restart(const QString& what) {
    if (what.isEmpty()) {  // Reverted to previous value: dismiss any restart banner.
        export_indicator_->dismiss_note(restart_note_);
        restart_note_.clear();
        return;
    }
    // Prompt to restart for settings that only take effect at startup (e.g.
    // language); during a run, show a persistent indicator note instead.
    if (run_controller_->active()) {
        restart_note_ = what + " " + app::tr("Restart VideoMetricsLab once the run ends.");
        export_indicator_->show_note(restart_note_, ExportIndicator::Note::kept);
        return;
    }
    Message message;
    message.kind = MessageKind::question;
    message.title = app::tr("Restart to apply");
    message.headline = what;
    message.text = settings_.remember_videos
                       ? app::tr("Restart VideoMetricsLab now? Your open videos will be restored.")
                       : app::tr("Restart VideoMetricsLab now? Your open videos will not be restored ({setting}).",
                                 {{"setting", app::tr("Settings") + " > " + app::tr("General") + " > " +
                                                  app::tr("Remember last open reference and test videos")}});
    message.buttons = {{app::tr("Restart now"), MessageButton::Role::primary},
                       {app::tr("Later"), MessageButton::Role::plain}};
    message.default_button = 0;
    message.escape_button = 1;
    if (dialogs_.message(message).button == 0 && !run_controller_->active()) {
        restart_on_close_ = true;
        close();
        if (!closing_) {
            restart_on_close_ = false;  // Close was cancelled; don't restart later.
        }
        return;
    }
    restart_note_ = what;
    export_indicator_->show_note(what, ExportIndicator::Note::kept);  // Keep reminder until dismissed.
}


}  // namespace vml::app
