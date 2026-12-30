// Pre-run wait state coordinator (run_waits.h).
#include "run_waits.h"

#include <QFutureWatcher>
#include <QPushButton>
#include <QtConcurrent/QtConcurrentRun>

#include <utility>

#include "i18n.h"
#include "label_widgets.h"
#include "waiting_note.h"

namespace vml::app {

RunWaits::RunWaits(Window window) : window_(std::move(window)) {}

void RunWaits::wait_for_reads(int awaited, bool reading) {
    // Hold the run request until probes/alignments finish; MainWindow restarts automatically
    // via reads_progressed() and plan_jobs() skips any video that failed to probe.
    if (!waits_for_reads_) {
        waits_for_reads_ = true;
        show_waiting(true);
    }
    show_awaited(awaited, reading);
}

void RunWaits::show_awaited(int awaited, bool reading) {
    // Report probes before alignment because a newly probed video may still need alignment.
    window_.note.show_text(reading ? ntr("Will start automatically once {count} video finishes loading",
                                         "Will start automatically once {count} videos finish loading", awaited)
                                   : ntr("Will start automatically once {count} video finishes aligning",
                                         "Will start automatically once {count} videos finish aligning",
                                         awaited));
}

void RunWaits::stop_waiting_for_reads() {
    waits_for_reads_ = false;
    window_.note.hide();
    show_waiting(false);
}

bool RunWaits::wait_for_saved_scores(bool looking_up) {
    // Wait for in-flight saved-score lookups so already-scored rows are not recalculated;
    // on_cache_lookup_finished() restarts the run once they complete.
    if (!looking_up) {
        return false;
    }
    if (waits_for_saved_scores_) {
        return true;
    }
    waits_for_saved_scores_ = true;
    show_waiting_to_run(app::tr("Looking up saved scores before the run\xE2\x80\xA6"));
    return true;
}

void RunWaits::stop_waiting_for_saved_scores() {
    waits_for_saved_scores_ = false;
    stop_showing_waiting_to_run(app::tr("Looking up saved scores before the run\xE2\x80\xA6"));
}

void RunWaits::wait_for_gpu_checks(std::function<void()> run_checks) {
    if (gpu_check_watcher_ != nullptr) {
        return;
    }
    // Disable Run and enable Cancel while background GPU checks run.
    show_waiting_to_run(app::tr("Checking the GPU before the run\xE2\x80\xA6"));
    gpu_check_watcher_ = new QFutureWatcher<void>(&window_.window);
    connect(gpu_check_watcher_, &QFutureWatcher<void>::finished, this, [this] {
        stop_waiting_for_gpu_checks();
        window_.start_again();
    });
    gpu_check_watcher_->setFuture(QtConcurrent::run(std::move(run_checks)));
}

void RunWaits::stop_waiting_for_gpu_checks() {
    // Detach the watcher and restore Run/Cancel and the prior status text (if unchanged).
    gpu_check_watcher_->disconnect(this);
    gpu_check_watcher_->deleteLater();
    gpu_check_watcher_ = nullptr;
    stop_showing_waiting_to_run(app::tr("Checking the GPU before the run\xE2\x80\xA6"));
}

void RunWaits::wait_for_ffmpeg_check() {
    if (waits_for_ffmpeg_check_) {
        return;
    }
    waits_for_ffmpeg_check_ = true;
    show_waiting_to_run(app::tr("Checking FFmpeg\xE2\x80\xA6"));
}

void RunWaits::stop_waiting_for_ffmpeg_check() {
    waits_for_ffmpeg_check_ = false;
    stop_showing_waiting_to_run(app::tr("Checking FFmpeg\xE2\x80\xA6"));
}

void RunWaits::ffmpeg_checked() {
    if (!waits_for_ffmpeg_check_) {
        return;
    }
    stop_waiting_for_ffmpeg_check();
    window_.start_again();
}

bool RunWaits::cancel() {
    if (gpu_check_watcher_ != nullptr) {
        stop_waiting_for_gpu_checks();  // Run has not started yet; simply drop the wait
        return true;
    }
    if (waits_for_ffmpeg_check_) {
        stop_waiting_for_ffmpeg_check();
        return true;
    }
    if (waits_for_saved_scores_) {
        stop_waiting_for_saved_scores();
        return true;
    }
    return false;
}

void RunWaits::drop() {
    // Abort any queued wait when the video list or reference changes so the run does not
    // auto-start on a different set of videos. Notify on the indicator (not the status bar,
    // which immediately shows the new reference's "Reading...").
    if (gpu_check_watcher_ == nullptr && !waits_for_saved_scores_ && !waits_for_reads_ && !waits_for_ffmpeg_check_) {
        return;
    }
    if (waits_for_reads_) {
        stop_waiting_for_reads();
    }
    if (gpu_check_watcher_ != nullptr) {
        stop_waiting_for_gpu_checks();
    }
    if (waits_for_ffmpeg_check_) {
        stop_waiting_for_ffmpeg_check();
    }
    if (waits_for_saved_scores_) {
        stop_waiting_for_saved_scores();
    }
    window_.notify_info(app::tr("Calculate metrics was not started: the videos changed while it waited."));
}

void RunWaits::stop_all() {
    if (gpu_check_watcher_ != nullptr) {
        stop_waiting_for_gpu_checks();  // Cancel pending auto-start
    }
    if (waits_for_ffmpeg_check_) {
        stop_waiting_for_ffmpeg_check();
    }
    if (waits_for_saved_scores_) {
        stop_waiting_for_saved_scores();
    }
    if (waits_for_reads_) {
        stop_waiting_for_reads();
    }
}

void RunWaits::show_waiting(bool waiting) {
    window_.run.setEnabled(!waiting);
    window_.cancel.setEnabled(waiting);
}

void RunWaits::show_waiting_to_run(const QString& text) {
    status_before_waiting_ = window_.status_to_restore();
    window_.show_status(text);
    show_waiting(true);
}

void RunWaits::stop_showing_waiting_to_run(const QString& text) {
    show_waiting(false);
    if (window_.status.full_text() == text) {
        window_.restore_status(status_before_waiting_);
    }
}

}  // namespace vml::app
