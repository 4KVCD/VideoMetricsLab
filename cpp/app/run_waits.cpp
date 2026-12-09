// What a run asked for waits for before it starts (run_waits.h).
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
    // The click is kept: Calculate metrics waits, Cancel drops the run asked
    // for, and the run starts by itself once the reference and the checked
    // videos are read (reads_progressed), as it does once the GPU checks
    // are done. A video that cannot be read is then left out, as plan_jobs
    // leaves one out (issue #239).
    if (!waits_for_reads_) {
        waits_for_reads_ = true;
        show_waiting(true);
    }
    show_awaited(awaited, reading);
}

void RunWaits::show_awaited(int awaited, bool reading) {
    // Reads first: a video read may need its alignment checked next.
    window_.note.show_text(reading ? ntr("Starts by itself once {count} video is read",
                                         "Starts by itself once {count} videos are read", awaited)
                                   : ntr("Starts by itself once {count} video is lined up with the reference",
                                         "Starts by itself once {count} videos are lined up with the reference",
                                         awaited));
}

void RunWaits::stop_waiting_for_reads() {
    waits_for_reads_ = false;
    window_.note.hide();
    show_waiting(false);
}

bool RunWaits::wait_for_saved_scores(bool looking_up) {
    // Rows with saved scores on their way are not calculated again: the run
    // starts by itself once they are in (on_cache_lookup_finished).
    if (!looking_up) {
        return false;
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
    // Meanwhile Run waits, and Cancel drops the run asked for.
    show_waiting_to_run(app::tr("Checking the GPU before the run\xE2\x80\xA6"));
    gpu_check_watcher_ = new QFutureWatcher<void>(&window_.window);
    connect(gpu_check_watcher_, &QFutureWatcher<void>::finished, this, [this] {
        stop_waiting_for_gpu_checks();
        window_.start_again();
    });
    gpu_check_watcher_->setFuture(QtConcurrent::run(std::move(run_checks)));
}

void RunWaits::stop_waiting_for_gpu_checks() {
    // The run asked for waits no more: started now, cancelled or the window
    // closing. Run is usable again, and the status line says what it said
    // before, unless something has said more since (a run says its own).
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
        stop_waiting_for_gpu_checks();  // nothing started yet: the run is not
        return true;
    }
    if (waits_for_ffmpeg_check_) {
        stop_waiting_for_ffmpeg_check();  // likewise
        return true;
    }
    if (waits_for_saved_scores_) {
        stop_waiting_for_saved_scores();  // likewise
        return true;
    }
    return false;
}

void RunWaits::drop() {
    // The run asked for was asked of the videos then listed: one waiting to
    // start does not start by itself on others, nor say why it cannot. As
    // Cancel, with the indicator saying why: the status line is the new
    // reference's "Reading..." at once.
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
        stop_waiting_for_gpu_checks();  // a run asked for is not started now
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
    status_before_waiting_ = window_.status.full_text();
    window_.show_status(text);
    show_waiting(true);
}

void RunWaits::stop_showing_waiting_to_run(const QString& text) {
    show_waiting(false);
    if (window_.status.full_text() == text) {
        window_.show_status(status_before_waiting_);
    }
}

}  // namespace vml::app
