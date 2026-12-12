// What a run asked for waits for before it starts (issue #239): the videos
// still being read or lined up, the saved scores being looked up, and the GPU
// checks its plans read. Meanwhile Calculate metrics is greyed and Cancel
// drops the run; the window decides what is awaited (the reads, the
// alignment checks, the lookups) and starts the run again once it is done.
#pragma once

#include <QObject>
#include <QString>

#include <functional>

template <typename T>
class QFutureWatcher;
class QPushButton;

namespace vml::app {

class ElidedLabel;
class WaitingNote;

class RunWaits : public QObject {
public:
    // What the waits need of their window.
    struct Window {
        QWidget& window;  // the GPU checks' watcher's parent
        QPushButton& run;
        QPushButton& cancel;
        WaitingNote& note;     // beside the buttons: the videos awaited
        ElidedLabel& status;   // the status line, its text put back after a wait
        std::function<void(const QString&)> show_status;
        std::function<void()> start_again;  // the run asked for, now (MainWindow::on_run_clicked(false))
        // "Calculate metrics was not started", on the indicator (MainWindow::notify_info).
        std::function<void(const QString&)> notify_info;
    };

    // Made once the window's buttons and the note beside them are.
    explicit RunWaits(Window window);

    // The run waits for `awaited` videos, still being read (`reading`), else
    // being lined up with the reference; the same as they come in
    // (show_awaited). The window starts the run once none is left.
    void wait_for_reads(int awaited, bool reading);
    void show_awaited(int awaited, bool reading);
    bool waiting_for_reads() const { return waits_for_reads_; }
    void stop_waiting_for_reads();
    // Rows with saved scores on their way (`looking_up`) are not calculated
    // again: true while the run waits for them.
    bool wait_for_saved_scores(bool looking_up);
    bool waiting_for_saved_scores() const { return waits_for_saved_scores_; }
    void stop_waiting_for_saved_scores();
    // The GPU checks the run needs (`run_checks`: run_gpu_checks of them)
    // run off the window's thread, the run started again once they are done
    // (unless they already run).
    void wait_for_gpu_checks(std::function<void()> run_checks);
    void stop_waiting_for_gpu_checks();
    // The check of FFmpeg under way (Settings' folder or Locate, a moment
    // ago) is waited for, so that the run uses the tools it finds: the run
    // starts again once every check is done (ffmpeg_checked, told by
    // FfmpegPresence), whatever they found.
    void wait_for_ffmpeg_check();
    bool waiting_for_ffmpeg_check() const { return waits_for_ffmpeg_check_; }
    void stop_waiting_for_ffmpeg_check();
    void ffmpeg_checked();
    // Cancel while the GPU checks, the FFmpeg check or the saved scores are
    // waited for: that wait dropped. False when the run waited for none.
    bool cancel();
    // A run waiting to start is dropped: the videos it was asked of are no
    // longer those listed (a row added or removed, another reference). Says
    // so, where one waited.
    void drop();
    // The window closes, or the reference a run waited for could not be
    // read: every wait dropped, no run started, nothing said.
    void stop_all();

private:
    // While a run waits: Run off, Cancel on; and back.
    void show_waiting(bool waiting);
    // While a run waits for something before it starts, the status line
    // saying what (put back after, unless it changed).
    void show_waiting_to_run(const QString& text);
    void stop_showing_waiting_to_run(const QString& text);

    Window window_;
    // A run asked for while the videos it needs were still being read
    // (wait_for_reads); one that waits for the saved scores of rows whose
    // film grain choice changed (settle_film_grain).
    bool waits_for_reads_ = false;
    bool waits_for_saved_scores_ = false;
    bool waits_for_ffmpeg_check_ = false;
    // The GPU checks a run is waiting for, while it is, and what the status
    // line said before it waited for something.
    QFutureWatcher<void>* gpu_check_watcher_ = nullptr;
    QString status_before_waiting_;
};

}  // namespace vml::app
