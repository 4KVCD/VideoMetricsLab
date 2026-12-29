// Manages pre-run wait states before a requested analysis can start: pending video
// probes/alignments, saved-score lookups, GPU capability checks, and FFmpeg checks.
// Disables Calculate metrics and enables Cancel while waiting, then re-triggers the run.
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
    // MainWindow controls and callbacks needed during pre-run waits.
    struct Window {
        QWidget& window;  // Parent widget for the GPU-check QFutureWatcher
        QPushButton& run;
        QPushButton& cancel;
        WaitingNote& note;     // Inline note next to Run/Cancel showing awaited video count
        ElidedLabel& status;   // Status bar label, restored when a temporary wait ends
        std::function<QString()> status_to_restore;
        std::function<void(const QString&)> show_status;
        std::function<void(const QString&)> restore_status;  // Shows the line from before a wait, if it still holds
        std::function<void()> start_again;  // Retries starting the run (MainWindow::on_run_clicked(false))
        // Shows a non-blocking info notice when a queued run is dropped (MainWindow::notify_info).
        std::function<void(const QString&)> notify_info;
    };

    // Constructed after the Run/Cancel buttons and WaitingNote are created.
    explicit RunWaits(Window window);

    // Enters or updates the wait for `awaited` videos being probed (`reading`) or aligned.
    void wait_for_reads(int awaited, bool reading);
    void show_awaited(int awaited, bool reading);
    bool waiting_for_reads() const { return waits_for_reads_; }
    void stop_waiting_for_reads();
    // Enters a wait if saved-score lookups are in flight (`looking_up`); returns true if waiting.
    bool wait_for_saved_scores(bool looking_up);
    bool waiting_for_saved_scores() const { return waits_for_saved_scores_; }
    void stop_waiting_for_saved_scores();
    // Runs `run_checks` off the UI thread and restarts the run when finished (no-op if already running).
    void wait_for_gpu_checks(std::function<void()> run_checks);
    void stop_waiting_for_gpu_checks();
    // Waits for an in-flight FFmpeg presence check and restarts the run on ffmpeg_checked().
    void wait_for_ffmpeg_check();
    bool waiting_for_ffmpeg_check() const { return waits_for_ffmpeg_check_; }
    void stop_waiting_for_ffmpeg_check();
    void ffmpeg_checked();
    // Cancels an active GPU, FFmpeg, or saved-score wait; returns false if none was active.
    bool cancel();
    bool showing_status() const {
        return waits_for_saved_scores_ || waits_for_ffmpeg_check_ || gpu_check_watcher_ != nullptr;
    }
    // Drops any pending wait because the video list or reference changed, notifying the user.
    void drop();
    // Silently clears all active waits (e.g. on window close or reference probe failure).
    void stop_all();

private:
    // Toggles Run disabled / Cancel enabled while waiting.
    void show_waiting(bool waiting);
    // Shows a temporary wait message on the status bar and restores the prior text afterward.
    void show_waiting_to_run(const QString& text);
    void stop_showing_waiting_to_run(const QString& text);

    Window window_;
    bool waits_for_reads_ = false;
    bool waits_for_saved_scores_ = false;
    bool waits_for_ffmpeg_check_ = false;
    // Watcher for background GPU capability checks, plus status text saved before waiting.
    QFutureWatcher<void>* gpu_check_watcher_ = nullptr;
    QString status_before_waiting_;
};

}  // namespace vml::app
