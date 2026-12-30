// Drives the window's live run display: the status line (counts, elapsed time, or
// held messages like Paused / Canceling / counting saved frames), per-video progress
// lines under Calculate metrics, and the title-bar progress button (RunBadge).
// Run execution and row updates remain in MainWindow (main_window_run.cpp).
#pragma once

#include <QObject>
#include <QString>
#include <QStringList>
#include <QTimer>

#include <functional>
#include <map>
#include <optional>

#include "run_badge.h"
#include "vml/video_view.h"
#include "vml/video_words.h"

namespace vml::app {

struct RowData;
class TitleButtons;
class VideoLines;
class WindowRun;

class RunStatus : public QObject {
public:
    // Overrides what the status line displays during a run:
    // `paused` prefixes "Paused" to the live counts; `message` shows `hold_message_` alone.
    enum class Hold { none, paused, message };

    // MainWindow hooks needed to render run progress and badge state.
    struct Window {
        const WindowRun& book;  // Active run's jobs, counts, clock, and progress
        VideoLines& lines;      // Per-video progress lines shown under the Run button
        const std::function<double()>& clock;  // By reference so tests can swap in a fake clock
        std::function<void(const QString&)> show_status;
        std::function<TitleButtons*()> badge;  // Progress button host, nullptr until built
        std::function<bool()> run_active;
        // Returns the current table index of `RowData*`, or nullopt if removed during the run.
        std::function<std::optional<int>(const RowData*)> row_index_of;
        // Returns currently ticked videos and their requested metrics (MainWindow::run_ticks).
        std::function<RunTicks()> ticks;
        std::function<void()> clear_summary = {};
    };

    // Constructed before the window layout so the progress button can be populated on build.
    explicit RunStatus(Window window);

    // Initializes live display state, starts the 1 s tick timer, and marks the badge running.
    void begin();
    // Begins/ends a saved-row frame-counting pass, preserving `status_before` to restore at end.
    void begin_count(const QString& status_before);
    void end_count();
    const QString& status_before_count() const { return status_before_count_; }
    // Adds a progress line for newly started job `index`.
    void job_started(int index);
    // Refreshes job `index` immediately when its text changes, deferring numeric-only updates to the 1 s tick.
    void video_changed(int index);
    // Removes job `index` from live progress lines and refreshes counts.
    void job_over(int index);
    // Updates status line and video lines on Pause (`on`) or Resume.
    void paused(bool on);
    // Shows the post-run saved-row frame-counting message on the status line.
    void counting_saved(std::size_t count);
    // Displays `message` on the status line until cleared (e.g. Canceling..., waiting to close).
    void hold(const QString& message);
    // Updates all video lines and the badge immediately when Cancel is clicked.
    void canceling();
    // Refreshes the status line and title-bar progress button.
    void update();
    // Appends any backup-method notes (GPU/decoder fallbacks) for job `index` to `detail`.
    QString with_backups(int index, const QString& detail) const;
    // Stops the tick timer, clears live lines, and freezes the badge in its ended state.
    void end();
    // Formats the run's end summary message, including the count of videos that used backup methods.
    QString end_message() const;
    // Pushes the current RunBadge state and rich-text tooltip to TitleButtons.
    void show_badge();
    // Defers a tick check to the next idle turn so Done/Cancelled resets to Ready when ticks change.
    void check_ticks_soon();
    void reset_summary();

private:
    // Redraws every active video's progress line (on Pause/Resume/Cancel and every 1 s tick).
    void draw_videos();
    void draw_video(int index);
    // Formats a running video's localized status strings.
    VideoProgressText format_video_words(int index, const VideoView& view) const;
    // Formats the live queue status line (prefixed with "Paused" when paused).
    QString queue_line(int running) const;
    void draw_badge(const RunCounts& counts, const QString& queue);
    // Builds the rich-text ProgressPanel tooltip while a run is active.
    QString running_tooltip(const QString& queue) const;
    // Builds the rich-text ProgressPanel tooltip once a run ends, listing any failed videos/metrics.
    QString ended_tooltip() const;
    int backup_count() const;

    Window window_;
    std::map<int, VideoView> drawn_;  // Last rendered VideoView per active job index
    Hold hold_ = Hold::none;
    QString hold_message_;
    // True while counting frames for already-scored saved rows at the end of a run.
    bool counting_saved_ = false;
    QString status_before_count_;
    QTimer tick_timer_;
    RunBadge badge_;                // Current progress button state machine
    bool ticks_check_due_ = false;  // True while a deferred check_ticks_soon() is pending
};

}  // namespace vml::app
