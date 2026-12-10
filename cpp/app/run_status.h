// What the window shows of a run as it goes and when it ends: the status
// line's counts and time (or the message holding it: Paused before them,
// Canceling..., the saved rows' frames being counted), each video's line
// under Calculate metrics, the progress button (#226) with its panel's
// details, and Ready again once the ticks change after a run. The run itself
// (its book, its events on the rows) is the window's (main_window_run.cpp).
#pragma once

#include <QObject>
#include <QString>
#include <QStringList>
#include <QTimer>

#include <functional>
#include <map>
#include <optional>
#include <set>

#include "run_badge.h"
#include "vml/run_line.h"

namespace vml::app {

class JobLines;
struct RowData;
class TitleButtons;
class WindowRun;

class RunStatus : public QObject {
public:
    // The status line during a run says how much is done; this holds
    // something else there: "Paused" before the counts, or a message alone
    // ("Cancelling...").
    enum class Hold { none, paused, message };

    // What the run's display needs of its window.
    struct Window {
        const WindowRun& book;  // the run's jobs, counts, clock and progress
        JobLines& lines;        // one line per running video, laid out under the Run button
        const std::function<double()>& clock;  // a reference: the tests set their own after construction
        std::function<void(const QString&)> show_status;
        std::function<TitleButtons*()> badge;  // the progress button's, nullptr until made
        std::function<bool()> run_active;
        // The table row a row's data is at now, or nothing if it was removed
        // during the run (MainWindow::row_index_of).
        std::function<std::optional<int>(const RowData*)> row_index_of;
        // The ticked videos and the metrics a run would calculate for each
        // (MainWindow::run_ticks).
        std::function<RunTicks()> ticks;
    };

    // Made before the window is built: building it shows the progress button.
    explicit RunStatus(Window window);

    // A run starts: its lines emptied, nothing held, the tick and the badge
    // started. update() then shows its counts.
    void begin();
    // A run of the saved rows' frames alone starts, with the status line's
    // text before it, shown again at its end; and ends (status_before_count).
    void begin_count(const QString& status_before);
    void end_count();
    const QString& status_before_count() const { return status_before_count_; }
    // A video's run started: its line, with its name alone until its tasks say what they do.
    void job_started(int index);
    // A video's tasks' new state (`shape`: what its line says apart from its
    // figures): drawn at once when that changes, else at the next tick.
    void task_progress(int index, LineShape shape);
    // A video taken out of the live figures: its line freed.
    void job_over(int index);
    // Pause (`on`) or Resume: the lines and the status line again.
    void paused(bool on);
    // The run counts its saved rows' frames now (run_events::CountingSaved).
    void counting_saved(std::size_t count);
    // `message` holds the status line (Canceling..., a close waiting).
    void hold(const QString& message);
    // Cancel was clicked (WindowRun::request_cancel): every video's line and the badge say so now, as a task can take
    // seconds to stop and says nothing meanwhile.
    void canceling();
    // The status line's counts and the badge, now.
    void update();
    // A finished video's row detail, with its fallbacks after it.
    QString with_fallbacks(int index, const QString& detail) const;
    // The run ends: the tick stopped, nothing held, the badge's end kept.
    void end();
    // How it ended (WindowRun::end_message, with the videos whose rows show
    // a fallback).
    QString end_message() const;
    // The run let go: no counting any more.
    void run_ended() { counting_saved_ = false; }
    // The progress button as the badge has it: Ready, the run's progress, or
    // how it ended, with its panel's details.
    void show_badge();
    // Once the window is next idle, Done or Cancelled is Ready again if the
    // ticks have changed since the run ended.
    void check_ticks_soon();

private:
    // Once a second during a run: the lines with new figures, then the
    // status line (the time it has taken).
    void tick();
    // Every video's line, now: on Pause, Resume and Cancel.
    void redraw_job_lines();
    // Draws a video's line from its tasks' latest state.
    void render_job_progress(int index);
    // The queue's line on the status line during a run: its counts and the
    // time it has taken, "Paused" before them while paused.
    QString queue_line() const;
    // The panel's details during a run: the queue's line (queue_line), after
    // the status line's message while it has one (the counting at the end),
    // then each video in progress with its metric groups' lines, as on its
    // own line.
    QString running_tooltip() const;
    // The panel's details of a run that ended: its end message and counts, and each
    // failed video's failed metrics.
    QString ended_tooltip() const;
    int fallback_count() const;

    Window window_;
    // Each video's line, by job index: what it shows apart from its figures,
    // its metric groups' parts (for the progress button's panel), and
    // whether its figures are due on the next tick. Emptied as a run starts.
    struct RunLines {
        std::map<int, QStringList> line_parts;
        std::map<int, LineShape> line_shape;
        std::set<int> lines_due;
    };
    RunLines lines_;
    Hold hold_ = Hold::none;
    QString hold_message_;
    // Whether the run counts its saved rows' frames now (run_events::CountingSaved).
    bool counting_saved_ = false;
    QString status_before_count_;
    QTimer tick_timer_;
    RunBadge badge_;                // what the progress button shows
    bool ticks_check_due_ = false;  // check_ticks_soon's, until it runs
};

}  // namespace vml::app
