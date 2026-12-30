// State machine and presentation helpers for the title-bar progress button.
// RunBadge tracks Ready / Running / Done / Cancelled phases, returning to Ready once
// the selected videos or metrics change after a run ends. format_badge() formats the
// button's label, accessible state, progress fraction, and tone.
#pragma once

#include <QString>

#include <string>
#include <utility>
#include <vector>

namespace vml::app {

// Snapshot of ticked rows and their requested metric keys, in table order.
using RunTicks = std::vector<std::pair<std::string, std::vector<std::string>>>;

// Video counts and overall progress fraction (0..1) for a run.
struct RunCounts {
    int total = 0;        // Videos included in the run (excluding already-scored skips)
    int finished = 0;     // Completed videos, including failed ones
    int failed = 0;       // Wholly or partially failed videos
    double fraction = 0.0;
    int in_progress = 0;  // Videos currently running
};

class RunBadge {
public:
    enum class Phase { ready, running, done, cancelled };

    // Transitions to Phase::running and clears previous run summary state.
    void start();
    // Transitions to Phase::done or Phase::cancelled, saving final counts, tooltip, and ticks.
    void end(bool cancelled, RunCounts counts, QString tooltip, RunTicks ticks);
    // Resets Done/Cancelled back to Ready if `ticks` differs from the ended run's ticks.
    // Returns true if the phase changed.
    bool ticks_now(const RunTicks& ticks);

    Phase phase() const { return phase_; }
    // Final counts and tooltip from the last completed/cancelled run.
    const RunCounts& ended_counts() const { return counts_; }
    const QString& ended_tooltip() const { return tooltip_; }

private:
    Phase phase_ = Phase::ready;
    RunCounts counts_;
    QString tooltip_;
    RunTicks ticks_;
};

// Presentation model for the progress button: display text, screen-reader state,
// progress bar fraction (0..1), and visual tone.
struct BadgeDisplay {
    enum class Tone { normal, error, muted };
    QString text;
    QString state;
    double fraction = 0.0;
    Tone tone = Tone::normal;
};

// Computes the button's display model for `phase`, `paused`, `counts`, `cancelling`, and `counting_saved`.
BadgeDisplay format_badge(RunBadge::Phase phase, bool paused, const RunCounts& counts, bool cancelling = false,
                     bool counting_saved = false);

// Builds the Ready-state tooltip summarizing how many videos and metrics are ticked.
QString ready_tooltip(const RunTicks& ticks);

}  // namespace vml::app
