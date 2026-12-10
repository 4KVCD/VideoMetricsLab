// The times of a task's passes (run_record.h's PassTiming): the pass under
// way, from its start and its first progress report to its end. It is given
// the run's clock, paused time and the task's progress count at each of
// those moments, so it is plain arithmetic, tested without a clock.
#pragma once

#include <optional>
#include <string>
#include <vector>

#include "vml/run_record.h"

namespace vml {

class PassClock {
public:
    // A pass of the metrics `keys` starts: the run's clock (`now`), its paused
    // time and the task's progress count (`frames`) at its start.
    void open(std::vector<std::string> keys, double now, double paused, long long frames);

    bool is_open() const { return open_; }
    // Whether a pass is open with no progress report yet.
    bool awaits_first_report() const { return open_ && !first_report_; }

    // The pass under way is of the metrics `keys` after all (Vship's first
    // pass, named once it starts): its time so far stays its own.
    void rename(std::vector<std::string> keys) { keys_ = std::move(keys); }

    // A progress report of the task, `count` frames done: the first since the
    // pass opened marks where its scoring starts. Later ones, and any while no
    // pass is open, change nothing.
    void first_report(double now, double paused, long long count);

    // The task's progress count began again from 0 in the pass under way (stock Vship after the app's own): its frames
    // are counted from there.
    void count_again() { frames_before_ = 0; }

    // The pass ends: its metrics, seconds, paused seconds, setup seconds,
    // frames and fps (task, on, end and decode are the caller's), or nothing
    // where no pass is open. `frames_now` is the task's progress count now;
    // `frames`, where given, the frames its scorer says it went through.
    std::optional<PassTiming> close(double now, double paused, long long frames_now,
                                    std::optional<long long> frames = std::nullopt);

private:
    bool open_ = false;
    std::vector<std::string> keys_;
    double began_ = 0.0;
    double paused_before_ = 0.0;
    long long frames_before_ = 0;
    // The run's clock, paused time and the task's progress count at its first progress report.
    std::optional<double> first_report_;
    double paused_at_first_report_ = 0.0;
    long long count_at_first_report_ = 0;
};

}  // namespace vml
