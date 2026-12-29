// Clock-free timing accumulator for a task's passes (run_record.h PassTiming):
// tracks open, first progress report (setup time), pauses, and close.
#pragma once

#include <optional>
#include <string>
#include <vector>

#include "vml/run_record.h"

namespace vml {

class PassClock {
public:
    // Starts timing a pass for `keys` at run time `now`, cumulative `paused`, and `frames`.
    void open(std::vector<std::string> keys, double now, double paused, long long frames);

    bool is_open() const { return open_; }
    // True while open and waiting for the first progress callback.
    bool awaits_first_report() const { return open_ && !first_report_; }

    // Updates the pass's metric keys without resetting accumulated timing.
    void rename(std::vector<std::string> keys) { keys_ = std::move(keys); }

    // The first progress report marks the end of setup. Later reports
    // measure pair delivery without the final scorer drain.
    void report(double now, double paused, long long count);

    // The open pass's FPS up to `now`, by the rule of close(); 0 before the first progress callback.
    double fps_so_far(double now, double paused, long long frames_now) const;

    // Finishes the pass and returns its PassTiming (active/paused/setup seconds,
    // frames, and fps), or std::nullopt if no pass is open.
    std::optional<PassTiming> close(double now, double paused, long long frames_now,
                                    std::optional<long long> frames = std::nullopt);

private:
    // FPS over the pass's `frames`, setup excluded; 0 before the first progress callback.
    double fps_of(long long frames, double now, double paused, bool* whole = nullptr) const;

    bool open_ = false;
    std::vector<std::string> keys_;
    double began_ = 0.0;
    double paused_before_ = 0.0;
    long long frames_before_ = 0;
    // Snapshot captured at the first progress report.
    std::optional<double> first_report_;
    double paused_at_first_report_ = 0.0;
    long long count_at_first_report_ = 0;
    long long last_count_ = 0;
    std::optional<double> delivery_fps_;
    bool restarted_ = false;
};

}  // namespace vml
