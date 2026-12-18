// Minimum on-screen hold duration for macOS native playback
// (native_presentation_mac.mm) to avoid frame jitter across display refreshes.
#pragma once

#include <cmath>
#include <limits>
#include <mutex>

namespace vml::app {

// All times in seconds: `step` = PTS delta from previous presented frame,
// `refresh` = display refresh interval.
class NativePacing {
public:
    // Minimum duration to hold the previous frame before presenting this one
    // (0 = present immediately). Call once per presented frame.
    double least_time(double step, double refresh) {
        const std::lock_guard lock(mutex_);
        const bool redrawn = redrawn_;
        // Redraw of same timestamp (zoom/pan) or switching side at the same frame.
        redrawn_ = std::abs(step) < refresh / 2;
        if (redrawn_) {
            return 0;
        }
        if (step < 0 || step >= 0.1) {  // Seek or discontinuity.
            fastest_ = none;
            start_counting();
            return 0;
        }
        // Whole refreshes owed to the previous frame (+0.1 tolerates Matroska
        // integer-ms rounding, e.g. 41/42 ms at 24 fps).
        double refreshes = std::floor(step / refresh + 0.1);
        if (refreshes < 2 || redrawn) {
            // Skip pacing for single-refresh steps or immediately after a redraw.
            return 0;
        }
        // Trim one refresh if every frame in the last window lagged >1.25 refreshes
        // behind the fastest observed latency, preventing permanent phase drift.
        if (frames_ >= counted_frames) {
            if (least_ > fastest_ + 1.25 * refresh) {
                refreshes--;
            }
            start_counting();
        }
        return (refreshes - 0.75) * refresh;
    }

    // Record presentation latency (`lag` seconds after handoff). Thread-safe.
    void shown(double lag) {
        const std::lock_guard lock(mutex_);
        fastest_ = std::fmin(fastest_, lag);
        least_ = std::fmin(least_, lag);
        frames_++;
    }

    static constexpr int counted_frames = 24;

private:
    static constexpr double none = std::numeric_limits<double>::infinity();

    void start_counting() {
        frames_ = 0;
        least_ = none;
    }

    std::mutex mutex_;
    bool redrawn_ = false;
    double fastest_ = none;  // Minimum latency observed since last seek.
    int frames_ = 0;         // Frames counted in current drift window.
    double least_ = none;
};

}  // namespace vml::app
