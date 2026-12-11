// How long Video Compare's presenter on a Mac leaves a frame on the display
// while playing (native_presentation_mac.mm). Shown as soon as drawn, a frame
// chosen near a refresh's edge came one refresh early or late by chance.
#pragma once

#include <cmath>
#include <limits>
#include <mutex>

namespace vml::app {

// The times are in seconds; `step` is a frame's time in its video after the
// frame handed over before it, `refresh` the time between two refreshes of
// the display.
class NativePacing {
public:
    // How long the frame on the display stays before this one takes its
    // place; 0: this one is shown at once. Asked once for each frame drawn.
    double least_time(double step, double refresh) {
        const std::lock_guard lock(mutex_);
        const bool redrawn = redrawn_;
        // The same time again (zoom), or the other video's frame of that time
        // (S): the two files' times can differ by a millisecond.
        redrawn_ = std::abs(step) < refresh / 2;
        if (redrawn_) {
            return 0;
        }
        if (step < 0 || step >= 0.1) {  // a seek
            fastest_ = none;
            start_counting();
            return 0;
        }
        // The whole refreshes the frame before is due for, less three
        // quarters of one: rounded up, 25 fps on 120 Hz (4.8 refreshes) would
        // get five for every frame and fall behind. The tenth lets in
        // Matroska's whole milliseconds (24 fps: 41 or 42).
        double refreshes = std::floor(step / refresh + 0.1);
        if (refreshes < 2 || redrawn) {
            // One refresh is no time to wait, not even after a dropped frame
            // (its wait would drop the next). And a frame drawn again
            // meanwhile (S, zoom) took a refresh of the time before this one.
            return 0;
        }
        // Frames shown late stay late, each waiting for the one before. When
        // every one of the last frames could have been shown a refresh sooner,
        // one is given back. Not by the last frame's lag alone: what they wait
        // is also what evens out frames handed over early and late.
        if (frames_ >= counted_frames) {
            if (least_ > fastest_ + 1.25 * refresh) {
                refreshes--;
            }
            start_counting();
        }
        return (refreshes - 0.75) * refresh;
    }

    // A frame was shown `lag` after it was handed over. On any thread.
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
    double fastest_ = none;  // the least lag since the last seek
    int frames_ = 0;         // the frames counted, and their least lag
    double least_ = none;
};

}  // namespace vml::app
