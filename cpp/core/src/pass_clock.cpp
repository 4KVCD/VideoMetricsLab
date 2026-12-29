#include "vml/pass_clock.h"

#include <algorithm>
#include <utility>

namespace vml {

void PassClock::open(std::vector<std::string> keys, double now, double paused, long long frames) {
    open_ = true;
    keys_ = std::move(keys);
    began_ = now;
    paused_before_ = paused;
    frames_before_ = frames;
    first_report_.reset();
    delivery_fps_.reset();
    restarted_ = false;
}

void PassClock::report(double now, double paused, long long count) {
    if (!open_) return;
    if (first_report_) {
        if (count < last_count_) restarted_ = true;
        const double elapsed = now - *first_report_ - (paused - paused_at_first_report_);
        if (!restarted_ && count > last_count_ && elapsed >= 0.1) {
            delivery_fps_ = static_cast<double>(count - count_at_first_report_) / elapsed;
        }
        last_count_ = count;
        return;
    }
    last_count_ = count;
    first_report_ = now;
    paused_at_first_report_ = paused;
    count_at_first_report_ = count;
}

double PassClock::fps_so_far(double now, double paused, long long frames_now) const {
    return open_ ? fps_of(std::max(0LL, frames_now - frames_before_), now, paused) : 0.0;
}

double PassClock::fps_of(long long frames, double now, double paused, bool* whole_pass) const {
    if (!first_report_) {
        return 0.0;
    }
    // Count only the frames after the first progress report so setup time
    // (and FFmpeg's ~0.5 s delay before its first -progress block) is excluded.
    // For very short passes (< 0.1 s after first report), fall back to whole-pass FPS.
    constexpr double shortest_timed_seconds = 0.1;
    const double scoring = now - *first_report_ - (paused - paused_at_first_report_);
    const long long before_first = std::clamp(count_at_first_report_ - frames_before_, 0LL, frames);
    const long long after_first = frames - before_first;
    if (after_first > 0 && scoring >= shortest_timed_seconds) {
        return static_cast<double>(after_first) / scoring;
    }
    if (whole_pass) {
        *whole_pass = true;
    }
    const double whole = now - began_ - (paused - paused_before_);
    return whole > 0 ? static_cast<double>(frames) / whole : 0.0;
}

std::optional<PassTiming> PassClock::close(double now, double paused, long long frames_now,
                                           std::optional<long long> frames) {
    if (!open_) {
        return std::nullopt;
    }
    open_ = false;
    PassTiming pass;
    pass.metric_keys = keys_;
    pass.seconds = now - began_;
    pass.paused_seconds = paused - paused_before_;
    pass.frames = frames.value_or(std::max(0LL, frames_now - frames_before_));
    if (first_report_) {
        pass.setup_seconds = *first_report_ - began_;
    } else if (pass.frames == 0) {
        pass.setup_seconds = pass.seconds;  // no frames were scored before closing
    }
    if (!restarted_) pass.delivery_fps = delivery_fps_;
    pass.fps = fps_of(pass.frames, now, paused, &pass.whole_pass_fps);
    return pass;
}

}  // namespace vml
