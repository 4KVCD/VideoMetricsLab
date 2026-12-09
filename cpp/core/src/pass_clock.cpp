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
}

void PassClock::first_report(double now, double paused, long long count) {
    if (!open_ || first_report_) {
        return;
    }
    first_report_ = now;
    paused_at_first_report_ = paused;
    count_at_first_report_ = count;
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
        pass.setup_seconds = pass.seconds;  // it scored nothing
    }
    // Its fps: the frames scored after its first report over the time since. The frames that report already
    // counts were scored in time not measured: FFmpeg's first -progress block comes half a second in. A pass too
    // short to time that way (nothing, or under a tenth of a second, after its first report) is timed over its
    // whole length, its start included.
    if (first_report_) {
        constexpr double shortest_timed_seconds = 0.1;
        const double scoring = now - *first_report_ - (paused - paused_at_first_report_);
        const long long before_first = std::clamp(count_at_first_report_ - frames_before_, 0LL, pass.frames);
        const long long after_first = pass.frames - before_first;
        const double whole = pass.seconds - pass.paused_seconds;
        if (after_first > 0 && scoring >= shortest_timed_seconds) {
            pass.fps = static_cast<double>(after_first) / scoring;
        } else {
            pass.fps = whole > 0 ? static_cast<double>(pass.frames) / whole : 0.0;
        }
    }
    return pass;
}

}  // namespace vml
