#include "frame_loop.h"

#include <algorithm>
#include <cmath>

namespace vml::app {

long long loop_start(long long centre, double before, double fps) {
    return std::max(0LL, centre - std::llround(before * std::max(0.0, fps)));
}

std::optional<long long> loop_restart(long long frame, long long centre, double before, double after, double fps,
                                      long long last) {
    if (fps <= 0) {
        return std::nullopt;
    }
    const auto [first, end] = loop_frames(centre, before, after, fps, last);
    return frame > end ? std::optional(first) : std::nullopt;
}

std::pair<long long, long long> loop_frames(long long centre, double before, double after, double fps,
                                            long long last) {
    if (last <= 0) return {0, 0};
    // Play at least one interval. Starting on the last frame would restart the player at zero.
    const long long first = std::min(loop_start(centre, before, fps), last - 1);
    const long long wanted = centre + std::llround(after * std::max(0.0, fps));
    const long long end = std::max(first + 1, std::min(wanted, last - 1));
    return {first, end};
}

void FrameLoop::go_to(long long frame) {
    centre_ = frame;
    jump_pending_ = false;
}

void FrameLoop::keep_within(long long last) { centre_ = std::min(centre_, last); }

std::pair<long long, long long> FrameLoop::frames(const LoopSpan& span) const {
    return loop_frames(centre_, span.before, span.after, span.fps, span.last);
}

std::optional<long long> FrameLoop::jump_to_start(const LoopSpan& span) {
    if (span.fps <= 0) {
        return std::nullopt;
    }
    jump_pending_ = true;
    return frames(span).first;
}

std::optional<long long> FrameLoop::played(long long frame, const LoopSpan& span) {
    const std::optional<long long> first =
        loop_restart(frame, centre_, span.before, span.after, span.fps, span.last);
    if (!first) {
        jump_pending_ = false;  // the jump back has landed
        return std::nullopt;
    }
    return jump_pending_ ? std::nullopt : jump_to_start(span);
}

bool FrameLoop::restarts(long long frame, const LoopSpan& span, bool video_ended) const {
    if (paused_by_user_ || span.last <= 0) {
        return false;
    }
    // A loop starting at or past the end of a video that ended early would only end again there.
    return frame >= span.last || (video_ended && frames(span).first < frame);
}

}  // namespace vml::app
