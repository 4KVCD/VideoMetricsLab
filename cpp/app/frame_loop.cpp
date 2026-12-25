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
    const long long first = loop_start(centre, before, fps);
    // At least a frame long, though it may then reach the last frame, where
    // playback stops (FrameLoop::restarts).
    const long long end = std::max(first + 1, std::min(centre + std::llround(after * std::max(0.0, fps)), last - 1));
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
    return loop_start(centre_, span.before, span.fps);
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
    if (paused_by_user_) {
        return false;
    }
    // A loop starting at or past the end of a video that ended early would only end again there.
    return frame >= span.last || (video_ended && loop_start(centre_, span.before, span.fps) < frame);
}

}  // namespace vml::app
