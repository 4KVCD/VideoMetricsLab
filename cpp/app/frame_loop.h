// Video Compare's Loop: which frames play again and again, and when playback goes back to the first of them.
// Holds no widget: frame_compare_inspect.cpp drives it from the Loop row and playback's positions.
#pragma once

#include <optional>
#include <utility>

namespace vml::app {

// Loop range helpers around `centre` (clamped to [0, last - 1], minimum length 1 frame).
long long loop_start(long long centre, double before, double fps);
std::optional<long long> loop_restart(long long frame, long long centre, double before, double after, double fps,
                                      long long last);
std::pair<long long, long long> loop_frames(long long centre, double before, double after, double fps,
                                            long long last);

// What the Loop row says and the pair shown: seconds before and after the centre, frame rate (0: none), last frame.
struct LoopSpan {
    double before = 0;
    double after = 0;
    double fps = 0;
    long long last = 0;
};

class FrameLoop {
public:
    // The frame the loop is around: the one the user last went to.
    long long centre() const { return centre_; }
    // The user went to `frame`; a jump back under way no longer counts.
    void go_to(long long frame);
    // The pair shown ends at `last`.
    void keep_within(long long last);
    // The first and last frame the loop plays.
    std::pair<long long, long long> frames(const LoopSpan& span) const;

    // The frame to jump to for the loop to begin; nothing without a frame rate. The jump is under way from here on.
    std::optional<long long> jump_to_start(const LoopSpan& span);
    // Called when playback reaches `frame`; returns the loop start frame once past the loop end,
    // ignoring stale positions arriving while a previous jump is still pending.
    std::optional<long long> played(long long frame, const LoopSpan& span);

    // Records whether the user explicitly paused or played, distinguishing manual pauses from end-of-stream stops.
    void set_paused_by_user(bool paused) { paused_by_user_ = paused; }
    // Whether playback, stopped at `frame`, plays the loop again: it stopped by itself, at the last frame or where a
    // video ended short of its stated length (`video_ended`) with the loop starting before that.
    bool restarts(long long frame, const LoopSpan& span, bool video_ended) const;

private:
    long long centre_ = 0;
    bool jump_pending_ = false;  // jumped, and no position from after the jump has come yet
    bool paused_by_user_ = false;
};

}  // namespace vml::app
