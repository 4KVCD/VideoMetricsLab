// Pure state machine for Video Compare's A/B playback loop range.
// Driven by frame_compare_inspect.cpp from the Loop controls and playback position.
#pragma once

#include <optional>
#include <utility>

namespace vml::app {

// Loop range helpers around `centre` (clamped to the last valid frame).
long long loop_start(long long centre, double before, double fps);
std::optional<long long> loop_restart(long long frame, long long centre, double before, double after, double fps,
                                      long long last);
std::pair<long long, long long> loop_frames(long long centre, double before, double after, double fps,
                                            long long last);

// Current loop configuration and video bounds: seconds before/after centre, frame rate (0 if unknown), last frame.
struct LoopSpan {
    double before = 0;
    double after = 0;
    double fps = 0;
    long long last = 0;
};

class FrameLoop {
public:
    // Center frame of the loop (the last frame the user navigated to).
    long long centre() const { return centre_; }
    // Updates the loop center to `frame` and cancels any pending loop-restart seek.
    void go_to(long long frame);
    // Clamps the loop center to `last`.
    void keep_within(long long last);
    // Returns the inclusive [first, last] frame range of the loop.
    std::pair<long long, long long> frames(const LoopSpan& span) const;

    // Returns the loop start frame to seek to (nullopt if frame rate is unknown) and marks a seek pending.
    std::optional<long long> jump_to_start(const LoopSpan& span);
    // Called when playback reaches `frame`; returns the loop start frame once past the loop end,
    // ignoring stale positions arriving while a previous jump is still pending.
    std::optional<long long> played(long long frame, const LoopSpan& span);

    // Records whether the user explicitly paused or played, distinguishing manual pauses from end-of-stream stops.
    void set_paused_by_user(bool paused) { paused_by_user_ = paused; }
    // True if playback stopped automatically at `frame` (end of clip or early EOF) and should restart the loop.
    bool restarts(long long frame, const LoopSpan& span, bool video_ended) const;

private:
    long long centre_ = 0;
    bool jump_pending_ = false;  // True after requesting a seek back to loop start until post-seek frames arrive
    bool paused_by_user_ = false;
};

}  // namespace vml::app
