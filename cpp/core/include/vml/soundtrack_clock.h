// Interpolated audio playback clock for native video playback. Smooths the
// audio device's coarse ~10 ms steps between polls so high-refresh (120 fps)
// video does not skip frames.
#pragma once

#include <optional>
#include <utility>

namespace vml {

class SoundtrackClock {
public:
    // Returns the smoothed playback position (ms from the first video frame)
    // given the raw audio device `reading` (ms on file timeline) at steady-clock
    // time `now` (s). While playing, extrapolates monotonically from the last
    // position, clamped within [reading, reading + step].
    std::optional<double> poll(std::optional<double> reading, double now);
    // Uninterpolated last device clock reading (ms from first video frame),
    // used to detect playback lag.
    std::optional<double> reading_ms() const { return reading_ms_; }
    // Sets playback state; toggling resets interpolation from now.
    void set_playing(bool playing);
    bool playing() const { return playing_; }
    // Clears interpolation state after a seek.
    void restart();
    // Timestamp (ms) of the video's first frame on the file timeline.
    void set_offset(int offset_ms) { offset_ms_ = offset_ms; }
    int offset_ms() const { return offset_ms_; }

private:
    int offset_ms_ = 0;
    bool playing_ = false;
    std::optional<double> reading_ms_;
    std::optional<double> last_reading_;
    double step_ms_ = 10.0;
    std::optional<std::pair<double, double>> given_;  // (returned ms, steady time s)
};

}  // namespace vml
