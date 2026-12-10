// Which of a line's points is at a time: the rule Metric Graphs, Worst
// Frames and the Bitrate Viewer read their graphs and time boxes by, here
// once so that they cannot come to differ. Times are in seconds, ascending.
#pragma once

#include <algorithm>
#include <cstddef>
#include <optional>
#include <span>

namespace vml {

// Which of two points as near is taken.
enum class NearestTie { earlier, later };

// The index of the time nearest `time`: past the last one, the last; 0 for
// no times.
inline std::size_t nearest_index(std::span<const double> times, double time, NearestTie tie = NearestTie::earlier) {
    const auto after = static_cast<std::size_t>(std::lower_bound(times.begin(), times.end(), time) - times.begin());
    if (after == 0) {
        return 0;
    }
    if (after == times.size()) {
        return after - 1;
    }
    const double to_earlier = time - times[after - 1];
    const double to_later = times[after] - time;
    const bool earlier = tie == NearestTie::earlier ? to_earlier <= to_later : to_earlier < to_later;
    return earlier ? after - 1 : after;
}

// The index of the last of `starts` (times, or frame numbers) at `at` or
// before it: the frame or second under way then. Nothing before the first.
template <typename Number>
std::optional<std::size_t> last_at_or_before(std::span<const Number> starts, Number at) {
    const auto after = std::upper_bound(starts.begin(), starts.end(), at);
    if (after == starts.begin()) {
        return std::nullopt;
    }
    return static_cast<std::size_t>(after - starts.begin()) - 1;
}

// A time typed to the millisecond is a frame's when it is this near it: half
// a millisecond, as a frame's time is shown rounded (FrameControls::
// time_text), and a nanosecond for the doubles' own rounding. Without that,
// frame 165 at 30000/1001 fps, at 5.5055 s and shown as 5.506, was read back
// as frame 166. The frames of rates under 1000 fps are further apart.
inline constexpr double half_a_millisecond = 0.0005 + 1e-9;

// The index of the first frame at `seconds` or after, a time typed to the
// millisecond; times.size() where there is none.
inline std::size_t first_at(std::span<const double> times, double seconds) {
    return static_cast<std::size_t>(std::lower_bound(times.begin(), times.end(), seconds - half_a_millisecond) -
                                    times.begin());
}

// One past the index of the last frame at `seconds` or before, a time typed
// to the millisecond; 0 where there is none.
inline std::size_t end_at(std::span<const double> times, double seconds) {
    return static_cast<std::size_t>(std::upper_bound(times.begin(), times.end(), seconds + half_a_millisecond) -
                                    times.begin());
}

// A line's frames in time: frame `frames`[i] at `times`[i].
struct LineTimes {
    std::span<const int> frames;  // empty: 0, 1, 2...
    std::span<const double> times;
    double start;  // the time, among `times`, that the graph shows as 0

    int frame(std::size_t index) const { return frames.empty() ? static_cast<int>(index) : frames[index]; }
};

// The frame at `seconds` on the graph, a time typed to the millisecond: the
// first at it or after (`at_or_after`), or the last at it or before. The
// first of `lines` the time is not past the end of answers, as the frame
// boxes reach the longest line's last frame (issue #140: the first line
// alone answered, so a time past its end went to its last frame). Past every
// line's end, the latest last frame, or nothing for `at_or_after`.
inline std::optional<int> frame_at_time(std::span<const LineTimes> lines, double seconds, bool at_or_after) {
    std::optional<int> last;
    for (const LineTimes& line : lines) {
        if (line.times.empty()) {
            continue;
        }
        const double at = seconds + line.start;
        const std::size_t first = first_at(line.times, at);
        if (first == line.times.size()) {
            last = std::max(last.value_or(0), line.frame(first - 1));
            continue;
        }
        if (at_or_after) {
            return line.frame(first);
        }
        const std::size_t end = end_at(line.times, at);
        return end == 0 ? std::nullopt : std::optional(line.frame(end - 1));
    }
    return at_or_after ? std::nullopt : last;
}

}  // namespace vml
