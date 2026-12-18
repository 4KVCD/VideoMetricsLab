// Shared time-to-frame lookup utilities for Metric Graphs, Worst Frames, and
// the Bitrate Viewer so all views map ascending timestamps (in seconds) identically.
#pragma once

#include <algorithm>
#include <cstddef>
#include <optional>
#include <span>

namespace vml {

// Tie-breaking rule when two timestamps are equidistant from the query time.
enum class NearestTie { earlier, later };

// Returns the index of the timestamp closest to `time` (clamped to endpoints; 0 if empty).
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

// Returns the index of the last element <= `at` in `starts`, or std::nullopt if none.
template <typename Number>
std::optional<std::size_t> last_at_or_before(std::span<const Number> starts, Number at) {
    const auto after = std::upper_bound(starts.begin(), starts.end(), at);
    if (after == starts.begin()) {
        return std::nullopt;
    }
    return static_cast<std::size_t>(after - starts.begin()) - 1;
}

// Tolerance for matching millisecond-rounded UI timestamps back to frame times
// (0.5 ms rounding + 1 ns float margin, valid for frame rates below 1000 fps).
inline constexpr double half_a_millisecond = 0.0005 + 1e-9;

// Index of the first frame at or after millisecond-rounded `seconds` (times.size() if none).
inline std::size_t first_at(std::span<const double> times, double seconds) {
    return static_cast<std::size_t>(std::lower_bound(times.begin(), times.end(), seconds - half_a_millisecond) -
                                    times.begin());
}

// Exclusive end index of frames at or before millisecond-rounded `seconds` (0 if none).
inline std::size_t end_at(std::span<const double> times, double seconds) {
    return static_cast<std::size_t>(std::upper_bound(times.begin(), times.end(), seconds + half_a_millisecond) -
                                    times.begin());
}

// Frame numbers paired with their timestamps along a single graph series.
struct LineTimes {
    std::span<const int> frames;  // empty implies sequential indices 0, 1, 2...
    std::span<const double> times;
    double start;  // timestamp offset mapped to graph t = 0

    int frame(std::size_t index) const { return frames.empty() ? static_cast<int>(index) : frames[index]; }
};

// Maps a graph time `seconds` (millisecond-rounded) to a frame index across
// `lines`: first frame >= `seconds` if `at_or_after`, else last frame <= `seconds`.
// Queries the first line that extends to `seconds` so longer series remain
// reachable past shorter ones (issue #140); beyond all lines, returns the
// latest end frame (or std::nullopt when `at_or_after` is true).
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
