// Portion of a video pair to compare: whole seconds, milliseconds, or frame indices
// of the reference video (used in VmafOptions and saved comparison recipes).
#pragma once

#include <algorithm>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace vml {

// Unit for ComparedRange start/end bounds:
// - seconds: whole seconds matching CVVDP's 1-second windows (frame_range.h).
// - frames: 0-based frame indices counted from each video's first frame (frame_sync.h).
// - milliseconds: sub-second times; selects frames whose rounded timestamp
//   (i / fps, matching Metric Graphs) falls in the range. Whole-second ranges
//   always use `seconds` to preserve legacy saved-score identities.
// Frame and millisecond ranges are scored by frame index, with CVVDP rounded
// to whole seconds.
enum class RangeUnit { seconds, frames, milliseconds };

// Serialized name for a RangeUnit (used in saved identities, run records, and lists).
constexpr std::string_view range_unit_text(RangeUnit unit) {
    switch (unit) {
    case RangeUnit::frames:
        return "frames";
    case RangeUnit::milliseconds:
        return "milliseconds";
    case RangeUnit::seconds:
        break;
    }
    return "seconds";
}

// Parses a RangeUnit string produced by range_unit_text(), or std::nullopt.
constexpr std::optional<RangeUnit> range_unit_named(std::string_view text) {
    for (const RangeUnit unit : {RangeUnit::seconds, RangeUnit::frames, RangeUnit::milliseconds}) {
        if (text == range_unit_text(unit)) {
            return unit;
        }
    }
    return std::nullopt;
}

struct ComparedRange {
    // Half-open [start, end) in `unit`. `end == 0` runs to the end of the videos;
    // both 0 selects the full videos.
    long long start = 0;
    long long end = 0;
    RangeUnit unit = RangeUnit::seconds;

    bool whole() const { return start <= 0 && end <= 0; }
    bool in_seconds() const { return unit == RangeUnit::seconds; }
    bool in_frames() const { return unit == RangeUnit::frames; }
    bool in_milliseconds() const { return unit == RangeUnit::milliseconds; }
    bool operator==(const ComparedRange&) const = default;
};

// Leading frames skipped at the start of each video before pairing (always >= 0).
// For example, a test video with 36 extra intro frames has test = 36. All other
// frame indices in a comparison are referenced to the source video.
struct Leads {
    Leads() = default;
    Leads(long long source_frames, long long test_frames)
        : source(std::max(0LL, source_frames)), test(std::max(0LL, test_frames)) {}

    long long source = 0;
    long long test = 0;

    bool any() const { return source > 0 || test > 0; }
    // Reference frame N pairs with test frame N + shift().
    long long shift() const { return test - source; }
    // Exclusive end index (in reference frames) where the shorter aligned video ends.
    long long pairs_end(long long source_frames, long long test_frames) const {
        return std::min(source_frames, test_frames - shift());
    }
    bool operator==(const Leads&) const = default;
};

// Builds a time range from [start_ms, end_ms) (end_ms == 0 means to the end).
// Uses RangeUnit::seconds when both endpoints are whole seconds so legacy
// saved-score identities stay unchanged; otherwise uses RangeUnit::milliseconds.
ComparedRange time_range_of(long long start_ms, long long end_ms);

// Converts a millisecond range to a frame range at the reference `fps`.
// Other range units are returned unchanged.
ComparedRange in_frames_at(const ComparedRange& range, double fps);

// Formats a millisecond timestamp as H:MM:SS.mmm (e.g. "0:01:02.500").
std::string range_time_text(long long milliseconds);

// Converts `range` to reference frame bounds [first, end) at `fps`.
// `end` is std::nullopt when the range extends to the end of the video.
std::pair<long long, std::optional<long long>> compared_frames(const ComparedRange& range, double fps);

// Returns the whole-second range CVVDP scores for `range`. Frame ranges are
// rounded to the nearest whole seconds (falling back to the middle frame's
// second if rounding collapses to empty) and clamped to the paired span
// determined by `source_frames`, `test_frames`, and `leads`. Second ranges
// are returned unchanged.
ComparedRange cvvdp_seconds(const ComparedRange& range, double fps, long long source_frames, long long test_frames,
                            const Leads& leads);

}  // namespace vml
