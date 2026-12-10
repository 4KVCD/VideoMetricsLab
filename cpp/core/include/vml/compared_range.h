// The part of the videos a comparison compares: whole seconds of the
// reference, milliseconds of it, or frames (VmafOptions' range, a saved
// comparison's recipe).
#pragma once

#include <algorithm>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace vml {

// What a range's start and end count:
// - seconds as CVVDP counts them (frame_range.h), each scored as in a run
//   over the whole video (CVVDP's too);
// - frames numbered from each video's first (frame_sync.h);
// - milliseconds, a time that is not whole seconds: the frames whose times
//   (frame i's: i / fps), to the nearest millisecond as Metric Graphs shows
//   them, are in the range. Never used for whole seconds, which keep the
//   identity they have always had.
// Frames and milliseconds are scored as frames, CVVDP's rounded to whole
// seconds.
enum class RangeUnit { seconds, frames, milliseconds };

// The unit as it is written to files: a saved comparison's identity (where it
// is not seconds), the run record and the comparison list file.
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

// The unit range_unit_text() writes as `text`; nothing for other text.
constexpr std::optional<RangeUnit> range_unit_named(std::string_view text) {
    for (const RangeUnit unit : {RangeUnit::seconds, RangeUnit::frames, RangeUnit::milliseconds}) {
        if (text == range_unit_text(unit)) {
            return unit;
        }
    }
    return std::nullopt;
}

struct ComparedRange {
    // From `start` to `end` in `unit`, the first second, frame or millisecond
    // past the range; an end of 0 compares to the videos' end. Both 0: the
    // whole videos.
    long long start = 0;
    long long end = 0;
    RangeUnit unit = RangeUnit::seconds;

    bool whole() const { return start <= 0 && end <= 0; }
    bool in_seconds() const { return unit == RangeUnit::seconds; }
    bool in_frames() const { return unit == RangeUnit::frames; }
    bool in_milliseconds() const { return unit == RangeUnit::milliseconds; }
    bool operator==(const ComparedRange&) const = default;
};

// Each video's lead: the frames at its start passed over before the two are paired (a test video that starts 36 frames
// later: test 36), never below 0. Every other frame number of a comparison is the reference's.
struct Leads {
    Leads() = default;
    Leads(long long source_frames, long long test_frames)
        : source(std::max(0LL, source_frames)), test(std::max(0LL, test_frames)) {}

    long long source = 0;
    long long test = 0;

    bool any() const { return source > 0 || test > 0; }
    // The reference's frame N pairs with the test video's N + shift().
    long long shift() const { return test - source; }
    // The frame past the last pair of videos of that many frames, the reference's: where either video ends.
    long long pairs_end(long long source_frames, long long test_frames) const {
        return std::min(source_frames, test_frames - shift());
    }
    bool operator==(const Leads&) const = default;
};

// A range of time from `start_ms` to `end_ms` (an end of 0: to the end):
// whole seconds where both are, so that such a range keeps the identity
// it has always had, else milliseconds.
ComparedRange time_range_of(long long start_ms, long long end_ms);

// A range of milliseconds as the range of frames it covers at the
// reference's `fps`; any other range as it is.
ComparedRange in_frames_at(const ComparedRange& range, double fps);

// A time of a range in milliseconds as H:MM:SS.mmm (0:01:02.500).
std::string range_time_text(long long milliseconds);

// The frames of `range` at the reference's `fps`: [first, end), no end: to
// the videos' end.
std::pair<long long, std::optional<long long>> compared_frames(const ComparedRange& range, double fps);

// The whole seconds CVVDP scores of `range`, which scores a second at a time:
// a range of frames rounded to the nearest seconds (one rounded to none: the
// second with its middle frame), from the second of the reference's lead at
// the earliest, and ending no later than the second after the last pair's: the
// two videos' frames, each with its lead (VmafOptions::pair_leads). A range of
// seconds is its own.
ComparedRange cvvdp_seconds(const ComparedRange& range, double fps, long long source_frames, long long test_frames,
                            const Leads& leads);

}  // namespace vml
