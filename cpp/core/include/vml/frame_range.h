// Frame-range calculation for partial-video comparisons, including temporal
// context padding for metrics that inspect neighboring frames.
//
// Frames retain their whole-video indices (0-based from each video's first
// frame) so ranged scores match full-video scores identically. Whole seconds
// follow CVVDP's binning: frame i belongs to second (long long)(i / fps).
// Temporal metrics (VMAF: 4 back / 1 ahead; XPSNR: 2 back; CVVDP: 0.25 s back)
// decode 1 second (at least 4 frames) before the range and 1 frame past it,
// discarding scores outside the requested range. Subsampled runs align
// `decode_start` to a multiple of `step`.
#pragma once

#include <optional>
#include <string>
#include <utility>

#include "vml/compared_range.h"
#include "vml/range_seek.h"
#include "vml/results.h"

namespace vml {

// Returns the 0-based CVVDP second index containing `frame` at `fps`.
long long second_of_frame(long long frame, double fps);

// Returns the first frame index belonging to `second` (or a later second if fps < 1).
long long first_frame_of_second(long long second, double fps);

// Returns the exclusive end second covering `frames` frames (0 if frames <= 0).
long long end_second_of(long long frames, double fps);

struct FrameRange {
    long long start = 0;                  // first frame to score (inclusive)
    std::optional<long long> end;         // exclusive end of scored frames (nullopt = EOF)
    long long decode_start = 0;           // first frame to decode (inclusive, with lookbehind)
    std::optional<long long> decode_end;  // exclusive end of decoded frames (nullopt = EOF)

    // Per-video leads; all indices above remain in reference-video coordinates
    // (reference frame N pairs with test frame N + leads.shift()).
    Leads leads{};

    // Returns true if this covers the entire video from frame 0 to EOF.
    bool whole() const { return start == 0 && !end; }
    // A final sample represents only the part of its interval inside the requested range.
    long long covered_until(long long exclusive) const {
        const auto stop = end && *end < exclusive ? *end : exclusive;
        return stop > start ? stop - start : 0;
    }
    bool operator==(const FrameRange&) const = default;
};

// Clamps `range`'s start and decode_start to at least `leads.source` (aligned
// to `step`) so lead frames never leak into temporal metric windows.
FrameRange with_leads(FrameRange range, const Leads& leads, int step);

// Shifts `range` into a single video's own 0-based frame coordinates (clearing leads).
FrameRange video_frames(const FrameRange& range, long long shift);
inline FrameRange source_frames(const FrameRange& range) { return video_frames(range, 0); }
inline FrameRange test_frames(const FrameRange& range) { return video_frames(range, range.leads.shift()); }

// Computes the scored and decoded FrameRange for whole seconds [first_second,
// end_second) (0 = EOF) at `fps` with subsampling `step` and temporal context
// flag `looks_around` (VMAF, XPSNR, CVVDP).
FrameRange frame_range(long long first_second, long long end_second, double fps, int step, bool looks_around);
// Overload accepting a ComparedRange (seconds, milliseconds, or frames).
FrameRange frame_range(const ComparedRange& range, double fps, int step, bool looks_around);

// Returns an error message if subsampling `step` skips every frame in `range`,
// or std::nullopt if at least one frame will be scored.
std::optional<std::string> subsampled_range_problem(const FrameRange& range, int step);

// Returns `one`'s scored span paired with the union of both decode spans (used
// when a pass combines frame metrics with CVVDP's whole-second bounds).
FrameRange union_of(const FrameRange& one, const FrameRange& other);

// Builds an FFmpeg `trim` filter for `range`'s decode bounds (by frame index,
// or by verified timestamp when `seek` is used), or std::nullopt for whole videos.
std::optional<std::string> range_trim_filter(const FrameRange& range,
                                             const std::optional<RangeSeek>& seek = std::nullopt);

// Records `range_frames` ([start, end]) on `provenance` for ranged runs
// (using `reached` when provided, e.g., for CVVDP's final second). No-op for whole videos.
void mark_range(MetricProvenance& provenance, const FrameRange& range,
                std::optional<long long> reached = std::nullopt);

// Returns the whole-second span [first, end) (0 = EOF) represented by
// `provenance.range_frames`, or std::nullopt for whole-video scores.
std::optional<std::pair<long long, long long>> scored_seconds(const MetricProvenance& provenance, double fps);

// Returns the ComparedRange represented by `provenance.range_frames` (whole
// seconds if aligned to second boundaries, else frames), or std::nullopt for
// whole-video scores.
std::optional<ComparedRange> scored_frames(const MetricProvenance& provenance, double fps);

// Builds a time ComparedRange from [start_ms, end_ms) at `fps`: uses whole
// seconds only when both bounds are whole seconds AND select the exact same
// frames as millisecond rounding; otherwise uses milliseconds.
ComparedRange time_range_at(long long start_ms, long long end_ms, double fps);

// Converts `range` to frames (`frames == true`) or time (`frames == false`) at
// `fps`, preserving the exact frame set. Returns std::nullopt if `fps` is invalid.
std::optional<ComparedRange> range_in_unit(const ComparedRange& range, bool frames, double fps);

// Switches the UI range unit to frames or time, restoring `before` if `current`
// still represents the same frames (avoiding cumulative rounding drift on
// back-and-forth toggles).
ComparedRange switch_range_unit(const ComparedRange& current, const std::optional<ComparedRange>& before, bool frames,
                                double fps);

}  // namespace vml
