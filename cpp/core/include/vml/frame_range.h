// The frames a run compares when it is given a range of whole seconds, and
// those it decodes for them.
//
// A range's frames keep their numbers in the whole video (frame N pairs with
// N, counted from each video's first frame: frame_sync.h), so that its
// scores are the same frames' scores of a run over the whole video. Its
// seconds are counted as CVVDP counts them, the reference's frame i being in
// second (long long)(i / fps) (vship_lanes.h's CvvdpLane): a range is then
// whole CVVDP seconds, each scored as in a run over the whole video.
//
// Some metrics look at frames around the one they score: VMAF's motion up to
// 4 frames back (its five-frame window and moving average) and 1 ahead,
// XPSNR 2 back, CVVDP a quarter of a second back (Vship's temporal filter).
// A run with them decodes a second before the range (at least 4 frames) and
// a frame past it, and keeps only the range's scores: its first frames, with
// nothing before them, are scored as no run over the whole video scores
// them. Subsampled runs score the whole video's every n-th frame, so the
// first frame decoded is a multiple of n.
#pragma once

#include <optional>
#include <string>
#include <utility>

#include "vml/compared_range.h"
#include "vml/range_seek.h"
#include "vml/results.h"

namespace vml {

// The second a frame is in, as CVVDP counts them at the reference's `fps`.
long long second_of_frame(long long frame, double fps);

// The first frame of second `second` (or of a later one, where a second has
// no frame of its own: below 1 fps).
long long first_frame_of_second(long long second, double fps);

// The end, in whole seconds, of the ranges that reach the last of `frames`
// frames: the second after the last frame's (0 for no frames). A range's
// second s has a frame of them exactly when s < end_second_of(frames).
long long end_second_of(long long frames, double fps);

struct FrameRange {
    long long start = 0;                  // the first frame compared
    std::optional<long long> end;         // the first frame past them; none: to the end
    long long decode_start = 0;           // the first frame decoded
    std::optional<long long> decode_end;  // the first frame not decoded; none: to the end

    // Each video's lead (VmafOptions::source_lead_frames, test_lead_frames):
    // the frames at its start passed over before the two are paired. The
    // frames above stay the reference's (with_leads): its frame N pairs with
    // the test video's N - source_lead + test_lead, from the reference's lead
    // on.
    long long source_lead = 0;
    long long test_lead = 0;

    // Whether it is the whole video, as a run without a range compares it.
    bool whole() const { return start == 0 && !end; }
    bool has_lead() const { return source_lead != 0 || test_lead != 0; }
    // How far the test video's frame numbers are from the reference's.
    long long test_shift() const { return test_lead - source_lead; }
    bool operator==(const FrameRange&) const = default;
};

// `range` (the reference's frames) with each video's lead: it starts, and
// decodes, at the reference's lead at the earliest (a multiple of `step`
// still), so that no frame of either lead reaches the metrics that look
// around (VMAF's motion, XPSNR, CVVDP).
FrameRange with_leads(FrameRange range, long long source_lead, long long test_lead, int step);

// One video's own frames of `range`, numbered from that video's first frame:
// every frame of it moved on by `shift`, and no lead left. What its trim, its
// seek and its decoder's passing over count.
FrameRange video_frames(const FrameRange& range, long long shift);
inline FrameRange source_frames(const FrameRange& range) { return video_frames(range, 0); }
inline FrameRange test_frames(const FrameRange& range) { return video_frames(range, range.test_shift()); }

// The frames of seconds [first_second, end_second) (end_second 0: to the
// end) at the reference's `fps`, for a run scoring every `step`-th frame.
// `looks_around`: the run has a metric that looks at the frames around the
// one it scores (VMAF, XPSNR, CVVDP).
FrameRange frame_range(long long first_second, long long end_second, double fps, int step, bool looks_around);
// The same for a range of seconds or of frames (compared_frames); a range
// of frames that looks around decodes a second before it too.
FrameRange frame_range(const ComparedRange& range, double fps, int step, bool looks_around);

// Why a run scoring every `step`-th frame (the whole video's multiples of
// `step`) of `range` (a run's: with its leads) would score none: a range
// that ends before the first of them it reaches. Nothing where it scores one,
// or the range has no end.
std::optional<std::string> subsampled_range_problem(const FrameRange& range, int step);

// `one`'s compared frames, decoding what both decode: a pass whose metrics
// compare different frames (CVVDP's whole seconds of a range of frames).
FrameRange union_of(const FrameRange& one, const FrameRange& other);

// FFmpeg's filter at the head of a video's chain that keeps the frames a run
// decodes, counting them as the numbering after it does (frame_sync.h), or
// nothing for a run over the whole video. A video read from a `seek` has no
// pictures to count from: they are kept by their timestamps, which the seek's
// proof ties to their numbers.
std::optional<std::string> range_trim_filter(const FrameRange& range,
                                             const std::optional<RangeSeek>& seek = std::nullopt);

// A ranged run's scores say which frames they are of: their provenance's
// range_frames, [start, end] (`reached`: the first frame past those it
// scored, which CVVDP's last second needs; else the range's end, null: to
// the end). Scores saved before ranges, of a duration limit (the range
// from 0), say nothing and had a frame more for VMAF's look ahead: the
// saved scores tell them apart by it (metric_cache.cpp). Nothing for the
// whole videos.
void mark_range(MetricProvenance& provenance, const FrameRange& range,
                std::optional<long long> reached = std::nullopt);

// The whole seconds a score's range_frames came from, [first, second) (0: to
// the end); nothing for a score of the whole videos.
std::optional<std::pair<long long, long long>> scored_seconds(const MetricProvenance& provenance, double fps);

// The range a frame score's range_frames came from: whole seconds where it
// starts and ends on their edges (as a range of seconds' frame scores do),
// else frames. Nothing for a score of the whole videos. (CVVDP's always
// cover whole seconds: scored_seconds.)
std::optional<ComparedRange> scored_frames(const MetricProvenance& provenance, double fps);

// A range of time from `start_ms` to `end_ms` (an end of 0: to the end) at
// the reference's `fps`: whole seconds where both are and the seconds hold
// the same frames as the milliseconds (whole seconds count their frames by
// first_frame_of_second's rule, milliseconds by the nearest millisecond: a
// frame within half a millisecond below a second's edge shows as the edge,
// but is in the second before), else milliseconds. Without a frame rate,
// time_range_of's.
ComparedRange time_range_at(long long start_ms, long long end_ms, double fps);

// `range` in frames (`frames`) or in time, at the reference's `fps`: the same
// frames. A time is a frame's to the nearest millisecond, as Metric Graphs
// shows it (in whole seconds where both ends are). The whole videos stay the
// whole videos, and a range already in the unit is itself; nothing where the
// frame rate is not known.
std::optional<ComparedRange> range_in_unit(const ComparedRange& range, bool frames, double fps);

// The range after the Range unit is switched to frames (`frames`) or to time:
// `before`, the range the previous switch left, where `current` is still the
// same frames (switched back with no edit: the range as it was typed, not
// rounded to frames' times); else `current` in the new unit. Without a frame
// rate: `before` where the previous switch could not convert either (the
// whole videos still), else the whole videos.
ComparedRange switch_range_unit(const ComparedRange& current, const std::optional<ComparedRange>& before, bool frames,
                                double fps);

}  // namespace vml
