// Determines which portion of a test video was scored, computes its bitrate,
// and explains why a result cannot provide a BD-rate encode (rate_table.h).
#pragma once

#include <optional>
#include <string>
#include <utility>

#include "vml/bitrate.h"
#include "vml/results.h"

namespace vml {

// Reason a scored result cannot produce a BD-rate encode (rate_encode()),
// reported in the GUI BD-rate tab and CLI (`compare --scores-csv`, `bdrate`).
enum class RateRefusal {
    none,
    resolution_test,  // test video is a resized reference with no file or bitrate
    range,            // scored over a partial range whose bitrate was not read (or is 0)
    no_bitrate,       // test video bitrate is unknown
};
RateRefusal rate_refusal(const ComparisonResult& result);

// True if `result` covers the entire test video (no range, or range spans from
// frame 0 to the end within durations_match() tolerance, e.g. content-aligned
// shorter test clips), so the whole-file bitrate applies.
bool scores_cover_whole_test(const ComparisonResult& result);
// Same as scores_cover_whole_test() for a single metric (CVVDP's whole-second
// coverage counts as the full test video).
bool metric_covers_whole_test(const ComparisonResult& result, const std::string& key);

// English explanation for `refusal` (used by CLI after "<name>: not in the scores file: ");
// empty for RateRefusal::none.
std::string rate_refusal_reason(RateRefusal refusal);

// Returns the bitrate (bits/s) corresponding to `result`'s scores: whole-file
// bitrate for full-video runs, `scored_bit_rate` for partial ranges, or 0 if
// refused (rate_refusal() != RateRefusal::none).
long long rate_of_scores(const ComparisonResult& result);

// Returns the test video's scored frame range [first, end) when only part of it
// was scored (accounting for test lead), or nullopt if the full test video was
// scored or `result` is a resolution test.
std::optional<std::pair<long long, long long>> scored_test_frames(const ComparisonResult& result);
// Same as scored_test_frames(), but also reports partial ranges for resolution
// tests (used for results JSON "whole_file").
std::optional<std::pair<long long, long long>> frames_scored_of_test(const ComparisonResult& result);

// Computes bitrate (bits/s) for video packets in presentation-order frame range
// [first, end), returning nullopt if none fall in the range.
// - Without `first_frame_time`: `data` must cover the full stream; packets are
//   indexed by presentation order (skipping negative-PTS hidden packets), which
//   handles VFR accurately.
// - With `first_frame_time`: `data` is a partial packet slice; frame indices are
//   derived from packet timestamps relative to `first_frame_time` at `fps`.
std::optional<long long> part_bit_rate(const BitrateData& data, long long first, long long end, double fps = 0,
                                       std::optional<double> first_frame_time = std::nullopt);

// Counts packets in a partial `data` slice whose timestamps fall in frame range
// [first, end) at `fps` relative to `first_frame_time`. A count != (end - first)
// indicates VFR (dropped/added frames) requiring a full-stream read.
long long frames_at_times(const BitrateData& data, long long first, long long end, double fps,
                          double first_frame_time);

// Returns the timestamp of the first displayed frame from the initial packets:
// the first packet at PTS >= 0 if negative-PTS hidden packets exist, else the first packet.
double first_frame_time(const BitrateData& data);

}  // namespace vml
