// Detection of potential frame-pairing drift (e.g., timestamp gaps in a source
// remux filled by duplicate frames in a CFR encode). Since frames pair by index,
// any frame-count mismatch silently misaligns all subsequent frames.
//
// A fast check (frames_short_of_lengths) flags runs that scored fewer pairs
// than both durations imply. Exact verification (count_frames_short) checks
// container-stated frame counts first, and optionally scans whole files when
// Settings::check_frame_counts / `--frame-counts on` is enabled.
#pragma once

#include <functional>
#include <optional>
#include <string>

#include <nlohmann/json.hpp>

#include "vml/cancel.h"
#include "vml/results.h"
#include "vml/video.h"

namespace vml {

// Returns the number of frame pairs spanned by `result` (based on the furthest
// frame metric plus its step, using `step` for single-frame metrics; 0 if none).
long long scored_frame_pairs(const ComparisonResult& result, int step = 1);

// Flags a full-length run (`to_the_end`) that scored at least 2 fewer frame
// pairs than both videos' lead-adjusted durations imply. Returns std::nullopt
// for ranged runs, resolution tests, unknown durations, or matching lengths.
std::optional<FramesShort> frames_short_of_lengths(const ComparisonResult& result, bool to_the_end, int step);

// Callback returning a video's frame count, or std::nullopt if unavailable.
using FrameCounter = std::function<std::optional<long long>(const VideoInfo& video)>;

// Populates `short_of` with actual lead-adjusted frame counts from `count`
// (invoked for both videos concurrently). Leaves uncounted if either count is
// missing/zero, and sets `counts_refused` if either count exceeds its duration
// by >1% and >10 frames (e.g., interlaced field counts).
FramesShort count_frames_short(const FramesShort& short_of, const VideoInfo& source, const VideoInfo& test,
                               const FrameCounter& count, const Leads& leads = {});

// Formats a user-facing explanation of `short_of` (uncertain, out of sync, or in sync).
std::string frames_short_note(const FramesShort& short_of);

// Formats frames_short_note() for CLI/log lines (lowercase, no trailing period;
// empty when frames are confirmed in sync).
std::string frames_short_text(const FramesShort& short_of);

// Builds the "frame_sync" JSON object for result exports ("status", "note",
// paired frame count, expected frame count, and per-video counts).
nlohmann::ordered_json frame_pairing_json(const ComparisonResult& result);

// Creates a FrameCounter backed by `ffprobe`: uses trusted_frame_count() first,
// and falls back to full-file count_shown_video_packets() if `read_whole_files`
// is true. Throws Cancelled.
FrameCounter container_frame_counter(std::string ffprobe, CancelToken cancel, bool read_whole_files);

// Wraps `count` with thread-safe per-file memoization so concurrent or repeated
// queries for the same file (such as the shared reference) only count it once.
FrameCounter counting_each_file_once(FrameCounter count);

}  // namespace vml
