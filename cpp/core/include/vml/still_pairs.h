// Frame-pair timestamp mapping, filename formatting, and PNG export shared by
// Video Compare ("Save stills", "Frame pairs at times...") and CLI `stills`.
#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "vml/cancel.h"
#include "vml/frame_extract.h"
#include "vml/options.h"

namespace vml {

// Matched frame indices and timestamps (frame / fps) for a pair.
// `pair_frame` uses Video Compare's reference-based numbering (including lead).
struct StillPair {
    long long pair_frame = 0;
    long long reference_frame = 0;
    long long test_frame = 0;
    double reference_seconds = 0.0;
    double test_seconds = 0.0;
};

// Total comparable frame count for `comparison` after applying `options`' leads
// (ignoring metric-only scoring ranges).
long long whole_video_frames(const FrameComparison& comparison, VmafOptions options);

// Maps `pair_frame` to reference and test frame indices/timestamps (clamping
// test_frame at 0 if before the test video's start).
StillPair still_pair_of(const FrameComparison& comparison, long long pair_frame);

// Reason a timestamp on the reference timeline does not correspond to a valid pair.
enum class PairTimeProblem { none, past_end, before_test };
PairTimeProblem pair_time_problem(const FrameComparison& comparison, double seconds);

// Reference timestamp (seconds) where the test video's frame 0 begins.
double test_start_seconds(const FrameComparison& comparison);

// Resolves `seconds` on the reference timeline to the nearest StillPair
// (round-half-to-even), or nullopt if pair_time_problem() != none.
std::optional<StillPair> still_pair_at(const FrameComparison& comparison, double seconds);

// Formats a sanitized PNG filename:
// "<video> - frame 000123 - 0h12m03.125s [- <metric_score>] - <side>.png".
std::string still_file_name(const std::string& video, long long frame, double seconds, const std::string& metric_score,
                            std::string_view side);

// Ensures every path in `files` is unused on disk by appending a shared " (2)",
// " (3)", ... suffix to all of them if any collides, keeping pairs numbered together.
std::vector<std::filesystem::path> unused_paths(const std::vector<std::filesystem::path>& files);

// Extracts and writes reference + test PNG stills for `pair` into `folder`
// atomically (renders both before writing, and removes the first if the second
// fails to write). Returns written paths. Throws FrameExtractError,
// std::runtime_error, or Cancelled.
std::vector<std::filesystem::path> write_still_pair(const std::string& ffmpeg, const FrameComparison& comparison,
                                                    const StillPair& pair, const std::filesystem::path& folder,
                                                    StillSize size, const PreviewColorSettings& colors,
                                                    const std::string& metric_score, const CancelToken& cancel);

// Parses a timestamp string ("75.5", "1:15.5", "0:01:15.500"; decimals allowed
// on seconds only, minutes/seconds < 60 after a colon). Shared by GUI and CLI.
enum class TimeError { format, negative, not_finite, not_whole, seconds_too_large, minutes_too_large };
struct TimeReading {
    std::optional<double> seconds;  // nullopt on parse failure (see `error`)
    TimeError error = TimeError::format;
};
TimeReading read_time(std::string_view text);
// English error description for `error` (CLI; GUI translates its own).
std::string time_error_text(TimeError error);
// Convenience wrapper returning read_time(text).seconds.
std::optional<double> parse_time(std::string_view text);

// Splits a comma-, semicolon-, or newline-delimited list of timestamps,
// trimming whitespace, skipping empty entries, and stripping a leading UTF-8 BOM.
std::vector<std::string> split_time_list(std::string_view text);

// Decodes a timestamp file (`--at-file` / GUI "Load from file") as UTF-8,
// stripping any UTF-8 BOM. Returns nullopt for unsupported UTF-16 files.
std::optional<std::string> times_file_text(std::string_view bytes);

// Parses a delimited list of timestamps into seconds in order; throws
// std::invalid_argument on the first invalid entry.
std::vector<double> parse_time_list(std::string_view text);

}  // namespace vml
