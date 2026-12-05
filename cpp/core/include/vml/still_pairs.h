// Frame pairs to save as stills (Video Compare's Save stills and Frame pairs
// at times..., the command line's stills): which frame of each video a time
// on the reference's own clock is, and the names their files are given. One
// set of rules for the window and the command line.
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

// One frame of the pair: Video Compare's number for it (FrameComparison's
// frames are the reference's own, its lead's frames included), and each
// video's own frame and time (frame / fps), as each video's own player would
// show them.
struct StillPair {
    long long pair_frame = 0;
    long long reference_frame = 0;
    long long test_frame = 0;
    double reference_seconds = 0.0;
    double test_seconds = 0.0;
};

// The frames a pair offers (FrameComparison::frame_count): the shorter
// video's (a resolution test's source's), as a run would bound them after
// `options`' leads, but whatever range the metrics have: that range is the
// metrics' alone. Video Compare's and the command line's stills alike.
long long whole_video_frames(const FrameComparison& comparison, VmafOptions options);

// Pair frame `pair_frame` (Video Compare's) of `comparison`: the reference's
// own; the test's by the leads (video_frame), its first where that is before
// it (as extract_frame_png shows it), so never below 0.
StillPair still_pair_of(const FrameComparison& comparison, long long pair_frame);

// Why a time on the reference's clock is no pair of `comparison`'s: past the
// frames compared, or before the test video's first frame (a test video
// that starts later than the reference: that frame of the reference has no
// picture of the test's to pair with).
enum class PairTimeProblem { none, past_end, before_test };
PairTimeProblem pair_time_problem(const FrameComparison& comparison, double seconds);

// The reference's time (its own clock) of the test video's first frame,
// where a time before it is refused (PairTimeProblem::before_test).
double test_start_seconds(const FrameComparison& comparison);

// The pair at `seconds` on the reference's own clock (Video Compare's
// Timestamp box's too): the reference's frame there, the nearest, a half to
// the even frame, as that box takes a time (the last frame for a time in
// the last half frame); then the test's by the leads. Nothing where
// pair_time_problem says why.
std::optional<StillPair> still_pair_at(const FrameComparison& comparison, double seconds);

// A still's file name: its video's name (a file name's stem), its own frame
// (six digits at least) and time, the metric and score where it is a worst
// frame's, then which video it is:
// "<name> - frame 000123 - 0h12m03.125s - VMAF 40.00 - reference.png".
// Characters a file name cannot hold are replaced (file_name_of).
std::string still_file_name(const std::string& video, long long frame, double seconds, const std::string& metric_score,
                            std::string_view side);

// `file`, else "name (2).png" and so on: a name not taken in its folder.
std::filesystem::path unused_path(const std::filesystem::path& file);

// `files` as they are, else each with the same " (2)", " (3)"... before its
// extension: the first number no one of them has taken in its folder, so
// that a pair's two files keep one number.
std::vector<std::filesystem::path> unused_paths(const std::vector<std::filesystem::path>& files);

// Writes `pair`'s two stills into `folder`, the reference's then the test
// video's: each its video's frame as Video Compare's still frames show it
// (`colors`: HDR mapped to SDR as the tab maps it), at `size`, named by
// still_file_name after the reference's and the test video's file names
// (and `metric_score`), each a name not taken (unused_path). Both pictures
// are made before either file is written, and a file that cannot be written
// removes the other: both files or neither. Returns them. Throws
// FrameExtractError (a picture that cannot be made), std::runtime_error (a
// file that cannot be written, naming it) and Cancelled.
std::vector<std::filesystem::path> write_still_pair(const std::string& ffmpeg, const FrameComparison& comparison,
                                                    const StillPair& pair, const std::filesystem::path& folder,
                                                    StillSize size, const PreviewColorSettings& colors,
                                                    const std::string& metric_score, const CancelToken& cancel);

// A time as seconds, as Video Compare's Timestamp box reads it: "75.5",
// "1:15.5" or "0:01:15.500" (seconds, M:SS or H:MM:SS): only the seconds may
// have decimals, and minutes and seconds after a colon are below 60. One
// reading for the window and the command line.
enum class TimeError { format, negative, not_finite, not_whole, seconds_too_large, minutes_too_large };
struct TimeReading {
    std::optional<double> seconds;  // nothing: refused, for `error`
    TimeError error = TimeError::format;
};
TimeReading read_time(std::string_view text);
// What `error` is, in English (the command line's; the window translates its own).
std::string time_error_text(TimeError error);
// read_time's seconds, or nothing.
std::optional<double> parse_time(std::string_view text);

// A list of times' entries, separated by commas, semicolons or line breaks,
// each without the spaces around it; blank ones left out. A UTF-8 byte
// order mark before the first (Notepad's "UTF-8 with BOM") is no part of it.
std::vector<std::string> split_time_list(std::string_view text);

// The text of a file of times (stills' --at-file, the window's Load from
// file), from its bytes: UTF-8, a byte order mark at its start dropped, so
// that it can follow other times. Nothing for UTF-16 (PowerShell 5's `>`
// writes it), which is not read.
std::optional<std::string> times_file_text(std::string_view bytes);

// A list of times (split_time_list) as seconds in the order given. Throws std::invalid_argument
// naming the first entry that is not a time.
std::vector<double> parse_time_list(std::string_view text);

}  // namespace vml
