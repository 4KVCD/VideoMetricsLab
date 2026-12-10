// The checks around a run: whether the pair can be compared, the range and frames a
// run covers, and why a run came out short.
#pragma once

#include <functional>
#include <optional>
#include <string>

#include "vml/cancel.h"
#include "vml/frame_range.h"
#include "vml/options.h"
#include "vml/video.h"

namespace vml {

// Throws VmafRunError when the two videos' timelines do not allow a
// comparison (geometry.h's pair_problem).
void validate_video_pair(const VideoInfo& source, const VideoInfo& distorted, const VmafOptions& options);

// Throws VmafRunError when the two pictures are different shapes after
// cropping: scaling one to the other would stretch it, and the score would
// look like any other while meaning nothing.
void validate_display_geometry(const VideoInfo& source, const VideoInfo& distorted,
                               const std::optional<CropBox>& source_crop, const std::optional<CropBox>& distorted_crop);

// The frames a run of `options` compares and decodes (frame_range.h), the
// range's seconds counted at `source`'s frame rate, as CVVDP counts them:
// VMAF and XPSNR look at the frames around the one they score.
FrameRange run_range(const VmafOptions& options, const VideoInfo& source);
// The same where a pass's metrics look around (`looks_around`) or not, whatever `options` asks for.
FrameRange run_range(const VmafOptions& options, const VideoInfo& source, bool looks_around);

// How many frames a run compares (to the shorter video's end, within the
// range): the result's compared frames. An estimate, at `reference`'s frame
// rate.
long long estimate_total_frames(const VideoInfo& reference, const VmafOptions& options, const VideoInfo* other);

// How many frames FFmpeg passes for it (with those its metrics look at
// around the range), which sizes the progress.
long long estimate_decoded_frames(const VideoInfo& reference, const VmafOptions& options, const VideoInfo* other);

// Why `compared` frames, counted like `expected` from frame `first_frame`,
// are too few to stand for the video (one of the two was cut short), or
// nothing.
std::optional<std::string> short_comparison(long long expected, long long compared, long long first_frame,
                                            double fps, int step);

// Whether a video whose last frame ends at `last_end` (last_frame_end) runs
// to `stated_end`, where its stated length ends on the same timeline
// (length_counts_from): within half a second, or two frames at `fps`. Not
// known (no `last_end`, or no end): no.
bool runs_to_its_length(std::optional<double> last_end, double stated_end, double fps);

// Why `compared` pairs from frame `first_frame` (counted as short_comparison
// counts them) are too few for the frames the videos' files hold, where
// they state them (trusted_frame_count): `source_frames`, and
// `test_frames` unless `has_test` is false (a resolution test, made from the
// reference). The pairs, from the first, end with the video that runs out
// first (the test video's frames moved by `test_shift`, FrameRange::
// test_shift): fewer than that, and a decoder gave no picture for some
// frames the file holds, a damaged file. Nothing where they are enough, or
// a count is not stated.
std::optional<std::string> short_of_its_frames(long long compared, long long first_frame, double fps, int step,
                                               long long test_shift, std::optional<long long> source_frames,
                                               std::optional<long long> test_frames, bool has_test);

// Whether a run of `options` compares `source` and `distorted` to their
// ends (geometry.h's compares_to_the_end): no range, or with leads only the
// range pair_setup gives them. A lead alone makes the reference's range
// start at it. Such a run gets a frame pairing's verdict (frame_pairing.h),
// leads or not.
bool compares_to_the_end(const VmafOptions& options, const VideoInfo& source, const VideoInfo& distorted);

// short_of_its_videos' decision, its reads of the files given: `stated_frames(test)`, the count a file states
// (trusted_frame_count), `runs_to_its_end(test)`, whether its last frame comes at its stated end (nothing: not
// known, its probe read nothing). A shortfall against counts both files state is the damaged-file refusal
// whatever the ends say; without one, only a video read to end early is cut short (short_comparison's reason),
// and the rest gaps (nothing).
struct ShortRunChecks {
    std::function<std::optional<long long>(bool test)> stated_frames;
    std::function<std::optional<bool>(bool test)> runs_to_its_end;
};
std::optional<std::string> short_run_reason(long long expected, long long compared, long long first_frame, double fps,
                                            int step, const FrameRange& range, bool to_the_end, bool has_test,
                                            const ShortRunChecks& checks);

// short_comparison, for a run of `range` of `source` and, unless null,
// `distorted`: where `to_the_end` (compares_to_the_end), unless both run to
// their stated lengths (last_frame_end, read only when the run is short; one
// whose last frame could not be read is not taken for short).
// Then the frames missing are gaps in their timestamps, a variable frame
// rate (an encode that dropped frames, or kept a source's gaps), not an end
// cut off: the run stands, and its frame pairing (frame_pairing.h) says
// whether its pairs are in step. Estimated from the length, such a video's
// frames are too many: Matroska states no count. Before that, where the
// frames both files state they hold are more than were compared
// (short_of_its_frames): a damaged file, whose decoder gave no picture for
// some, refused whatever its end looks like (short_run_reason). Where a file
// states no count it is not read through here: the frame pairing's count
// (with Settings::check_frame_counts) tells after the run.
std::optional<std::string> short_of_its_videos(long long expected, long long compared, long long first_frame,
                                               double fps, int step, const FrameRange& range, bool to_the_end,
                                               const VideoInfo& source, const VideoInfo* distorted,
                                               const std::string& ffprobe, const CancelToken& cancel);

}  // namespace vml
