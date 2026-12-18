// Pre-run pair/geometry validation, frame-range/count estimates, and post-run
// short-comparison diagnostics.
#pragma once

#include <functional>
#include <optional>
#include <string>

#include "vml/cancel.h"
#include "vml/frame_range.h"
#include "vml/options.h"
#include "vml/video.h"

namespace vml {

// Validates pair compatibility via pair_problem(), throwing VmafRunError on mismatch.
void validate_video_pair(const VideoInfo& source, const VideoInfo& distorted, const VmafOptions& options);

// Validates post-crop aspect ratios via shape_problem(), throwing VmafRunError on mismatch.
void validate_display_geometry(const VideoInfo& source, const VideoInfo& distorted,
                               const std::optional<CropBox>& source_crop, const std::optional<CropBox>& distorted_crop);

// Computes the scored and decoded FrameRange for `options` (inferring temporal
// padding from enabled metrics, or overriding explicitly via `looks_around`).
FrameRange run_range(const VmafOptions& options, const VideoInfo& source);
FrameRange run_range(const VmafOptions& options, const VideoInfo& source, bool looks_around);

// Estimates total compared frames (for result metadata) and total decoded
// frames including temporal padding (for progress reporting).
long long estimate_total_frames(const VideoInfo& reference, const VmafOptions& options, const VideoInfo* other);
long long estimate_decoded_frames(const VideoInfo& reference, const VmafOptions& options, const VideoInfo* other);

// Returns a failure reason if `compared` frames fell significantly short of
// `expected`, or std::nullopt if acceptable.
std::optional<std::string> short_comparison(long long expected, long long compared, long long first_frame,
                                            double fps, int step);

// Returns true if `last_end` reaches within 0.5 s or 2 frames of `stated_end`.
bool runs_to_its_length(std::optional<double> last_end, double stated_end, double fps);

// Checks whether `compared` pairs fell short of container-stated frame counts
// (`source_frames` / `test_frames`), indicating undecoded frames in a damaged file.
std::optional<std::string> short_of_its_frames(long long compared, long long first_frame, double fps, int step,
                                               const Leads& leads, std::optional<long long> source_frames,
                                               std::optional<long long> test_frames, bool has_test);

// Convenience wrapper around geometry.h's compares_to_the_end() using VmafOptions.
bool compares_to_the_end(const VmafOptions& options, const VideoInfo& source, const VideoInfo& distorted);

// Injectable file-probe callbacks for short_run_reason() (enables unit testing).
struct ShortRunChecks {
    std::function<std::optional<long long>(bool test)> stated_frames;
    std::function<std::optional<bool>(bool test)> runs_to_its_end;
};
// Core decision logic for short_of_its_videos(): rejects damaged files (short
// of stated frame counts) or truncated files (ending before stated duration),
// while allowing VFR/timestamp-gap videos that run to their stated end.
std::optional<std::string> short_run_reason(long long expected, long long compared, long long first_frame, double fps,
                                            int step, const FrameRange& range, bool to_the_end, bool has_test,
                                            const ShortRunChecks& checks);

// Probes files via `ffprobe` when a run scored fewer frames than expected,
// distinguishing damaged/truncated files (returns error message) from VFR
// timestamp gaps (returns std::nullopt; frame_pairing.h checks sync separately).
std::optional<std::string> short_of_its_videos(long long expected, long long compared, long long first_frame,
                                               double fps, int step, const FrameRange& range, bool to_the_end,
                                               const VideoInfo& source, const VideoInfo* distorted,
                                               const std::string& ffprobe, const CancelToken& cancel);

}  // namespace vml
