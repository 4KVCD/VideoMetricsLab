// Locates where a short test clip (sample) sits inside a much longer reference
// video by matching against the reference's keyframes.
#pragma once

#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "vml/alignment_reader.h"
#include "vml/cancel.h"
#include "vml/video.h"

namespace vml {

struct SamplePlaces {
    // Best candidate frame offsets (test minus reference, so -N means reference frame N),
    // ordered best-first, accurate to roughly a second for frame-by-frame refinement by align_with().
    std::vector<long long> offsets;
    // True if every other position in the reference was ruled out; false when keyframes were
    // too sparse for the short test, all black, or unreadable.
    bool all_judged = false;
    // True if the reference file has no keyframe index, so no keyframes were read.
    bool no_index = false;
};

// Searches for where `part` of a much shorter test clip matches in `reference`.
// Samples reference keyframes every 5-20 s (then refines promising regions) and
// returns the best candidate offset per frame-by-frame search window (`options`).
// `progress` reports 0..1. Throws Cancelled on cancellation, or std::runtime_error
// on decode failure.
SamplePlaces find_in_reference(const std::string& ffmpeg, const VideoInfo& reference,
                               const std::optional<CropBox>& reference_crop, const FingerprintSpansReader& read,
                               const FrameSpan& part, double fps, const AlignmentOptions& options,
                               const CancelToken& cancel, const std::function<void(double)>& progress = {});

// True if the test video is short enough relative to the reference that it could
// be a sample located past the initial near-start alignment window.
bool may_be_a_sample(double fps, long long reference_frames, long long test_frames, const AlignmentOptions& options);

}  // namespace vml
