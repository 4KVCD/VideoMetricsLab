// Where a test video far shorter than the reference, a sample cut from it, sits in
// it: looked for among the reference's keyframes.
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
    // The few likeliest places, the best first, as offsets (test minus reference, so -N for the reference's frame N),
    // for align_with's `center` to prove frame by frame: right to about a second.
    std::vector<long long> offsets;
    // Every other place in the reference is ruled out. Not so where its keyframes tell nothing: too far apart for a
    // test this short, black, or not read at all.
    bool all_judged = false;
    // Its file has no index to find its keyframes by: none was read.
    bool no_index = false;
};

// Where `part` of a test video much shorter than the reference (a sample cut from it) may sit in it: that part's
// pictures, by `read`, against the reference's keyframes, one in every 5 to 20 seconds and then more where those
// leave a place open. Of places that one look frame by frame covers (`options`), the likest alone. `progress` 0 to 1.
// Throws Cancelled, and std::runtime_error where a video cannot be decoded.
SamplePlaces find_in_reference(const std::string& ffmpeg, const VideoInfo& reference,
                               const std::optional<CropBox>& reference_crop, const FingerprintSpansReader& read,
                               const FrameSpan& part, double fps, const AlignmentOptions& options,
                               const CancelToken& cancel, const std::function<void(double)>& progress = {});

// Whether a test is looked for in the whole reference (find_in_reference): one far shorter than the reference, which
// could sit anywhere past the offsets looked at near its start.
bool may_be_a_sample(double fps, long long reference_frames, long long test_frames, const AlignmentOptions& options);

}  // namespace vml
