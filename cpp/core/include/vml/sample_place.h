// Where a test video far shorter than the reference, a sample cut from it, sits in
// it: the whole reference searched at a small size.
#pragma once

#include <functional>
#include <vector>

#include "vml/alignment_reader.h"
#include "vml/cancel.h"

namespace vml {

// Where a test video much shorter than the reference (a sample cut from it) may sit in it: the test's first
// seconds of content against every place in the reference, both read at a small size (the reference whole,
// once, by `read`'s run from its start). The offsets (test minus reference, so -N for the reference's frame
// N) of the few best places, best first and at least a few seconds apart, for align_with's `center` to
// confirm frame by frame; empty where nothing stands out. `progress` 0 to 1. Throws Cancelled.
std::vector<long long> find_in_reference(const FingerprintSpansReader& read, double fps, long long reference_frames,
                                         long long test_frames, const CancelToken& cancel,
                                         const std::function<void(double)>& progress = {});

// Whether to search the whole reference for a test (find_in_reference) that the search near the start found
// nothing sure for: one far shorter than the reference, which could sit anywhere past the offsets looked at.
bool may_be_a_sample(double fps, long long reference_frames, long long test_frames, const AlignmentOptions& options);

}  // namespace vml
