// The alignment of two videos whose frames a reader gives (content_alignment.h):
// apart from FFmpeg, so that the tests can give it frames of their own. Private to
// vml_core.
#pragma once

#include <functional>
#include <string>

#include "vml/alignment_reader.h"
#include "vml/cancel.h"

namespace vml {

// A spans reader reading each run with `read`, one after another (`cancel` is read's own).
FingerprintSpansReader read_each(FingerprintReader read);

// The alignment of two videos of `fps` and about `reference_frames` and
// `test_frames` frames, read by `read`. `say` is told what it does (a line at
// a time), `progress` how far it is (0 to 1, never back). Throws Cancelled.
//
// `center`: the offsets looked at are center - max_offset to center + max_offset (test minus reference): 0 for a
// test that starts with the reference, -N for one that starts at the reference's frame N (a sample cut from
// it, where it was cut is known roughly, or found by find_in_reference).
Alignment align_with(const FingerprintSpansReader& read, double fps, long long reference_frames, long long test_frames,
                     int confirm_width, int confirm_height, const AlignmentOptions& options, const CancelToken& cancel,
                     const std::function<void(const std::string&)>& say = {},
                     const std::function<void(double)>& progress = {}, long long center = 0);

}  // namespace vml
