// Content alignment engine driven by an abstract fingerprint reader
// (decoupled from FFmpeg for unit testing). Private to vml_core.
#pragma once

#include <functional>
#include <string>

#include "vml/alignment_reader.h"
#include "vml/cancel.h"

namespace vml {

// Adapts a single-span FingerprintReader into a multi-span FingerprintSpansReader.
FingerprintSpansReader read_each(FingerprintReader read);

// Aligns two videos of `fps` and estimated `reference_frames` / `test_frames`
// using `read`. Searches offsets [center - max_offset, center + max_offset]
// (test minus reference; 0 for normal pairs, -N for a sample starting near
// reference frame N). `say` receives log lines; `progress` reports 0..1. Throws Cancelled.
Alignment align_with(const FingerprintSpansReader& read, double fps, long long reference_frames, long long test_frames,
                     int confirm_width, int confirm_height, const AlignmentOptions& options, const CancelToken& cancel,
                     const std::function<void(const std::string&)>& say = {},
                     const std::function<void(double)>& progress = {}, long long center = 0);

}  // namespace vml
