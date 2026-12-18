// Fingerprint correlation, content detection, per-frame state classification,
// and confirming luma PSNR for content alignment. Private to vml_core.
#pragma once

#include <optional>
#include <vector>

#include "vml/alignment_reader.h"

namespace vml {

// Finds the best offset in [offset_min, offset_max] for test frames
// [test_first, test_end) against `reference`.
WindowMatch match_window(const Fingerprints& test, long long test_first, long long test_end,
                         const Fingerprints& reference, long long offset_min, long long offset_max,
                         const AlignmentOptions& options);

// Classifies each frame of `test` against `reference` at `offset` (test - ref):
//  1 = spatial correlation >= frame_match,
// -1 = mismatch (or static/black vs moving content),
//  0 = inconclusive (no overlap, both static/black, or detail < frame_detail).
std::vector<signed char> frame_states(const Fingerprints& test, const Fingerprints& reference, long long offset,
                                      const AlignmentOptions& options);

// True per frame where spatial detail and temporal motion meet `options` thresholds.
std::vector<bool> content_frames(const Fingerprints& prints, const AlignmentOptions& options);
// First content frame (where >= half of a `run`-frame window has content) and
// one-past-last content frame; nullopt if none.
std::optional<long long> content_start(const Fingerprints& prints, long long run, const AlignmentOptions& options);
std::optional<long long> content_end(const Fingerprints& prints, long long run, const AlignmentOptions& options);

// Mean luma PSNR (dB, 100 for identical) over `frames` starting at `test_first`
// against `reference` at `offset`, or nullopt if there is no overlap.
std::optional<double> luma_psnr(const Fingerprints& test, const Fingerprints& reference, long long test_first,
                                long long frames, long long offset);

}  // namespace vml
