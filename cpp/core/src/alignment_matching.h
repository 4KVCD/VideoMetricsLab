// An alignment's arithmetic on fingerprints (alignment_reader.h): a window's best
// offset, which frames match, where content starts and ends, the confirming PSNR.
// Private to vml_core.
#pragma once

#include <optional>
#include <vector>

#include "vml/alignment_reader.h"

namespace vml {

// The best offset of the test frames [test_first, test_end) of `test` in
// `reference`, over offsets [offset_min, offset_max], judged by `options`.
WindowMatch match_window(const Fingerprints& test, long long test_first, long long test_end,
                         const Fingerprints& reference, long long offset_min, long long offset_max,
                         const AlignmentOptions& options);

// Each frame of `test` against the reference's at `offset` (test minus
// reference): 1 where the two pictures match (their fingerprints' spatial
// score at least AlignmentOptions::frame_match), -1 where they differ (that
// score under it, or a still or black frame against moving pictures), 0 where
// it says nothing (the reference has no frame there, both black or still, or
// too little detail to tell: AlignmentOptions::frame_detail).
std::vector<signed char> frame_states(const Fingerprints& test, const Fingerprints& reference, long long offset,
                                      const AlignmentOptions& options);

// Whether each frame of `prints` is content (AlignmentOptions::detail, motion).
std::vector<bool> content_frames(const Fingerprints& prints, const AlignmentOptions& options);
// The first frame from which content runs (half of a `run` frames content),
// and the frame after the last such; nothing where there is none.
std::optional<long long> content_start(const Fingerprints& prints, long long run, const AlignmentOptions& options);
std::optional<long long> content_end(const Fingerprints& prints, long long run, const AlignmentOptions& options);

// PSNR (dB) of the luma of the test's frames [test_first, test_first + frames)
// against the reference's at `offset`; nothing where they do not overlap. 100
// for identical pictures.
std::optional<double> luma_psnr(const Fingerprints& test, const Fingerprints& reference, long long test_first,
                                long long frames, long long offset);

}  // namespace vml
