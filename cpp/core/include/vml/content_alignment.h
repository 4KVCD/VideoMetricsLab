// Content-based alignment for reference and test videos of differing lengths:
// determines whether the two match at offset 0 or a constant frame offset so
// their overlapping span can be scored with one video's lead (VmafOptions::leads).
// Drift, mismatches, and inconclusive results are reported rather than scored.
//
// Algorithm overview:
// - Searches 20 s test windows near the start and end against the reference
//   over a +/-30 s offset range.
// - Each frame is fingerprinted as 64x36 luma after applying the comparison
//   crop (handling letterboxed sources and scaled encodes).
// - Similarity uses energy-weighted normalized inner product
//   2*(a.b)/(|a|^2 + |b|^2) on both mean-subtracted frames (spatial) and
//   frame-to-frame differences (temporal): ~1 for matching pictures, ~0 for
//   unrelated ones. Temporal similarity locks the offset to the exact frame at
//   cuts and motion; spatial similarity confirms picture identity.
// - An offset is trusted only if its score clears an absolute threshold and
//   beats the best distant offset by a clear margin (avoiding false locks on
//   static shots, logos, credits, or repeating patterns).
// - Untrusted ends retry at 10%/25% (start) and 90%/75% (end). Interior
//   windows at 25%, 50%, and 75% check for mid-video drift (e.g., a drop plus
//   a later repeat). Candidate offsets are verified by checking that luma PSNR
//   at the highest-motion frame peaks against its +/-1 frame neighbors.
// - All windows stay within the common duration; non-seekable inputs are
//   decoded in a single pass for end/interior windows and once for PSNR checks.
//
// Offset convention (frame_sync.h, 0-based from each video's first frame):
//   offset = test_frame - source_frame
// Positive (+36) means the test video has 36 extra leading frames; negative
// (-48) means the test video starts 48 frames into the source. Seeking is used
// only when the file's frame numbering is verified (ffmpeg_range_seek);
// otherwise frames are decoded from the start.
#pragma once

#include "vml/alignment.h"
#include "vml/alignment_reader.h"
#include "vml/sample_place.h"
