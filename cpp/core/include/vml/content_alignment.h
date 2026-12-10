// Lining up a reference and a test video whose lengths differ, by their
// content (KI-28): whether the two show the same pictures at the same frame
// numbers from their start, or from a constant offset, so that the length they
// have in common can be scored as a range of frames, the offset passed over as
// one video's lead (VmafOptions::source_lead_frames, test_lead_frames). Other
// outcomes (a drift, no match, not sure) are found and said, not scored.
//
// A short window of the test video (20 s) near its start, and another near its
// end, is looked for in the reference over a generous range of offsets (30 s
// either way). Each frame is reduced to a fingerprint: its luma, cropped as
// the pair is compared (so a letterboxed reference meets an encode cut to its
// picture) and scaled to 64x36 (so a 4K reference meets a 1080p encode). Two
// frames' likeness is 2 a.b / (|a|^2 + |b|^2) of their fingerprints less their
// means (the picture: "spatial") and of their differences from the frame
// before (the motion: "temporal"), summed over the window weighted by
// energy: 1 for the same pictures, about 0 for unrelated ones. The temporal
// part is sharp to the frame where there is motion and a cut; the spatial
// part says whether the pictures are the same at all.
//
// An offset is trusted where its score is good in absolute terms and clearly
// ahead of the best offset more than a few frames away (a static shot, a
// logo, credits or a repeating pattern score alike at many offsets). An end
// that is not trusted (black, logos, credits, or nothing found) tries further
// windows placed by a share of the running time (10 % then 25 % for the
// start, 90 % then 75 % for the end), even when neither end found anything.
// Both ends in step is not enough (a frame dropped and another repeated later
// leave them so): windows at 25, 50 and 75 % of the shorter length must not
// be trusted at another offset. The offsets found are confirmed by PSNR of
// the luma at that offset, taken where the window moves most, which must be a
// peak against its two neighbours. All windows lie in the length both videos
// have; a video read from its start for want of a seek is decoded once for
// its end and middle windows, and once for the PSNR checks' frames.
//
// Offsets count frames as the runs do (frame_sync.h: from each video's first
// frame): test frame number minus reference frame number of one picture. A
// test with 36 frames more at its start has offset +36; a test cut 48 frames
// into the reference's start has offset -48. A window read from partway into
// a video is numbered as a run numbers it: from a seek only where the file
// proves its pictures' numbers (ffmpeg_range_seek, range_seek.h), otherwise
// decoded from the video's start, never guessed from a seek's timestamps.
#pragma once

#include "vml/alignment.h"
#include "vml/alignment_reader.h"
#include "vml/sample_place.h"
