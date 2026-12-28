// Range-seek proof caching, precomputation, and cross-process propagation.
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "vml/cancel.h"
#include "vml/decode_plan.h"
#include "vml/frame_range.h"
#include "vml/frame_sync.h"
#include "vml/platform/paths.h"
#include "vml/range_seek.h"
#include "vml/video.h"

namespace vml {

// Extent of timestamp-grid verification required for a seek.
enum class GridReach {
    whole_file,    // required for FFmpeg trim filters; tried first for alignment reads, as it covers all their runs
    to_the_range,  // sufficient for in-app streams that pair frames sequentially after decode_start
};

// Populates `plan.seek` if `decode_start` is worthwhile, seeking is enabled
// (VML_RANGE_SEEK != 0), and the file proves a valid timestamp grid plus clean
// keyframe landing (and fresh H.274/AFGS1 film-grain SEI if scored with grain).
// Caches proofs per process. Throws Cancelled.
void plan_range_seek(DecodePlan& plan, const VideoInfo& info, long long decode_start, const std::string& ffmpeg,
                     const std::string& ffprobe, const CancelToken& cancel,
                     GridReach reach = GridReach::to_the_range);

// Returns true if range seeking is enabled and `decode_start` is worthwhile.
bool range_may_seek(long long decode_start, Rational frame_rate);

// Plans a whole-file verified RangeSeek for FFmpeg decoding (returns std::nullopt
// for app-fed videos or unproven files).
std::optional<RangeSeek> ffmpeg_range_seek(const VideoInfo& info, long long decode_start, const std::string& ffmpeg,
                                           const std::string& ffprobe, const CancelToken& cancel);

// Plans range seeks for `{test, source}` plans using lead-adjusted frame starts.
void plan_pair_seek(std::vector<DecodePlan>& plans, const VideoInfo& test, const VideoInfo& source,
                    const FrameRange& range, const std::string& ffmpeg, const std::string& ffprobe,
                    const CancelToken& cancel);

// File identity key for cached range-seek proofs.
struct RangeProofFile {
    std::filesystem::path path;
    platform::FileStamp stamp;
    std::string codec;
    Rational frame_rate;
};
// Cached timestamp-grid verification result for a file.
struct GridProof {
    RangeProofFile file;
    bool whole_file = false;
    long long proof_of = 0;
    std::optional<std::pair<long long, Rational>> grid;
};
// Cached seek-landing verification result for a file and `decode_start`.
struct LandingProof {
    RangeProofFile file;
    long long decode_start = 0;
    std::optional<std::string> refusal;
    unsigned grain = 0;
    double seconds = 0;    // seek target that landed cleanly
    long long landed = 0;  // verified landed frame index
};
// Serializable bundle of grid and landing proofs transferred to isolated children.
struct RangeProofs {
    std::vector<GridProof> grids;
    std::vector<LandingProof> landings;

    bool empty() const { return grids.empty() && landings.empty(); }
};
// Proofs are insert-only. An unchanged count means a worker has nothing new to report.
std::size_t range_proof_count();
// Exports cached proofs for `files` / imports proofs computed by the parent process.
RangeProofs range_proofs_of(const std::vector<std::filesystem::path>& files);
void note_range_proofs(const RangeProofs& proofs);

// Precomputes range-seek proofs asynchronously for a ranged job alongside
// black-bar detection so isolated passes inherit them without re-probing.
void prove_range_seeks_ahead(const VideoInfo& source, const VideoInfo& distorted, const std::vector<FrameRange>& ranges,
                             const std::string& ffmpeg, const std::string& ffprobe, const CancelToken& cancel);
// Waits for any in-flight prove_range_seeks_ahead() work on `files`. Throws Cancelled.
void wait_range_proofs_ahead(const std::vector<std::filesystem::path>& files, const CancelToken& cancel);

}  // namespace vml
