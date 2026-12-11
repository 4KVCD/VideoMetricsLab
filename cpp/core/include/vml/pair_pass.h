// A pass that scores two videos decoded in the app (score_decoded_cpu, score_decoded_hdr, score_decoded_cuda,
// score_decoded, score_decoded_v1): what it is asked to score (PairRequest), its two decoders opened and owned in
// one place (PairStreams), and the loop that gives each pair of their pictures to its scorers (PairStreams::run,
// score_frame_pairs).
#pragma once

#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "vml/cancel.h"
#include "vml/decode_plan.h"
#include "vml/frame_range.h"
#include "vml/gpu_frames.h"
#include "vml/pair_transport.h"
#include "vml/video.h"

namespace vml {

struct VshipWork;  // vship_beside.h

// The pair a pass scores and how: the videos, their crops, the size and depth they are compared at, the frames
// (`range`, `total_frames` pairs), the decoders' libraries (the source's, then the test video's) and the tools that
// read their packets. Everything it refers to outlives the pass.
struct PairRequest {
    const VideoInfo& source;
    const VideoInfo& distorted;
    const std::optional<CropBox>& source_crop;
    const std::optional<CropBox>& distorted_crop;
    std::pair<int, int> size;
    int bit_depth = 0;
    int n_subsample = 1;
    const FrameRange& range;
    long long total_frames = 0;
    const std::string& scale_algorithm;
    const std::pair<std::string, std::string>& decoders;
    const std::string& ffmpeg;
    const std::string& ffprobe;
    bool want_vvdec = false;                 // vvdec_wanted
    std::function<void()> on_vvdec_opening;  // called before vvdec-vulkan opens, where it decodes a video
    std::function<void(long long, long long, double)> on_progress;
    const CancelToken& cancel;
    VshipWork* vship = nullptr;  // what VMAF's pass scores with Vship beside (GpuPlan::vship), if anything
};

// Throws GpuDecodeUnavailableError when one video is full range and the
// other limited (VideoInfo::full_range): the app's decoders give samples as
// they are, and FFmpeg brings the test video's to the source's range
// (ffmpeg_run.cpp's video_chains).
void require_same_range(const VideoInfo& source, const VideoInfo& distorted);

// Readies `plan` for frames compared at `bit_depth` bits: an 8-bit video is
// widened as FFmpeg converts it, full-range luma with its top bits repeated
// in the bottom ones. Throws GpuDecodeUnavailableError for a video deeper
// than the comparison.
void widen_to(DecodePlan& plan, const VideoInfo& info, int bit_depth);

// Both videos' plans, the test video's first: at `size` and `bit_depth`, the
// size and depth compared at, 10-bit samples in the low bits as FFmpeg's
// yuv420p10le has them, the luma alone or whole frames. `decoders` are the
// source's and the test video's. Throws GpuDecodeUnavailableError with the
// reason where a decoder cannot do its plan.
std::vector<DecodePlan> plan_pair(const VideoInfo& source, const VideoInfo& distorted,
                                  const std::optional<CropBox>& source_crop,
                                  const std::optional<CropBox>& distorted_crop, std::pair<int, int> size,
                                  int bit_depth, bool luma_only, const std::string& scale_algorithm,
                                  const std::pair<std::string, std::string>& decoders);

// How the slots of the pairs scored are given back: each to its decoder, by
// default, as soon as no later pair uses it; or, for VMAF v1 reading the
// pictures where they are, once the GPU has read them
// (MultiScorer::release_later).
struct SlotReleases {
    std::function<void(int)> test;       // nothing: the test video's decoder's release()
    std::function<void(int)> reference;  // nothing: the source's decoder's release()
};

// Scores two videos decoded in the app pair by pair, as the Python app's
// frame_sync.decoded_frame_pairs pairs them: frame N of the test video with
// frame N of the source, until either video ends, those `range` decodes
// (the frames before them, and each video's lead, passed over in both videos
// at once; `score`
// counts its pairs from 0 at range.decode_start). `score` is called with each
// pair's slots (the test video's, then the source's), which are given back
// (`releases`) once it returns. Progress, of `total_frames` pairs and the
// frames passed over before them, goes to `on_progress` every quarter of a
// second.
void score_frame_pairs(GpuFrameStream& test, GpuFrameStream& reference, const FrameRange& range,
                       long long total_frames, const std::function<void(int, int)>& score,
                       const std::function<void(long long, long long, double)>& on_progress,
                       const CancelToken& cancel, const SlotReleases& releases = {});

// Both videos' plans, the test video's first (plan_pair at the request's size and depth). Throws
// GpuDecodeUnavailableError where the pair's ranges differ (require_same_range), or a plan's frames (its luma planes,
// or its whole 4:2:0 frames, as it decodes) are not of that size and depth, which the memory they are written into and
// every scorer of the pass are made for.
std::vector<DecodePlan> pair_plans(const PairRequest& request, bool luma_only);

// What a pass without a choice of transports asks of the decoders: four slots each, vvdec-vulkan for a VVC video
// where `want_vvdec` and it can (vvdec_chosen), on the GPU it picks, and each decoder to hand its pictures over on
// the GPU where `hand_over`.
StreamChoice plain_streams(const std::vector<DecodePlan>& plans, bool want_vvdec, bool hand_over);

// The two decoders of a pass. Made, it has called on_vvdec_opening where vvdec-vulkan decodes a video (so that a
// crash while it opens counts as its own), sought each video's range (plan_pair_seek) and opened the test video's
// decoder, then the source's, as `choice` asks; run() starts them. A pass declares it before its scorers, so that
// they go first and give back the decoders' memory they hold. libvmaf's CUDA scorer is the one exception: its
// place is declared before, so that the decoders' threads stop before libvmaf closes, and it is made between the
// opening and run() (score_decoded_cuda).
class PairStreams {
public:
    PairStreams(const PairRequest& request, std::vector<DecodePlan> plans, const StreamChoice& choice);
    PairStreams(const PairStreams&) = delete;
    PairStreams& operator=(const PairStreams&) = delete;

    GpuFrameStream& test() { return test_; }
    GpuFrameStream& reference() { return reference_; }
    // The plans the decoders were opened with, the test video's first (sought where plan_pair_seek seeks).
    const DecodePlan& test_plan() const { return plans_[0]; }
    const DecodePlan& reference_plan() const { return plans_[1]; }

    // Starts both decoders and gives `score` each pair of slots (score_frame_pairs), progress to the request's
    // on_progress.
    void run(const std::function<void(int, int)>& score, const SlotReleases& releases = {});

private:
    const PairRequest& request_;
    std::vector<DecodePlan> plans_;
    GpuFrameStream test_;       // before the source's: it opens first and closes last
    GpuFrameStream reference_;
};

}  // namespace vml
