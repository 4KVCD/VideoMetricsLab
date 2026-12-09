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
#include "vml/frame_range.h"
#include "vml/gpu_frames.h"
#include "vml/pair_transport.h"
#include "vml/video.h"

namespace vml {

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
};

// Both videos' plans, the test video's first (require_same_range, then plan_pair at the request's size and depth).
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
    const std::vector<DecodePlan>& plans() const { return plans_; }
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
