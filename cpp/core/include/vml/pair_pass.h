// Shared scaffolding for in-app decoded scoring passes (CPU, HDR, CUDA, Vulkan,
// and VMAF v1): PairRequest parameters, dual-stream ownership (PairStreams),
// and the frame-pairing loop (score_frame_pairs).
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

struct VshipWork;       // vship_beside.h
struct StructuralWork;  // structural_beside.h
class BesideScorer;     // beside_scorer.h
class PairScorer;       // pair_scorer.h

// Non-owning input bundle for an in-app decoded scoring pass (all referenced
// objects must outlive the pass).
struct PairRequest {
    const PassRoster& roster;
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
    bool want_vvdec = false;                 // vvdec_wanted()
    std::function<void()> on_vvdec_opening;  // invoked before vvdec-vulkan opens
    std::function<void(long long, long long)> on_progress;
    const CancelToken& cancel;
    VshipWork* vship = nullptr;            // optional VshipBeside state sharing this pass
    std::vector<StructuralWork*> structural{};  // the state of each StructuralBeside sharing this pass
};

// Throws GpuDecodeUnavailableError if source and distorted have mismatched
// full/limited color ranges (in-app decoders do not convert range).
void require_same_range(const VideoInfo& source, const VideoInfo& distorted);

// Configures 8-to-10-bit sample widening on `plan` (bit-repeating for full-range
// luma to match FFmpeg). Throws GpuDecodeUnavailableError if input > bit_depth.
void widen_to(DecodePlan& plan, const VideoInfo& info, int bit_depth);

// Makes `plan`, of an 8- or 10-bit video decoded at 10 bits, one for a 12-bit comparison
// (DecodePlan::raised_to_12). Throws GpuDecodeUnavailableError where FFmpeg's conversion
// differs: a scaled or full-range video, or one whose 4:2:2 or 4:4:4 color is scored.
void raise_to_12(DecodePlan& plan, const VideoInfo& info);

// Builds the DecodePlan of one video of a comparison at `size` and `bit_depth` by `decoder`, without asking the
// decoder. Throws GpuDecodeUnavailableError where FFmpeg must decode or convert the video.
DecodePlan plan_at_depth(const VideoInfo& info, const std::optional<CropBox>& crop, std::pair<int, int> size,
                         int bit_depth, bool luma_only, const std::string& scale_algorithm, std::string_view decoder);

// Builds DecodePlans for {distorted, source} at `size` and `bit_depth` (low-bit
// aligned 10-bit). Throws GpuDecodeUnavailableError if a decoder refuses its plan.
std::vector<DecodePlan> plan_pair(const VideoInfo& source, const VideoInfo& distorted,
                                  const std::optional<CropBox>& source_crop,
                                  const std::optional<CropBox>& distorted_crop, std::pair<int, int> size,
                                  int bit_depth, bool luma_only, const std::string& scale_algorithm,
                                  const std::pair<std::string, std::string>& decoders);

// Optional custom slot-release callbacks (defaults to GpuFrameStream::release();
// overridden by deferred GPU release in VMAF v1 texture mode).
struct SlotReleases {
    std::function<void(int)> test;       // empty = test.release()
    std::function<void(int)> reference;  // empty = reference.release()
};

// Pairs decoded frames from `test` and `reference` over `range` (skipping leads
// and pre-range frames in parallel), invoking `score(test_slot, ref_slot)` and
// releasing slots via `releases`. Reports progress every 250 ms.
void score_frame_pairs(GpuFrameStream& test, GpuFrameStream& reference, const FrameRange& range,
                       long long total_frames, const std::function<void(int, int)>& score,
                       const std::function<void(long long, long long)>& on_progress,
                       const CancelToken& cancel, const SlotReleases& releases = {});

// Builds and validates {distorted, source} DecodePlans for `request` (checking
// matching range and exact output size/bit depth). Throws GpuDecodeUnavailableError.
std::vector<DecodePlan> pair_plans(const PairRequest& request, bool luma_only);

// Derives PassRequirements from `request` and `plan` so decode layout and transport agree.
PassRequirements pass_requirements(const PairRequest& request, const GpuPlan& plan);

// Builds a simple 4-slot StreamChoice for passes without transport selection.
StreamChoice plain_streams(const std::vector<DecodePlan>& plans, bool want_vvdec, bool hand_over);

// Owns both GpuFrameStreams for a pass (opening test before source, planning
// range seeks, and notifying on_vvdec_opening). Declare before scorers so
// scorers release imported decoder memory first (exception: CUDA scorer).
class PairStreams {
public:
    PairStreams(const PairRequest& request, std::vector<DecodePlan> plans, const StreamChoice& choice);
    PairStreams(const PairStreams&) = delete;
    PairStreams& operator=(const PairStreams&) = delete;

    GpuFrameStream& test() { return test_; }
    GpuFrameStream& reference() { return reference_; }
    // Active DecodePlans (index 0 = test, index 1 = reference, with range seeks applied).
    const DecodePlan& test_plan() const { return plans_[0]; }
    const DecodePlan& reference_plan() const { return plans_[1]; }

    // Starts both decoders and runs score_frame_pairs() with `request_.on_progress`.
    void run(const std::function<void(int, int)>& score, const SlotReleases& releases = {});

private:
    const PairRequest& request_;
    std::vector<DecodePlan> plans_;
    GpuFrameStream test_;       // opened before reference_, destroyed after it
    GpuFrameStream reference_;
};

// Runs a shared decode pass: owns HostPairs when `in_memory` (destroying and unpinning
// before callers' scorers/streams close), otherwise dispatches GPU slots to `score_gpu`
// overlapped with any attached `beside` scorers.
void run_shared_pass(PairStreams& streams, PairScorer& primary, std::optional<BesideScorer>& beside, bool in_memory,
                     const std::function<void(int, int)>& score_gpu, const SlotReleases& releases = {},
                     const std::function<bool()>& primary_reads_next = {});

}  // namespace vml
