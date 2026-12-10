// The pass of a run with VMAF v1: its scorer (vmaf_v1_gpu.h) and VMAF v0.6.1's and
// NEG's, fed the same frames.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>

#include "vml/gpu_plan.h"
#include "vml/pair_scorer.h"
#include "vml/threads.h"
#include "vml/vmaf_cuda.h"
#include "vml/vmaf_vulkan.h"

namespace vml {

class V1Scorer;      // vmaf_v1_gpu.h
struct PairRequest;  // pair_pass.h

// Feeds the same frames to a run's GPU scorers: the Vulkan engine's or
// libvmaf's CUDA code for VMAF v0.6.1 and NEG, and V1Scorer for VMAF v1
// (the Python app's MultiScorer).
class MultiScorer : public PairScorer {
public:
    // Scores `plan`'s models (not its metrics beside): VMAF v0.6.1 and NEG
    // by its backend, the Vulkan engine on the plan's GPU or libvmaf's CUDA
    // code, with VMAF v1 then on the best GPU. `shared`, `pictures` and
    // `shared_reference` as V1Scorer's (V1ScorerOptions; `shared_reference`
    // with Vulkan only).
    MultiScorer(const GpuPlan& plan, int n_subsample, GpuFrameStream* shared = nullptr, bool pictures = false,
                GpuFrameStream* shared_reference = nullptr);
    // Two decoders without `pictures` between them: the second would be taken for `pictures`.
    MultiScorer(const GpuPlan& plan, int n_subsample, GpuFrameStream*, GpuFrameStream*) = delete;
    ~MultiScorer() override;

    std::size_t frame_bytes() const override;
    void add(std::span<const std::uint8_t> reference, std::span<const std::uint8_t> distorted) override;
    void add_planes(const FramePlanes& reference, const FramePlanes& distorted) override;

    // Whether a scorer reads the next pair's distorted frame: only on a
    // scored frame (every n_subsample-th), but libvmaf's CUDA code takes
    // every one. One not read may be given as no planes.
    bool reads_next_distorted() const;

    // Scores one more pair held by the decoders, without a copy through the
    // CPU (for scorers made with `shared`).
    void add_decoded(GpuFrameStream& reference, int reference_slot, GpuFrameStream& test, int test_slot);

    // V1Scorer::start_mixed and add_decoded_mixed for every scorer (VMAF
    // v0.6.1's and NEG's through VulkanScorer::add_shared_mixed): not with
    // libvmaf's CUDA code.
    bool start_mixed(std::string& why);
    void add_decoded_mixed(VulkanScorer::HostSide host, const FramePlanes& cpu, GpuFrameStream& gpu, int gpu_slot);

    // Whether VMAF v1's scorer reads the decoders' pictures where they are;
    // the decoders' slots are then given back through release_later.
    bool pictures() const;

    // In pictures mode, V1Scorer::release_later.
    void release_later(GpuFrameStream& stream, int slot, bool reference);

    // The frames scored, and every scorer's scores for them, VMAF v0.6.1's
    // and NEG's before VMAF v1's.
    PairScores finish() override;

private:
    // VMAF v0.6.1's and NEG's, one or neither.
    std::unique_ptr<VulkanScorer> vulkan_;
    std::unique_ptr<CudaScorer> cuda_;
    std::unique_ptr<V1Scorer> v1_;
    // A frame's luma rows: their bytes, and how many (add_decoded_mixed's
    // writes for VulkanScorer).
    std::size_t luma_row_bytes_ = 0;
    std::size_t luma_rows_ = 0;
    // Runs VMAF's copies beside VMAF v1's where two decoders copy into both
    // (shared_reference); null otherwise.
    std::unique_ptr<SideThread> side_;
};

// score_decoded (gpu_vmaf.h) for a run with VMAF v1: both videos of
// `request` decoded in this process (PairStreams) as whole frames, because
// SpEED reads the chroma; with
// NVIDIA's decoder for both, or AMD's with Vulkan, the planes stay on the
// GPU, and the software decoder's are read where it holds them. Where one
// video has such a GPU decoder and the other the software decoder, the GPU
// decoder still copies its planes on the GPU and the CPU writes only the
// other video's (the mixed route). A VVC video
// is decoded on the GPU by vvdec-vulkan as score_decoded's are, its pictures
// copied by the GPU into host memory. Throws as score_decoded does, and
// VmafV1Error.
PairScores score_decoded_v1(const PairRequest& request, const GpuPlan& plan);

}  // namespace vml
