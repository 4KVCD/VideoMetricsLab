// Combined GPU scoring pass feeding the same frames to VMAF v1 (vmaf_v1_gpu.h)
// and VMAF v0.6.1 / NEG (Vulkan or CUDA).
#pragma once

#include <array>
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

// Fans out each frame pair to VMAF v0.6.1/NEG (VulkanScorer or CudaScorer)
// and V1Scorer in a single pass.
class MultiScorer : public PairScorer {
public:
    // Constructs scorers for `plan`'s VMAF models (excluding beside metrics).
    // `shared`, `pictures`, and `shared_reference` match V1ScorerOptions
    // (`shared_reference` requires Vulkan).
    MultiScorer(const GpuPlan& plan, int n_subsample, GpuFrameStream* shared = nullptr, bool pictures = false,
                GpuFrameStream* shared_reference = nullptr);
    // Deleted to prevent accidentally passing a GpuFrameStream* as `bool pictures`.
    MultiScorer(const GpuPlan& plan, int n_subsample, GpuFrameStream*, GpuFrameStream*) = delete;
    ~MultiScorer() override;

    std::size_t frame_bytes() const override;
    void add(std::span<const std::uint8_t> reference, std::span<const std::uint8_t> distorted) override;
    void add_planes(const FramePlanes& reference, const FramePlanes& distorted) override;

    // True if any active scorer needs the next distorted frame (always true for
    // CUDA; every n_subsample-th frame for Vulkan/V1).
    bool reads_next_distorted() const;

    // Submits a decoded pair from shared GPU decoders without host copies.
    void add_decoded(GpuFrameStream& reference, int reference_slot, GpuFrameStream& test, int test_slot);

    // Mixed GPU+CPU decoding across all scorers (Vulkan only; unsupported with CUDA).
    bool start_mixed(std::string& why);
    void add_decoded_mixed(VulkanScorer::HostSide host, const FramePlanes& cpu, GpuFrameStream& gpu, int gpu_slot);

    // True if V1Scorer is reading decoder textures directly (requires release_later()).
    bool pictures() const;

    // Delegates slot release to V1Scorer::release_later() in pictures mode.
    void release_later(GpuFrameStream& stream, int slot, bool reference);

    // Flushes all scorers and merges results (VMAF v0.6.1/NEG before VMAF v1).
    PairScores finish() override;

private:
    // All three in scoring order, null where not used.
    std::array<PairScorer*, 3> scorers() const;

    // At most one of vulkan_ or cuda_ is active for VMAF v0.6.1/NEG.
    std::unique_ptr<VulkanScorer> vulkan_;
    std::unique_ptr<CudaScorer> cuda_;
    std::unique_ptr<V1Scorer> v1_;
    // Luma geometry for add_decoded_mixed() writes into VulkanScorer.
    std::size_t luma_row_bytes_ = 0;
    std::size_t luma_rows_ = 0;
    // Overlaps VMAF and VMAF v1 GPU copies when `shared_reference` is set.
    std::unique_ptr<SideThread> side_;
};

// Runs an in-process decoded VMAF v1 pass (PairStreams with full chroma for
// SpEED), using shared GPU memory, mixed GPU+CPU, or host frames as available.
// Throws the same errors as score_decoded() plus VmafV1Error.
PairScores score_decoded_v1(const PairRequest& request, const GpuPlan& plan);

}  // namespace vml
