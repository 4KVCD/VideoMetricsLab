// What a pass scores beside its own metrics, from the frames decoded for them
// (GpuPlan::beside).
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>

#include "vml/gpu_plan.h"
#include "vml/libvmaf_cpu.h"
#include "vml/pair_scorer.h"
#include "vml/threads.h"
#include "vml/vmaf_hdr.h"

namespace vml {

// HDR VMAF's scorer for a plan that scores it (GpuPlan::hdr_model_file,
// hdr_colours, hdr_threads, hdr_gpu), with HdrScorer's `shared`. Throws as
// HdrScorer does.
std::unique_ptr<HdrScorer> make_hdr_scorer(const GpuPlan& plan, int n_subsample, GpuFrameStream* shared = nullptr);

// What a pass scores beside its own metrics, from the same frames
// (GpuPlan::beside): PSNR, SSIM, XPSNR, PSNR YUV and SSIM YUV with libvmaf's
// CPU extractors (CpuScorer), HDR VMAF (HdrScorer), or both. Each scores every
// `n_subsample`th pair, as the pass's own scorers do.
class BesideScorer : public PairScorer {
public:
    // `shared` is HDR VMAF's (HdrScorer), `chroma_from_decoders` VMAF YUV's
    // (CpuScorer's, for a pass that gives every pair to add_decoded). Throws
    // LibvmafError, and std::invalid_argument for a size HDR VMAF's model
    // refuses.
    BesideScorer(const GpuPlan& plan, int n_subsample, GpuFrameStream* shared = nullptr,
                 std::optional<ChromaFromDecoders> chroma_from_decoders = std::nullopt);
    ~BesideScorer() override;
    BesideScorer(const BesideScorer&) = delete;
    BesideScorer& operator=(const BesideScorer&) = delete;

    std::size_t frame_bytes() const override;
    void add(std::span<const std::uint8_t> reference, std::span<const std::uint8_t> distorted) override;
    void add_planes(const FramePlanes& reference, const FramePlanes& distorted) override;

    // Whether it scores HDR VMAF, which reads whole pictures (its colour
    // conversion takes the chroma).
    bool reads_whole_frames() const { return hdr_ != nullptr; }

    // Whether add_decoded may be given the pairs: no HDR VMAF, or one that
    // takes them from the decoders on the GPU (HdrScorer::takes_decoded). A
    // pass otherwise gives them in system memory (HostPairs, or FFmpeg's
    // pipes).
    bool takes_decoded() const { return !hdr_ || hdr_->takes_decoded(); }

    // CpuScorer::add_decoded and HdrScorer::add_decoded.
    void add_decoded(GpuFrameStream& reference, int reference_slot, GpuFrameStream& test, int test_slot);
    // The same with CpuScorer's `also`, for a scorer without HDR VMAF
    // (std::logic_error otherwise).
    void add_decoded(GpuFrameStream& reference, int reference_slot, GpuFrameStream& test, int test_slot,
                     const std::function<void(Plane, Plane)>& also);
    // add_decoded beside `alongside`, the pass's GPU scorers taking the same
    // pair: from NVIDIA's decoders at the same time, on a thread of its own,
    // else one after the other. Returns once both are done; throws
    // `alongside`'s failure, else add_decoded's.
    void add_decoded_alongside(GpuFrameStream& reference, int reference_slot, GpuFrameStream& test, int test_slot,
                               const std::function<void()>& alongside);

    // The CPU extractors' scores, then HDR VMAF's. Throws LibvmafError when
    // the two were not scored for the same frames.
    PairScores finish() override;

    // Its CPU metrics' scorer, where it has one (what start_beside reports).
    const CpuScorer* cpu() const { return cpu_ ? &*cpu_ : nullptr; }

private:
    CpuScorer& cpu_alone();

    std::optional<CpuScorer> cpu_;
    std::unique_ptr<HdrScorer> hdr_;
    std::unique_ptr<SideThread> side_;  // add_decoded_alongside's, made at its first; last, as its jobs use the scorers
};

// The scorer of a plan's metrics beside its own (GpuPlan::beside), made in
// `scorer` where the plan has any (and logged, with the pass it joins), with
// BesideScorer's `shared` and `chroma_from_decoders`. Throws as BesideScorer
// does.
void start_beside(std::optional<BesideScorer>& scorer, const GpuPlan& plan, int n_subsample,
                  GpuFrameStream* shared = nullptr, std::optional<ChromaFromDecoders> chroma_from_decoders = std::nullopt);

// The pass's `scores` with those of the metrics scored beside them (if any)
// added after theirs. Throws LibvmafError when the two were not scored for
// the same frames.
void add_beside(PairScores& scores, std::optional<BesideScorer>& beside);

}  // namespace vml
