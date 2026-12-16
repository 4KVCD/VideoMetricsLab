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

struct PairRequest;  // pair_pass.h
class VshipBeside;   // vship_beside.h

// What a pass scores beside its own metrics, from the same frames: PSNR, SSIM,
// XPSNR, PSNR YUV and SSIM YUV with libvmaf's CPU extractors (CpuScorer), HDR
// VMAF (HdrScorer; both GpuPlan::beside), and Vship's metrics (VshipBeside;
// GpuPlan::vship), or some of them. Each scores every `n_subsample`th pair, as
// the pass's own scorers do.
class BesideScorer : public PairScorer {
public:
    // `shared`: the test video's decoder, where it shares its GPU memory with
    // the source's, for a pass that gives every pair to add_decoded. HDR
    // VMAF's GPU takes the decoders' pictures there (HdrScorer), or without
    // HDR VMAF the CPU scorer's metrics on the GPU do (CpuScorer). Throws
    // LibvmafError, and std::invalid_argument for a size HDR VMAF's model
    // refuses.
    BesideScorer(const GpuPlan& plan, int n_subsample, GpuFrameStream* shared = nullptr);
    // One with nothing yet, for join.
    BesideScorer();
    ~BesideScorer() override;
    BesideScorer(const BesideScorer&) = delete;
    BesideScorer& operator=(const BesideScorer&) = delete;

    // Has Vship's metrics scored beside too. Their scores go to the run (VshipWork), not into finish's.
    void join(std::unique_ptr<VshipBeside> vship);

    std::size_t frame_bytes() const override;
    void add(std::span<const std::uint8_t> reference, std::span<const std::uint8_t> distorted) override;
    void next_slots(int reference_slot, int distorted_slot) override;
    void add_planes(const FramePlanes& reference, const FramePlanes& distorted) override;

    // Whether something beside reads the next pair's pictures: the CPU's
    // metrics and HDR VMAF each one, Vship those of the frames it scores.
    bool reads_next() const;

    // Whether add_decoded may be given the pairs: no HDR VMAF, or one that
    // takes them from the decoders on the GPU (HdrScorer::takes_decoded). A
    // pass otherwise gives them in system memory (HostPairs, or FFmpeg's
    // pipes).
    bool takes_decoded() const { return !hdr_ || hdr_->takes_decoded(); }

    // Whether a scorer of its takes the pairs from the decoders' memory on the
    // GPU (`shared`): they are then given only to add_decoded. A pass that
    // gives them in system memory after all makes it again without `shared`.
    bool takes_shared() const { return (cpu_ && cpu_->takes_shared()) || (hdr_ && hdr_->takes_decoded()); }

    // CpuScorer::add_decoded with its `also`, and Vship's copies of the
    // pair, for a scorer without HDR VMAF (std::logic_error otherwise).
    void add_decoded(GpuFrameStream& reference, int reference_slot, GpuFrameStream& test, int test_slot,
                     const std::function<void(Plane, Plane)>& also);
    // CpuScorer::add_decoded and HdrScorer::add_decoded beside `alongside`,
    // the pass's GPU scorers taking the same pair: from NVIDIA's decoders at
    // the same time, each on a thread of its own, else one after the other;
    // and Vship's copies of it (VshipBeside::add_alongside). Returns once
    // all are done; throws `alongside`'s failure, else theirs.
    void add_decoded_alongside(GpuFrameStream& reference, int reference_slot, GpuFrameStream& test, int test_slot,
                               const std::function<void()>& alongside);

    // The CPU extractors' scores, then HDR VMAF's; none for Vship's alone.
    // Throws LibvmafError when the two were not scored for the same frames.
    PairScores finish() override;

    // Its CPU metrics' scorer, where it has one (what start_beside reports).
    const CpuScorer* cpu() const { return cpu_ ? &*cpu_ : nullptr; }

private:
    std::optional<CpuScorer> cpu_;
    std::unique_ptr<HdrScorer> hdr_;
    std::unique_ptr<VshipBeside> vship_;
    // add_decoded_alongside without Vship's.
    void add_beside_gpu(GpuFrameStream& reference, int reference_slot, GpuFrameStream& test, int test_slot,
                        const std::function<void()>& alongside);
    std::unique_ptr<SideThread> side_;  // add_beside_gpu's, made at its first; last, as its jobs use the scorers
};

// The scorer of a plan's metrics beside its own (GpuPlan::beside), made in
// `scorer` where the plan has any (and logged, with the pass it joins), with
// BesideScorer's `shared`. Throws as BesideScorer does.
void start_beside(std::optional<BesideScorer>& scorer, const GpuPlan& plan, int n_subsample,
                  GpuFrameStream* shared = nullptr);

// Has the metrics `pair` asks of Vship (PairRequest::vship), where it does, scored beside too, once the pass's other
// scorers are made: in `scorer`, made where there is none. `in_memory`: from the planes add_planes is given, else
// from the decoders (VshipBeside).
void start_vship_beside(std::optional<BesideScorer>& scorer, const PairRequest& pair, GpuFrameStream& reference,
                        GpuFrameStream& test, bool in_memory);

// The pass's `scores` with those of the metrics scored beside them (if any)
// added after theirs. Throws LibvmafError when the two were not scored for
// the same frames.
void add_beside(PairScores& scores, std::optional<BesideScorer>& beside);

}  // namespace vml
