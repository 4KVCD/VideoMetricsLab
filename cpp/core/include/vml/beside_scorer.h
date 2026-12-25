// Piggyback scorer that computes secondary metrics (CPU extractors, HDR VMAF,
// and/or Vship metrics) from frames already decoded by a primary GPU pass.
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

struct PairRequest;      // pair_pass.h
class VshipBeside;       // vship_beside.h
class StructuralBeside;  // structural_beside.h

// Bundles optional CpuScorer, HdrScorer, and VshipBeside scorers to share a
// primary pass's decoded frames (sampling every `n_subsample`-th pair).
class BesideScorer : public PairScorer {
public:
    // `shared` is the test decoder when reference and test share GPU memory for
    // zero-copy add_decoded() handoff. Throws LibvmafError or std::invalid_argument.
    BesideScorer(const GpuPlan& plan, int n_subsample, GpuFrameStream* shared = nullptr);
    // Empty scorer for attaching VshipBeside via join().
    BesideScorer();
    ~BesideScorer() override;
    BesideScorer(const BesideScorer&) = delete;
    BesideScorer& operator=(const BesideScorer&) = delete;

    // Attaches a VshipBeside scorer (its results go to VshipWork, not finish()).
    void join(std::unique_ptr<VshipBeside> vship);
    // Attaches a StructuralBeside scorer (its results go to StructuralWork, not finish()).
    void join(std::unique_ptr<StructuralBeside> structural);

    std::size_t frame_bytes() const override;
    void add(std::span<const std::uint8_t> reference, std::span<const std::uint8_t> distorted) override;
    void next_slots(int reference_slot, int distorted_slot) override;
    void add_planes(const FramePlanes& reference, const FramePlanes& distorted) override;

    // True if any attached scorer needs the next decoded pair.
    bool reads_next() const;

    // True if add_decoded() can feed this scorer directly from GPU decoders.
    bool takes_decoded() const { return !hdr_ || hdr_->takes_decoded(); }

    // True if any attached scorer consumes shared GPU decoder memory directly.
    bool takes_shared() const { return (cpu_ && cpu_->takes_shared()) || (hdr_ && hdr_->takes_decoded()); }

    // Feeds a decoded GPU pair to CpuScorer (plus `also`) and VshipBeside (no HDR VMAF).
    void add_decoded(GpuFrameStream& reference, int reference_slot, GpuFrameStream& test, int test_slot,
                     const std::function<void(Plane, Plane)>& also);
    // Runs CpuScorer/HdrScorer alongside `alongside` (concurrently on NVIDIA
    // shared decoders, sequentially otherwise), plus VshipBeside copies.
    void add_decoded_alongside(GpuFrameStream& reference, int reference_slot, GpuFrameStream& test, int test_slot,
                               const std::function<void()>& alongside);

    // Finalizes and returns CPU + HDR VMAF scores (throws LibvmafError on frame-count mismatch).
    PairScores finish() override;

    // An XPSNR side pass keeps all pictures while the primary pass samples.
    unsigned primary_step() const { return primary_step_; }
    const CpuScorer* cpu() const { return cpu_ ? &*cpu_ : nullptr; }

private:
    unsigned primary_step_ = 1;
    std::optional<CpuScorer> cpu_;
    std::unique_ptr<HdrScorer> hdr_;
    std::unique_ptr<VshipBeside> vship_;
    std::unique_ptr<StructuralBeside> structural_;
    void add_beside_gpu(GpuFrameStream& reference, int reference_slot, GpuFrameStream& test, int test_slot,
                        const std::function<void()>& alongside);
    std::unique_ptr<SideThread> side_;  // declared last so it joins before destroying scorers
};

// Instantiates `scorer` if `plan` includes secondary metrics, logging the attachment.
void start_beside(std::optional<BesideScorer>& scorer, const GpuPlan& plan, int n_subsample,
                  GpuFrameStream* shared = nullptr);

// Attaches VshipBeside to `scorer` (creating `scorer` if needed) when `pair.vship` is set.
void start_vship_beside(std::optional<BesideScorer>& scorer, const PairRequest& pair, GpuFrameStream& reference,
                        GpuFrameStream& test, bool in_memory);

// Attaches StructuralBeside to `scorer` (creating `scorer` if needed) when `pair.structural` is set.
void start_structural_beside(std::optional<BesideScorer>& scorer, const PairRequest& pair, GpuFrameStream& reference,
                             GpuFrameStream& test, bool in_memory);

// Appends finalized `beside` scores into `scores`, verifying matching frame counts.
void add_beside(PairScores& scores, std::optional<BesideScorer>& beside);

}  // namespace vml
