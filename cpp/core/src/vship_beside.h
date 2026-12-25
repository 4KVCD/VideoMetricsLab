// Runs Vship metrics alongside VMAF in a single pass sharing decoded frames (GpuPlan::vship).
// Private to vml_core.
#pragma once

#include <array>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "vml/gpu_frames.h"
#include "vml/gpu_plan.h"
#include "vml/pair_pass.h"
#include "vml/pair_scorer.h"
#include "vml/direct_metrics.h"
#include "vml/side_scorer.h"
#include "vml/threads.h"
#include "vship_pass_parts.h"
#include "vship_run_parts.h"
#include "vship_scorers.h"

namespace vml {

// Inputs and output for Vship metrics piggybacking on a VMAF pass (PairRequest::vship).
struct VshipWork {
    VshipWork(const RunEnvironment& environment, const VmafOptions& options, const VshipPart& part,
              const PairRequest& pair);

    DirectMetricRequest request;
    vship_parts::PassPlan plan;
    // Populated when the pass finishes with per-metric results and any failure reasons.
    DirectTaskOutput output;
};

// Scores decoded frame pairs for a VshipWork alongside VMAF. Failures are isolated to
// VshipWork::output so VMAF finishes and failed Vship metrics retry in their own pass.
// Must be constructed after (and destroyed before) the decoders whose memory it shares.
class VshipBeside : public SideScorer {
public:
    // `in_memory`: true when the host pass already has frames in RAM and calls add_planes(),
    // avoiding a second download; false when GPU decoder slots go to add_alongside().
    VshipBeside(VshipWork& work, const PairRequest& pair, GpuFrameStream& source, GpuFrameStream& test,
                bool in_memory);
    VshipBeside(const VshipBeside&) = delete;
    VshipBeside& operator=(const VshipBeside&) = delete;
    ~VshipBeside() override;

    // Returns true if Vship should score the next pair (false if failed or outside Vship's range/step).
    bool takes_next() const override;

    // Copies the next pair for Vship concurrently with `alongside` (when copies_at_once allows)
    // so GPU copy waits overlap. Rethrows `alongside` errors or decoder handover failures.
    void add_alongside(int source_slot, int test_slot, const std::function<void()>& alongside) override;
    // Supplies decoder slot indices before add_planes() so 4:2:2/4:4:4 videos can download native chroma.
    void next_slots(int source_slot, int test_slot) override { next_slots_ = {source_slot, test_slot}; }
    void add_planes(const FramePlanes& source, const FramePlanes& test) override;

    // Stops scorer lanes and writes results/failures into `work_.output`.
    void finish() override;

private:
    void open(const PairRequest& pair, bool in_memory);
    // Allocates GPU DeviceSlots when handover is active (`!in_memory`), otherwise Vship pinned host buffers.
    void make_slots(bool in_memory);
    // Pins/unpins Vship host buffers with the decoder for direct GPU downloads (unpinned before close).
    void pin_slots(std::size_t side);
    void unpin_slots();
    void fail(const std::string& why);
    void add(int source_slot, int test_slot);
    void take_scores();
    // Copies or downloads one side's decoded frame into ring slot `slot`.
    void copy(std::size_t side, int picture, int slot);
    int free_slot();
    // Advances frame counter and returns a free slot if this pair is scored, else nullopt.
    std::optional<int> slot_for_next();
    std::uint8_t* pinned(std::size_t side, int slot) const;
    // Downloads native 4:2:2/4:4:4 U and V planes from the decoder into pinned slot `slot`.
    void download_own_chroma(std::size_t side, int picture, int slot);
    // Packs host planes from the VMAF pass into pinned slot `slot` (plus native chroma if needed).
    void pack(std::size_t side, int picture, const FramePlanes& planes, int slot);

    VshipWork& work_;
    const CancelToken& cancel_;
    std::array<GpuFrameStream*, 2> decoders_;  // [0] source, [1] test
    const VshipLibrary& library_;
    std::array<vship_parts::VideoPlan, 2> videos_;
    PackedFrame layout_;                // VMAF 4:2:0 host frame layout
    std::array<bool, 2> own_chroma_{};  // True for 4:2:2/4:4:4 videos scored with native chroma
    std::array<int, 2> next_slots_{};
    vship_parts::PassFrames frames_;
    long long next_frame_;   // Next source frame index arriving from the pass
    long long pairs_ = 0;    // Total pairs submitted to Vship scorers
    Channel<int> free_;      // Available ring slot indices (shared by both sides)
    std::array<std::unique_ptr<vship_parts::DeviceSlots>, 2> device_;
    std::array<std::vector<std::unique_ptr<vship_parts::PinnedBuffer>>, 2> pinned_;
    std::array<std::vector<void*>, 2> known_;           // Pinned buffers registered with each decoder
    std::optional<vship_parts::VshipScorers> scorers_;  // Empty once failed
    const bool at_once_;                                // Whether copies overlap (copies_at_once)
    // Side threads for overlapping copies; declared last so they join before members destroy.
    SideThread beside_pass_, beside_source_;
};

}  // namespace vml
