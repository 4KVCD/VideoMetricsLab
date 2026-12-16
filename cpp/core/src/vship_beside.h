// Vship's metrics scored beside VMAF's in one pass, from the pictures its decoders made (GpuPlan::vship): each video is
// decoded once for both libraries. Private to vml_core.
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
#include "vml/perceptual.h"
#include "vml/threads.h"
#include "vship_pass_parts.h"
#include "vship_run_parts.h"
#include "vship_scorers.h"

namespace vml {

// What VMAF's pass is asked of Vship (PairRequest::vship), and Vship's answer.
struct VshipWork {
    VshipWork(const RunEnvironment& environment, const VmafOptions& options, const VshipPart& part,
              const PairRequest& pair);

    PerceptualRequest request;
    vship_parts::PassPlan plan;
    // The metrics' scores, as their own pass gives them (pass_results), and why any has none. Set as the pass ends.
    PerceptualTaskOutput output;
};

// Scores the pairs of a pass for a VshipWork. What fails here fails Vship's metrics alone (VshipWork::output), never
// the pass: the run then calculates them in a pass of their own. Made after the pass's decoders, so that it goes
// before them: it holds on to their memory, or they to its own.
class VshipBeside {
public:
    // `in_memory`: the pass has its pictures in system memory and gives them to add_planes, so that no picture is
    // downloaded twice; else every pair goes to add.
    VshipBeside(VshipWork& work, const PairRequest& pair, GpuFrameStream& source, GpuFrameStream& test,
                bool in_memory);
    VshipBeside(const VshipBeside&) = delete;
    VshipBeside& operator=(const VshipBeside&) = delete;
    ~VshipBeside();

    // Whether Vship scores the pass's next pair. Not once it failed, nor the frames VMAF alone needs: around a range,
    // or between the frames scored.
    bool takes_next() const;

    // Takes a copy of the pass's next pair, where Vship scores it, beside `alongside`, the pass's other scorers taking
    // the same pair; the slots may then be given back. At the same time where the decoders copy so (copies_at_once):
    // each copy waits for its turn on a GPU that scores, and a pair's four waits one after the other were most of the
    // pass's time. Throws `alongside`'s failure, else GpuDecodeFailedError where a decoder fails to hand its picture
    // over, as the pass's other scorers do.
    void add_alongside(int source_slot, int test_slot, const std::function<void()>& alongside);
    // The same from planes in system memory: VMAF's, whose chroma is not a 4:2:2 or 4:4:4 video's own. That comes from
    // the decoders' slots, told by next_slots before each.
    void next_slots(int source_slot, int test_slot) { next_slots_ = {source_slot, test_slot}; }
    void add_planes(const FramePlanes& source, const FramePlanes& test);

    // Ends the scoring and leaves the scores in the work's output.
    void finish();

private:
    void open(const PairRequest& pair, bool in_memory);
    // The memory its slots are copied into: the GPU's, where the video's decoder copies there (DeviceSlots) and the
    // pass has them there (not `in_memory`), else Vship's pinned memory.
    void make_slots(bool in_memory);
    // Makes a video's pinned slots known to its decoder, whose GPU then writes into them itself; and takes that back,
    // before the memory goes and the decoder closes.
    void pin_slots(std::size_t side);
    void unpin_slots();
    void fail(const std::string& why);
    void add(int source_slot, int test_slot);
    void take_scores();
    // Copies one video's picture into a slot, returning once it is there.
    void copy(std::size_t side, int picture, int slot);
    int free_slot();
    // Moves on to the next pair: the slot to copy it into, none where it is not scored.
    std::optional<int> slot_for_next();
    std::uint8_t* pinned(std::size_t side, int slot) const;
    // Writes the video's own U and V of the decoder's `picture` into a slot in pinned memory.
    void download_own_chroma(std::size_t side, int picture, int slot);
    // Writes the planes of the decoder's `picture` that VMAF's pass has in system memory into such a slot.
    void pack(std::size_t side, int picture, const FramePlanes& planes, int slot);

    VshipWork& work_;
    const CancelToken& cancel_;
    std::array<GpuFrameStream*, 2> decoders_;  // the source's, then the test video's
    const VshipLibrary& library_;
    std::array<vship_parts::VideoPlan, 2> videos_;
    PackedFrame layout_;  // VMAF's frames: a 4:2:0 video's in pinned memory too
    std::array<bool, 2> own_chroma_{};  // whether the video is 4:2:2 or 4:4:4, scored with its own chroma
    std::array<int, 2> next_slots_{};
    vship_parts::PassFrames frames_;
    long long next_frame_;   // the pass's next pair's, in the source
    long long pairs_ = 0;    // those given to the scorers
    Channel<int> free_;      // the slots no metric reads; both videos' have the same numbers
    std::array<std::unique_ptr<vship_parts::DeviceSlots>, 2> device_;
    std::array<std::vector<std::unique_ptr<vship_parts::PinnedBuffer>>, 2> pinned_;
    std::array<std::vector<void*>, 2> known_;  // those of pinned_ that the video's decoder knows (pin_slots)
    std::optional<vship_parts::VshipScorers> scorers_;  // its lanes read the slots; none once it failed
    const bool at_once_;                                // copies_at_once
    // add_alongside's copies, and the test video's among them; last, as their jobs use all the rest
    SideThread beside_pass_, beside_source_;
};

}  // namespace vml
