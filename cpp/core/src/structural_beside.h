// Runs structural metrics (3-SSIM, HDR PSNR/SSIM/MS-SSIM) alongside VMAF or Vulkan engine
// metrics in a single decode pass (GpuPlan::structural). Private to vml_core.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "vml/direct_builtin.h"
#include "vml/gpu_frames.h"
#include "vml/gpu_plan.h"
#include "vml/joining_thread.h"
#include "vml/pair_pass.h"
#include "vml/direct_metrics.h"
#include "vml/side_scorer.h"
#include "vml/structural.h"
#include "vml/structural_gpu.h"
#include "vml/threads.h"

namespace vml {

// Inputs and output for structural metrics piggybacking on a shared decode pass (PairRequest::structural).
struct StructuralWork {
    std::vector<std::string> keys;
    bool on_gpu = false;
    int asked_threads = 0;  // CPU threads (0 = automatic)
    DirectTaskOutput output;

    bool luma_only() const { return keys.size() == 1 && keys.front() == "3ssim"; }
};

// Scores decoded frame pairs for a StructuralWork alongside a primary pass. Failures are isolated
// to StructuralWork::output so the primary pass finishes and failed metrics retry in their own pass.
// Must be constructed after (and destroyed before) the decoders whose memory it reads.
class StructuralBeside : public SideScorer {
public:
    StructuralBeside(StructuralWork& work, const PairRequest& pair, GpuFrameStream& source, GpuFrameStream& test,
                     bool in_memory);
    StructuralBeside(const StructuralBeside&) = delete;
    StructuralBeside& operator=(const StructuralBeside&) = delete;
    ~StructuralBeside() override;

    bool takes_next() const override { return active_; }
    bool active() const { return active_; }
    bool luma_only() const { return config_.luma_only(); }

    void add_decoded(int source_slot, int test_slot) override;
    void add_planes(const FramePlanes& source, const FramePlanes& test) override;
    void finish() override;

private:
    struct CpuSlot {
        std::vector<std::uint8_t> a;
        std::vector<std::uint8_t> b;
        bool pinned_a = false;
        bool pinned_b = false;
    };
    struct CpuJob {
        long long index = 0;
        int slot = 0;
    };

    void open(const PairRequest& pair, GpuFrameStream& source, GpuFrameStream& test, bool in_memory);
    void fail(const std::string& why);
    void record_score(long long index, const StructuralScores& scores);
    void stop_workers();
    void worker_loop();
    // The next pair, if it is one to score: `push` gives it to the GPU, or `fill` copies it into a CPU worker's slot.
    template <typename Push, typename Fill>
    void add_pair(const Push& push, const Fill& fill);
    // The source's (0) or test video's (1) picture in `planes`, as the kernels take it.
    StructuralYuv picture_of(std::size_t side, const FramePlanes& planes) const;

    StructuralWork& work_;
    GpuFrameStream* source_ = nullptr;
    GpuFrameStream* test_ = nullptr;
    int width_ = 0;
    int height_ = 0;
    int bit_depth_ = 8;
    int step_ = 1;
    double fps_ = 24.0;
    FrameRange range_{};
    bool active_ = false;
    bool finished_ = false;
    StructuralOptions config_{};
    std::array<StructuralYuv, 2> pictures_{};  // of the source and the test video, without their planes
    PackedFrame packed_;                       // how a picture lies in a CpuSlot
    std::size_t frame_bytes_ = 0;
    long long seen_ = 0;
    long long scored_ = 0;
    long long gpu_completed_ = 0;

    std::unique_ptr<StructuralGpu> gpu_;

    // Bounded CPU worker pool (used when !work_.on_gpu).
    std::vector<CpuSlot> slots_;
    Channel<int> free_slots_;
    Channel<CpuJob> jobs_;
    std::vector<JoiningThread> workers_;
    std::mutex results_mutex_;
    DirectScores scores_;
    std::exception_ptr worker_error_;
    SideThread download_side_;
};

}  // namespace vml
