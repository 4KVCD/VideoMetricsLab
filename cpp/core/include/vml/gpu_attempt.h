// Dual-pipe FFmpeg scoring bridge: opens frame pipes for two FFmpeg decoders
// and feeds paired frames into a GpuPlan scorer.
#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "vml/gpu_plan.h"
#include "vml/pair_scorer.h"

namespace vml {

// Builds FFmpeg output arguments ({test, source}) that write `[vmaf_dist]` and
// `[vmaf_ref]` as YUV4MPEG into the given pipes.
std::pair<std::vector<std::string>, std::vector<std::string>> gpu_output_args(const std::string& test_pipe,
                                                                              const std::string& source_pipe);

// Manages the app-side pipes and pairing thread for a dual-FFmpeg scoring pass:
// reads frames from both pipes, pairs frame N with frame N until EOF, and feeds
// the plan's scorer (Vulkan, CUDA, or CPU extractors plus any `beside` metrics).
class GpuAttempt {
public:
    // Opens both frame pipes and starts initializing the scorer on a worker
    // thread so FFmpeg processes can launch in parallel. Throws platform::PipeError.
    GpuAttempt(const GpuPlan& plan, const PassRoster& roster, int n_subsample);
    ~GpuAttempt();
    GpuAttempt(const GpuAttempt&) = delete;
    GpuAttempt& operator=(const GpuAttempt&) = delete;

    // FFmpeg output arguments ({test, source}) writing YUV4MPEG to this attempt's pipes.
    std::pair<std::vector<std::string>, std::vector<std::string>> output_args() const;

    // Transfers inherited pipe FDs for FFmpeg 0 (test) or 1 (source) at process
    // launch (empty on Windows).
    std::vector<int> take_output_descriptors(std::size_t output);

    // Blocks until scorer initialization completes, rethrowing LibvmafError
    // (including VmafVulkanError) on failure (which also closes pipes to stop FFmpeg).
    void wait_started() const;

    // Joins the feeder thread after FFmpeg exits. Returns scores, or std::nullopt
    // if FFmpeg failed; throws LibvmafError if scoring failed.
    std::optional<PairScores> finish(bool ffmpeg_succeeded);

    // Returns true if the app closed pipe `output` (0 = test, 1 = source) early
    // (e.g., after the other stream hit EOF).
    bool closed_pipe_of(std::size_t output) const;

private:
    void start_scorer(const GpuPlan& plan, const std::vector<std::string>& primary, int n_subsample);
    void feed(const GpuPlan& plan, const std::vector<std::string>& primary, int n_subsample);
    void feed_pairs();
    void stop();

    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace vml
