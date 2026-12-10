// A pass whose videos two FFmpegs decode: the pipes they write to, and the scorer their
// frames are paired for.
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

// FFmpeg's output options for VMAF on the GPU, the test video's FFmpeg's and
// the source's: the video's frames ([vmaf_dist] or [vmaf_ref]) as they come
// (a range's kept by the chains' heads), as YUV4MPEG into the pipe at
// `test_pipe` or `source_pipe` (GpuAttempt's).
std::pair<std::vector<std::string>, std::vector<std::string>> gpu_output_args(const std::string& test_pipe,
                                                                              const std::string& source_pipe);

// The app's side of one FFmpeg attempt: the pipes FFmpeg writes the two
// videos' frames to, and the thread that pairs them, frame N with frame N
// until either video ends, and has the plan's scorer score each pair: the
// Vulkan engine, libvmaf's CUDA code, or libvmaf's CPU extractors (and those
// beside the GPU's, GpuPlan::beside).
class GpuAttempt {
public:
    // Opens the pipes and starts building the plan's scorer on the thread
    // that will feed it, so that the FFmpegs can start meanwhile. Throws
    // platform::PipeError.
    GpuAttempt(const GpuPlan& plan, int n_subsample);
    ~GpuAttempt();
    GpuAttempt(const GpuAttempt&) = delete;
    GpuAttempt& operator=(const GpuAttempt&) = delete;

    // FFmpeg's output options for the test video's FFmpeg and the source's:
    // the video's frames ([vmaf_dist] or [vmaf_ref]) as they come, as
    // YUV4MPEG into its pipe (gpu_output_args).
    std::pair<std::vector<std::string>, std::vector<std::string>> output_args() const;

    // The descriptors output_args's first FFmpeg (0) or second (1) inherits
    // (platform::ProcessOptions::inherited_descriptors), for the moment it
    // starts: once taken they are that FFmpeg's to close. None on Windows.
    std::vector<int> take_output_descriptors(std::size_t output);

    // Waits until the scorer is built. Throws what building it threw:
    // LibvmafError (VmafVulkanError) when the scorer cannot start. Its
    // failure also closes the pipes, so the FFmpegs end on their own.
    void wait_started() const;

    // Call once FFmpeg has ended: the scores, or nothing when FFmpeg failed
    // (the caller then retries or gives up), a video's frames cut short by
    // that included. Throws LibvmafError when the scoring failed.
    std::optional<PairScores> finish(bool ffmpeg_succeeded);

    // Whether the app closed the pipe of output_args's first FFmpeg (0, the
    // test video's) or second (1) while it could still write into it, as it
    // does to both once one video's frames stop
    // (StreamReader::stopped_while_reading).
    bool closed_pipe_of(std::size_t output) const;

private:
    void start_scorer(const GpuPlan& plan, int n_subsample);
    void feed(const GpuPlan& plan, int n_subsample);
    void feed_pairs();
    void stop();

    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace vml
