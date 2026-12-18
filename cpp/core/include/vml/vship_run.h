// GPU perceptual metric execution (SSIMULACRA2, Butteraugli, CVVDP) via Vship
// (vship.h) with automatic fallback to stock Vship 5.1.2 and CPU engines
// (perceptual_cpu.h). Decodes via built-in decoders (gpu_frames.h) or FFmpeg
// into pinned memory and pairs frames 1:1 (frame_sync.h).
#pragma once

#include <nlohmann/json.hpp>

#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "vml/cancel.h"
#include "vml/ffmpeg_run.h"
#include "vml/perceptual.h"
#include "vml/vship.h"

namespace vml {

// True for SSIMULACRA2, Butteraugli, or CVVDP.
bool is_perceptual_metric(std::string_view key);
// True for GPU-only Vship metrics with no CPU fallback (CVVDP).
bool is_vship_only(std::string_view key);

// Callbacks for reporting perceptual task progress, status, incremental pass
// completions, restarts (dropping prior partial scores), and CPU fallbacks.
struct PerceptualHooks {
    ProgressCallback on_progress;
    StatusCallback on_status;
    std::function<void(const PerceptualTaskOutput&)> on_pass_done;
    std::function<void()> on_scores_dropped;
    std::function<void(int number, int count, const std::vector<std::string>& keys)> on_pass;
    std::function<void(const std::vector<std::string>& keys)> on_cpu;
};

// Groups `keys` into Vship passes: one per metric unless `together` is true, in
// which case metrics sharing the same frame sampling run in a single pass.
std::vector<std::vector<std::string>> vship_passes(const std::vector<std::string>& keys, int n_subsample,
                                                   bool together);

// Frame ranges for a Vship pass: `pass` (decode range including leads) and
// `cvvdp` (whole-second CVVDP scoring window plus temporal lookback frames).
struct VshipRanges {
    FrameRange pass;
    FrameRange cvvdp;
};
VshipRanges vship_ranges(const VmafOptions& options, const VideoInfo& source, const VideoInfo& distorted, int step,
                         const std::vector<std::string>& keys);

// Injectable execution hooks for run_perceptual_task() (allows unit test fakes).
struct PerceptualRoutes {
    using GpuRoute = std::function<PerceptualTaskOutput(const PerceptualRequest&, const std::vector<std::string>& keys,
                                                        const VshipDevice&, const CropPair&, bool together,
                                                        const PerceptualHooks&, const CancelToken&)>;
    std::function<std::pair<std::optional<VshipDevice>, std::string>(VshipBuild, const CancelToken&)> find_gpu;
    std::function<bool(VshipBuild)> gpu_check_failed;
    std::function<CropPair(const PerceptualRequest&, const StatusCallback&, const CancelToken&)> find_crops;
    GpuRoute run_gpu;
    GpuRoute run_vship51;
    std::function<PerceptualTaskOutput(const PerceptualRequest&, const std::vector<std::string>& keys,
                                       const std::optional<CropPair>&, const ProgressCallback&,
                                       const StatusCallback&, const CancelToken&)>
        run_cpu;
};

// Default production routes (Vship probe, black-bar detection, Vship-fast / 5.1.2, CPU).
PerceptualRoutes app_perceptual_routes();

// Executes a perceptual metric task (`keys`) across GPU Vship-fast -> stock
// Vship 5.1.2 (excluding size_refusal()) -> CPU fallback (except CVVDP, which
// is GPU-only), handling mid-stream size changes (size_changes.h).
// Throws Cancelled, ComparisonCutShortError, PerceptualRunError, or CropDetectError.
PerceptualTaskOutput run_perceptual_task(const PerceptualRequest& request, const std::vector<std::string>& keys,
                                         bool together, const PerceptualHooks& hooks, const CancelToken& cancel,
                                         const PerceptualRoutes& routes = app_perceptual_routes());

// Runs one Vship pass via `attempt(native)` with decoder retries: falls back
// from built-in decoders to CPU built-in (`to_the_cpu`) or FFmpeg on
// GpuDecodeFailedError, and retries once on transient VshipInputError.
PerceptualTaskOutput remade_vship_pass(const std::function<PerceptualTaskOutput(bool native)>& attempt,
                                       const StatusCallback& on_status, const CancelToken& cancel,
                                       bool native_first = true,
                                       const std::function<bool(bool gpu_wrong)>& to_the_cpu = {});

// Entry point for the isolated "vship-pass" child task (writes scores into `folder`).
nlohmann::json vship_pass_task(const nlohmann::json& request, const std::filesystem::path& folder);

}  // namespace vml
