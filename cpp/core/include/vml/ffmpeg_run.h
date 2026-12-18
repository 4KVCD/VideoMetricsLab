// Video comparison runners: CPU scoring via FFmpeg's libvmaf/xpsnr filters,
// or GPU VMAF/NEG/VMAF v1 via Vulkan (gpu_vmaf.h, vmaf_v1_gpu.h) with in-app
// or FFmpeg decoding and automatic fallback to FFmpeg filters on failure.
#pragma once

#include <nlohmann/json.hpp>

#include <filesystem>
#include <optional>

#include "vml/cancel.h"
#include "vml/ffmpeg_commands.h"
#include "vml/ffmpeg_process.h"
#include "vml/metric_places.h"
#include "vml/options.h"
#include "vml/results.h"
#include "vml/run_checks.h"
#include "vml/run_environment.h"
#include "vml/run_errors.h"
#include "vml/run_status.h"
#include "vml/video.h"

namespace vml {

// Child-process entry point (isolated.h) for GPU VMAF/NEG/v1 or in-app CPU
// PSNR/SSIM/XPSNR scoring. Executes `request`, forwards progress/status, writes
// scores into `folder`, and returns metadata for the parent to load them.
nlohmann::json scoring_task(const nlohmann::json& request, const std::filesystem::path& folder);

// Compares `source` and `distorted` for all requested metrics: runs GPU VMAF/
// NEG/v1 or in-app PSNR/SSIM/XPSNR when eligible (in a child process if
// configured via isolated.h), falling back to FFmpeg filters otherwise or on
// failure. Retries automatically if FFmpeg reports a mid-stream resolution
// change (size_changes.h). `result_distorted_path` overrides the stored test
// path; `engine` reuses a pre-planned placement (GpuAnswers::engine) instead
// of re-probing. Throws VmafRunError or Cancelled.
ComparisonResult run_vmaf(const RunEnvironment& environment, const VideoInfo& source, const VideoInfo& distorted,
                          VmafOptions options, const ProgressCallback& on_progress, const StatusCallback& on_status,
                          const CancelToken& cancel,
                          const std::optional<std::filesystem::path>& result_distorted_path = std::nullopt,
                          const std::optional<EnginePlace>& engine = std::nullopt);

// Runs a resolution test (VmafOptions::resample_test): compares `source` against
// a downscaled-and-upscaled copy of itself using GPU VMAF, in-app CPU, or
// FFmpeg filters. Throws VmafRunError or Cancelled.
ComparisonResult run_resample_test(const RunEnvironment& environment, const VideoInfo& source, VmafOptions options,
                                   const ProgressCallback& on_progress, const StatusCallback& on_status,
                                   const CancelToken& cancel);

}  // namespace vml
