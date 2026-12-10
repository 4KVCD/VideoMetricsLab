// Comparing two videos: with FFmpeg's own metric filters, libvmaf (VMAF
// v0.6.1, NEG and v1, PSNR, SSIM) and xpsnr, on the CPU; or with VMAF, NEG
// and VMAF v1 scored on the GPU by the Vulkan engine (gpu_vmaf.h,
// vmaf_v1_gpu.h), from frames the app decodes itself (gpu_frames.h) or
// FFmpeg's, and FFmpeg's filters taking over if that fails. A port of
// vmaf_app/core/vmaf_runner.py: the same checks, the same filter graphs and
// commands, the same fallback from GPU decoding, and the same reading of
// the logs.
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
#include "vml/score_logs.h"
#include "vml/video.h"

namespace vml {

// The child's side of a run's scoring in a process of its own (isolated.h):
// VMAF, NEG and VMAF v1 on the GPU, or PSNR, SSIM and XPSNR in the app, as
// the plan in `request` says. Scores the run `request` describes, sending
// its progress and statuses, leaves the scores in a file in `folder`, and
// returns what the parent needs to read them.
nlohmann::json scoring_task(const nlohmann::json& request, const std::filesystem::path& folder);

// Compares two videos and returns the result, with every requested metric's
// scores: VMAF, NEG and VMAF v1 on the GPU when they are the run's only
// metrics and the GPU can score them (scores_on_gpu); PSNR, SSIM and XPSNR
// in the app when they are its only metrics; with FFmpeg's metric filters
// otherwise or when that fails. The GPU's and the app's parts run in a process of their
// own where a program to run them is set (isolated.h). A video whose
// picture size changes partway through is scored at one size: the run is
// made again with it marked when FFmpeg rebuilds its filters
// (size_changes.h). Throws VmafRunError when the run fails, and Cancelled.
// `result_distorted_path` is the path the result carries for the test video
// (by default, its own). `engine` is the place the run's plan gave the metrics
// that follow VMAF's (GpuAnswers::engine), so that they are scored where the
// plan counted them; without one, the GPU's check is asked.
ComparisonResult run_vmaf(const RunEnvironment& environment, const VideoInfo& source, const VideoInfo& distorted,
                          VmafOptions options, const ProgressCallback& on_progress, const StatusCallback& on_status,
                          const CancelToken& cancel,
                          const std::optional<std::filesystem::path>& result_distorted_path = std::nullopt,
                          const std::optional<EnginePlace>& engine = std::nullopt);

// Runs a resolution test (VmafOptions::resample_test): the source scaled
// down to the target width and back up to its own size, compared with the
// untouched source: VMAF on the GPU where it is placed there, else on the CPU
// in the app, and FFmpeg's metric filters where neither can. It needs only
// the source.
// Throws VmafRunError when the run fails, and Cancelled.
ComparisonResult run_resample_test(const RunEnvironment& environment, const VideoInfo& source, VmafOptions options,
                                   const ProgressCallback& on_progress, const StatusCallback& on_status,
                                   const CancelToken& cancel);

}  // namespace vml
