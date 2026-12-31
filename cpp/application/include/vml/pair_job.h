// Shared per-pair job planning for GUI and CLI: translates requested metrics
// into VmafOptions, filters reusable cached scores, validates comparability,
// and builds the executable VmafJob.
#pragma once

#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "vml/analysis_request.h"
#include "vml/geometry.h"
#include "vml/job_runner.h"
#include "vml/metric_cache.h"
#include "vml/options.h"
#include "vml/run_record.h"
#include "vml/video.h"

namespace vml {

// Configures FFmpeg-bound flags and libvmaf feature lists in `options` to match
// `metric_keys` exactly (preserving key order).
VmafOptions options_for_metrics(VmafOptions options, const std::vector<std::string>& metric_keys);

// Selects cached metrics from `saved` that can be reused for `specs` and
// `metric_keys` (via reusable() and keep_exact_lumas). `gpu_can_score` reports
// GPU capability (GUI uses cached status without probing).
MetricResultSet kept_scores(const ComparisonResult& saved, const std::vector<MetricRequestSpec>& specs,
                            const std::vector<std::string>& metric_keys, const MetricBackends& backends,
                            const std::function<bool(const std::string&)>& gpu_can_score,
                            const std::vector<ColourTags>& infos);

// Pre-cache setup resolved for a reference/test pair.
struct PairSetup {
    VmafOptions options;  // With VMAF model resolved.
    Size dimensions;
    std::string ffmpeg;
    bool allow_shared_decode = true;
};

// Validates comparability between source and test (skipped for resolution
// tests) and resolves comparison dimensions and the VMAF model. Throws on
// incompatibility or if subsampling leaves zero frames for a subsampled metric.
PairSetup pair_setup(const VideoInfo& source, const VideoInfo& test, VmafOptions options,
                     const std::vector<std::string>& metric_keys, const std::string& ffmpeg);

// Builds a VmafJob to compute the metrics in `metric_keys` not already present
// in `kept` (taken from `saved`), resolving decode sharing only for queued work.
VmafJob pair_job(const VideoInfo& source, const VideoInfo& test, PairSetup setup,
                 const std::vector<std::string>& metric_keys, const MetricBackends& backends,
                 const CvvdpSettings& cvvdp, std::optional<ComparisonResult> saved, MetricResultSet kept,
                 const std::filesystem::path& path);

// Builds RunFacts for a comparison satisfied from saved scores (marking each
// metric in `metric_keys` as saved if present in `shown`, or not run otherwise,
// and appending any `not_applicable` metric outcomes).
RunFacts saved_run_facts(const VideoInfo& source, const VideoInfo& test, const VmafOptions& options,
                         const std::vector<std::string>& metric_keys, const MetricBackends& backends,
                         const CvvdpSettings& cvvdp, const ComparisonResult& shown,
                         const std::vector<std::pair<std::string, MetricOutcome>>& not_applicable = {});

// Filters companion plane specs to Y planes that `keep_exact_lumas` can reuse
// from saved scores (`psnr_yuv_y`, `ssim_yuv_y`).
std::vector<MetricRequestSpec> reusable_luma_specs(const std::vector<MetricRequestSpec>& companion_plane_specs);

// Returns the subset of `metric_keys` not already present in `kept`.
std::vector<std::string> metrics_to_calculate(const std::vector<std::string>& metric_keys, const MetricResultSet& kept);

}  // namespace vml
