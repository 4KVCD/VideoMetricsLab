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
#include "vml/job_runner.h"
#include "vml/metric_cache.h"
#include "vml/options.h"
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
    VmafOptions options;        // With VMAF model resolved.
    bool share_decode = false;  // Result of shares_decode (ffmpeg_run.h).
    bool share_side_scorers = false;   // Result of can_host_side_scorers (metric_places.h).
};

// Validates comparability between `source` and `test` (skipped for resolution
// tests), resolves comparison dimensions and VMAF model, and determines decode
// sharing (probing hardware decoders only if GPU decode may be used). Throws on
// incompatibility or if subsampling leaves zero frames for a subsampled metric.
PairSetup pair_setup(const VideoInfo& source, const VideoInfo& test, VmafOptions options,
                     const std::vector<std::string>& metric_keys, const std::string& ffmpeg);

// Builds a VmafJob to compute the metrics in `metric_keys` not already present
// in `kept` (taken from `saved`), using previously probed GPU status.
VmafJob pair_job(const VideoInfo& source, const VideoInfo& test, PairSetup setup,
                 const std::vector<std::string>& metric_keys, const MetricBackends& backends,
                 const CvvdpSettings& cvvdp, std::optional<ComparisonResult> saved, MetricResultSet kept,
                 const std::filesystem::path& path);

}  // namespace vml
