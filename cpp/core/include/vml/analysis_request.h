// Comparison recipe and per-metric request specs defining cache identities for
// saved scores, plus file identity hashing and cross-filesystem timestamp matching.
#pragma once

#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "vml/cvvdp.h"
#include "vml/device.h"
#include "vml/options.h"
#include "vml/video.h"

namespace vml {

// Picture-preparation settings shared across all metrics in a comparison.
struct ComparisonRecipe {
    CropMode crop_mode = CropMode::automatic;
    std::string scale_algorithm = std::string(default_scaler);
    ScaleDirection scale_direction = ScaleDirection::source_to_distorted;
    long long range_start = 0;  // start/end in units of `range_unit`
    long long range_end = 0;
    std::optional<ResampleTarget> resample_test;
    // Film-grain scoring identity (`{"source": ..., "distorted": ...}` or null).
    nlohmann::json film_grain = nullptr;
    // True if either video is coded at different dimensions than its container header
    // (invalidates pre-v2.4 scores on affected routes).
    bool coded_at_another_size = false;
    // True if either video is monochrome H.264 (invalidates pre-v2.5 NVIDIA scores).
    bool monochrome_h264 = false;
    // Current probed profiles (excluded from identity(); used by decoding_marks
    // to flag pre-v2.3 H.264 scores that might be lossless 4:4:4).
    std::string source_profile;
    std::string distorted_profile;
    // Test frame rate (included in identity() only for raw streams, and compared
    // against remuxed stream rates in metric_cache.h).
    double test_rate = 0;
    bool test_raw = false;
    // Range unit (omitted from identity() when RangeUnit::seconds for compatibility).
    RangeUnit range_unit = RangeUnit::seconds;
    // Manual crop edges (only serialized in identity() for CropMode::manual).
    CropEdges manual_source_crop;
    CropEdges manual_test_crop;
    // Frame leads for offset-aligned pairs (omitted from identity() when 0).
    Leads leads{};

    ComparedRange compared_range() const { return {range_start, range_end, range_unit}; }

    // Canonical JSON cache key for this recipe. Default/unset optional fields
    // are omitted to preserve backward compatibility with existing cached scores.
    // Decoder choice is intentionally excluded (e.g. VVdeC vs. FFmpeg produce identical scores).
    nlohmann::json identity() const;
};

// Frame sampling mode for a metric: "full" (every frame) or "sampled" (every `step`-th).
struct FrameCoverage {
    std::string mode;
    int step = 1;
};

// Cache-key specification for one metric within a comparison.
struct MetricRequestSpec {
    std::string key;
    std::string backend_id;  // "ffmpeg", or legacy "perceptual" for Vship/structural (kept for cache compatibility)
    nlohmann::json parameters = nlohmann::json::object();
    std::optional<FrameCoverage> coverage;
    std::string implementation_compatibility_id;

    // Canonical JSON cache key for this metric request.
    nlohmann::json identity() const;
};

struct MetricDefinition;

// Individual score keys do not depend on the video pair or its comparison recipe.
MetricRequestSpec metric_spec(const VmafOptions& options, const MetricDefinition& metric, const CvvdpSettings& cvvdp);
std::vector<MetricRequestSpec> metric_specs(const VmafOptions& options, const std::vector<std::string>& keys,
                                            const CvvdpSettings& cvvdp);

// Default perceptual backend preference (GPU, falling back to CPU when unavailable).
// GPU and CPU scores differ due to YUV->RGB conversion, so CPU scores only count
// as matching when GPU is unavailable.
inline const MetricBackends automatic_metric_backends = [] {
    MetricBackends defaults;
    for (const auto& metric : metrics()) {
        if (metric.scorer == MetricScorer::vship_or_cpu) defaults.emplace(metric.key, Device::gpu);
    }
    return defaults;
}();

// The device chosen for a metric whose CPU and GPU scores differ (SSIMULACRA2, Butteraugli); std::nullopt for any
// other metric, whose saved scores count whichever device made them.
std::optional<Device> chosen_backend(std::string_view key, const DeviceChoices& devices);
// chosen_backend() of every metric that has one.
MetricBackends metric_backends_of(const DeviceChoices& devices);

// Complete cache-lookup and scoring request for one video pair.
struct AnalysisRequest {
    ComparisonRecipe recipe;
    std::vector<MetricRequestSpec> metrics;
    MetricBackends metric_backends;

    const MetricRequestSpec* metric(std::string_view key) const;
};

// Builds an AnalysisRequest from VmafOptions and video metadata, selecting the
// active Vship build via vship_build_in_use(). Unknown metric keys throw std::out_of_range.
AnalysisRequest analysis_request(const VmafOptions& options, const std::vector<std::string>& metric_keys,
                                 const MetricBackends& metric_backends, const CvvdpSettings& cvvdp,
                                 const VideoInfo& source, const VideoInfo& distorted);

// Remaining scores the window can display without having requested them.
std::vector<MetricRequestSpec> supplemental_metrics(const VmafOptions& options, const CvvdpSettings& cvvdp,
                                                     const AnalysisRequest& requested);

// Resolves `path` to an absolute path with existing symlink components resolved.
std::filesystem::path identity_path(const std::filesystem::path& path);

// Formats a file's cache identity as "resolved_path:size:mtime_ns" (-1 for size/mtime if unreadable).
std::string file_identity(const std::filesystem::path& path);

// Parsed components of a `file_identity()` string (nullopt if unreadable or malformed).
struct IdentityParts {
    std::filesystem::path file;
    std::uintmax_t size = 0;
    long long modified_ns = 0;
};
std::optional<IdentityParts> identity_parts(const std::string& identity);

// True if two file identities have the same size and matching mtime (allowing
// up to 2 s rounding when one timestamp is coarse, e.g. FAT/zip 2 s, exFAT 10 ms,
// HFS+ 1 s, while keeping sub-second NTFS/APFS timestamps exact).
bool same_size_and_time(const std::string& a, const std::string& b);

}  // namespace vml
