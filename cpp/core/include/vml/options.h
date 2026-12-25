// Per-comparison options (metrics, models, scaling, crop, range, leads, and GPU routing).
#pragma once

#include <array>
#include <bitset>
#include <filesystem>
#include <cmath>
#include <functional>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "vml/compared_range.h"
#include "vml/cvvdp.h"
#include "vml/metrics.h"
#include "vml/option_values.h"
#include "vml/range_seek.h"
#include "vml/video.h"

namespace vml {

// Sentinel model choices for Auto resolution selection and custom model files.
inline constexpr std::string_view auto_model_choice = "__auto__";
inline constexpr std::string_view custom_model_choice = "__custom__";

// Default resolution-test scaler (omitted from legacy identities/filenames).
inline constexpr std::string_view default_resample_scaler = default_scaler;

// Resolution-test target: downscales the source to `width` (aspect-preserving)
// and back up using `scaler` to measure scaling loss without a second file.
struct ResampleTarget {
    int width = 0;
    std::string label;
    std::string scaler = std::string(default_resample_scaler);

    bool operator==(const ResampleTarget&) const = default;
};

// Standard resolution-test targets (largest first) and custom-width helper.
const std::vector<ResampleTarget>& resample_target_choices();
ResampleTarget resample_target_of_width(int width);

// Synthetic row paths and suffixes so a single video can appear in multiple
// rows with distinct scale directions, film-grain modes, or CVVDP displays
// without colliding in saved scores or graphs.
std::filesystem::path synthetic_scale_direction_variant_path(const std::filesystem::path& distorted,
                                                             ScaleDirection direction);
std::string_view scale_direction_variant_suffix(ScaleDirection direction);

std::filesystem::path synthetic_film_grain_variant_path(const std::filesystem::path& distorted, bool with_film_grain);
std::string_view film_grain_variant_suffix(bool with_film_grain);

std::filesystem::path synthetic_cvvdp_display_variant_path(const std::filesystem::path& row_path,
                                                           const std::string& display);
// Extracts the parent row path from a synthetic CVVDP display variant path, or std::nullopt.
std::optional<std::filesystem::path> cvvdp_display_variant_parent(const std::filesystem::path& path);

// Bundled Vship backend build: Vship-fast (Vulkan, matching libjxl/pycvvdp) or
// stock Vship (Vulkan 5.1.2, HIP 5.1.1, CUDA 5.1.2). Vship-fast scores are
// cached separately from stock Vship's three builds.
enum class VshipBuild { fast, stock, hip, cuda };
inline constexpr std::array<VshipBuild, 4> vship_builds{VshipBuild::fast, VshipBuild::stock, VshipBuild::hip,
                                                        VshipBuild::cuda};

// Serialized tokens ("vship-fast", "vship", "vship-hip", "vship-cuda") and log labels.
std::string_view vship_build_value(VshipBuild build);
VshipBuild vship_build_from(std::string_view value);
std::string_view vship_build_label(VshipBuild build);

// Optional verified start seeks for each video in a ranged run.
struct RangeSeeks {
    std::optional<RangeSeek> source;
    std::optional<RangeSeek> distorted;

    bool operator==(const RangeSeeks&) const = default;
};

// Bitset of boolean-switched FFmpeg metrics (FfmpegMetricBinding::bool_option),
// indexed by position in metrics(). Defaults to VMAF on only.
class MetricSwitches {
public:
    MetricSwitches();

    // Queries or toggles a switched metric (throws std::logic_error for non-switched metrics).
    bool on(std::string_view key) const;
    bool on(const MetricDefinition& metric) const;
    void set(std::string_view key, bool on);
    void set(const MetricDefinition& metric, bool on);

    bool operator==(const MetricSwitches&) const = default;

private:
    std::bitset<metric_count> on_;
};

struct VmafOptions {
    std::string model = "version=vmaf_v0.6.1";  // resolved libvmaf `model=` value
    // User's model selection used to compute `model`.
    std::string model_choice = std::string(auto_model_choice);
    std::string custom_model_path;
    int n_threads = 0;                        // 0 = auto (all cores; automatic_cpu_threads)
    int n_subsample = 1;
    int ssim_step = 1;  // Internal: retain the requested interval when XPSNR forces a full-rate pass.
    std::string scale_algorithm = std::string(default_scaler);
    ScaleDirection scale_direction = ScaleDirection::source_to_distorted;
    // Boolean-switched metrics (use metric_enabled() / set_metric_enabled() for all FFmpeg metrics).
    MetricSwitches switches;
    // VMAF v1 and HDR VMAF model choices and resolved `path=<file>` values.
    std::string model_choice_v1 = std::string(auto_model_choice);
    std::string model_v1;
    std::string model_choice_hdr = std::string(auto_model_choice);
    std::string model_hdr;
    // Half-open compared range [range_start, range_end) in `range_unit` (0 = EOF).
    long long range_start = 0;
    long long range_end = 0;
    RangeUnit range_unit = RangeUnit::seconds;
    // Enable GPU hardware video decoding (with per-video software fallback).
    bool gpu_decode = true;
    // Enable vvdec-vulkan GPU VVC decoding (requires `gpu_decode`).
    bool vvc_on_gpu = false;
    GpuVendor gpu_vendor = GpuVendor::automatic;
    // Run VMAF v0.6.1, NEG, and v1 on the GPU when available.
    bool vmaf_on_gpu = true;
    // Independent GPU/CPU toggles for Vulkan-offloadable CPU-route metrics
    // (scores match CPU, so excluded from comparison identity).
    bool cambi_on_gpu = true;
    bool ciede2000_on_gpu = true;
    bool ms_ssim_on_gpu = true;
    bool structural_on_gpu = false;
    bool psnr_on_gpu = true;
    bool ssim_on_gpu = true;
    bool xpsnr_on_gpu = true;
    bool psnr_hvs_on_gpu = true;
    VshipBuild vship_build = VshipBuild::fast;
    CropMode crop_mode = CropMode::automatic;
    // Manual edge crops (used only when crop_mode == CropMode::manual).
    CropEdges manual_source_crop;
    CropEdges manual_test_crop;
    // When set, runs a single-file resolution test instead of comparing two files.
    std::optional<ResampleTarget> resample_test;
    // Internal: verified range seeks populated by the runner.
    RangeSeeks range_seeks;
    // Internal: Vship / structural metrics piggybacking on a shared decode pass (not in requested_metrics()).
    std::vector<std::string> vship_beside;
    CvvdpSettings cvvdp_beside;  // CVVDP display model for `vship_beside`
    std::vector<std::string> structural_beside;
    // Exact leading frames skipped per video (part of ComparisonRecipe when non-zero).
    Leads leads{};
    // Approximate lead times (seconds) used to center content alignment search
    // (not part of comparison identity; resolved into `leads`).
    double source_lead_near = 0.0;
    double test_lead_near = 0.0;

    ComparedRange compared_range() const { return {range_start, range_end, range_unit}; }
    void set_time_range(long long start_ms, long long end_ms) {
        set_compared_range(time_range_of(start_ms, end_ms));
    }
    void set_compared_range(const ComparedRange& range) {
        range_start = range.start;
        range_end = range.end;
        range_unit = range.unit;
    }
    // Converts a time-based range bound (seconds or ms) to milliseconds.
    long long range_time_ms(long long value) const {
        return range_unit == RangeUnit::milliseconds ? value : value * 1000;
    }
    CropChoice crop_choice() const { return CropChoice(crop_mode, manual_source_crop, manual_test_crop); }
    // Effective pairing leads (always zero in resolution tests).
    Leads pair_leads() const { return resample_test ? Leads{} : leads; }
    // Converts approximate lead time into a frame-offset search center (test - source), or std::nullopt.
    std::optional<long long> lead_center(double fps) const {
        if (source_lead_near > 0 && fps > 0) {
            return -std::llround(source_lead_near * fps);
        }
        if (test_lead_near > 0 && fps > 0) {
            return std::llround(test_lead_near * fps);
        }
        return std::nullopt;
    }
    // Enabled FFmpeg/libvmaf metric keys in registry order.
    std::vector<std::string> requested_metrics() const;
    bool metric_enabled(std::string_view key) const;
    // Enables or disables an FFmpeg/libvmaf metric (throws std::invalid_argument otherwise).
    void set_metric_enabled(std::string_view key, bool enabled);
    // FFmpeg libvmaf `feature=` strings for enabled feature metrics (PSNR, SSIM) in registry order.
    std::vector<std::string> libvmaf_features() const;
    // Returns a copy with only the metrics matching `wanted` enabled.
    VmafOptions with_only(const std::function<bool(const std::string& key)>& wanted) const;
    // Returns whether `key` is configured to run on the GPU.
    bool on_gpu_chosen(std::string_view key) const;

    bool operator==(const VmafOptions&) const = default;
};

// Mapping from RouteChoice to the corresponding VmafOptions GPU-toggle member.
struct MetricGpuRoute {
    RouteChoice choice;
    bool VmafOptions::*on_gpu;
};
inline constexpr std::array<MetricGpuRoute, 8> metric_gpu_routes{{
    {RouteChoice::cambi, &VmafOptions::cambi_on_gpu},
    {RouteChoice::ciede2000, &VmafOptions::ciede2000_on_gpu},
    {RouteChoice::ms_ssim, &VmafOptions::ms_ssim_on_gpu},
    {RouteChoice::structural, &VmafOptions::structural_on_gpu},
    {RouteChoice::psnr, &VmafOptions::psnr_on_gpu},
    {RouteChoice::ssim, &VmafOptions::ssim_on_gpu},
    {RouteChoice::xpsnr, &VmafOptions::xpsnr_on_gpu},
    {RouteChoice::psnr_hvs, &VmafOptions::psnr_hvs_on_gpu},
}};

// Non-plane metric keys controlled by MetricSwitches (all FFmpeg/libvmaf metrics, excluding planes).
const std::vector<std::string_view>& switched_metrics();

// All enabled metric keys across `options` and `extra` (perceptual metrics),
// including child planes, in registry order.
std::vector<std::string> ticked_metrics(const VmafOptions& options, const std::set<std::string>& extra);

}  // namespace vml
