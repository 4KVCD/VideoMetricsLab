// Metric registry defining every supported metric's key, labels, formatting,
// direction, aggregation, bands, and scorer metadata (in default UI order).
#pragma once

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace vml {

// Per-frame metric vs whole-video sequence metric (e.g. CVVDP).
enum class MetricKind { frame, sequence };

// Optimization direction for comparing scores.
enum class MetricDirection { higher_is_better, lower_is_better };

// Whole-video aggregation formula (aggregate_scores in stats.h):
// - arithmetic: plain mean.
// - square_mean_root_db: -20*log10(mean(10^(-dB/20))) (FFmpeg XPSNR).
// - mean_error_db: -10*log10(mean(10^(-dB/10))) (Daala PSNR-HVS-M).
enum class MetricAggregation { arithmetic, square_mean_root_db, mean_error_db };

// Score threshold band (e.g. `> 95` or `< 2`).
struct Threshold {
    char comparison;
    double value;
};

// Best/worst highlight classification across compared videos.
enum class ScoreMark { none, best, worst };

// FFmpeg option binding: boolean switch plus optional libvmaf feature name.
struct FfmpegMetricBinding {
    std::string_view bool_option;
    std::string_view libvmaf_feature;
};

// Eligible scoring backend family for a metric (final CPU/GPU placement also
// depends on options, video properties, and GPU probes).
enum class MetricScorer {
    vmaf_model,         // Vulkan/CUDA VMAF or libvmaf CPU (VMAF v1: Vulkan or CPU)
    hdr_vmaf,           // libvmaf HDR VMAF (features offloaded to Vulkan where possible)
    vmaf_of_planes,     // VMAF YUV composed from VMAF (Y) + U/V on Vulkan or libvmaf
    libvmaf_only,       // in-app libvmaf CPU only
    libvmaf_or_engine,  // in-app libvmaf CPU or Vulkan engine (gpu_metrics_of); FFmpeg if has_own_ffmpeg_filter
    vship_or_cpu,       // Vship GPU or built-in CPU engines
    structural,         // 4:2:0 YUV (or RGB48 fallback), Vulkan GPU or built-in CPU SIMD kernels
    vship_only,         // Vship GPU only
};

// UI section in Add/remove metrics and Settings > Metrics.
enum class MetricSection { general_purpose, specialized };

// Whether a metric can share another pass's decoded frames by default.
enum class DecodeSharing { always, up_to_10bit, separate };

// Sentinel default forcing every constexpr MetricDefinition entry to specify
// required fields explicitly (omitting one fails to compile).
struct MustBeGiven {
    template <typename T>
    operator T() const;  // intentionally undefined
};

// Registry entry for one metric (defined in metrics.cpp; see docs/ADDING_A_METRIC.md).
struct MetricDefinition {
    std::string_view key = MustBeGiven();  // persistent key in results, settings, and exports
    std::string_view label = MustBeGiven();
    std::string_view short_label = MustBeGiven();
    std::string_view table_header = MustBeGiven();
    std::string_view axis_label = MustBeGiven();
    int decimals = MustBeGiven();        // display precision
    std::string_view value_suffix = {};  // e.g. " dB"
    MetricKind kind = MustBeGiven();
    MetricDirection direction = MustBeGiven();
    MetricAggregation aggregation = MustBeGiven();
    std::optional<double> fixed_y_max = {};  // fixed graph Y-axis ceiling, if any
    std::span<const Threshold> thresholds = {};
    // Default Weak Segments threshold source when `thresholds` is empty: either
    // another metric's bands (`bands_of`) or a standalone `weak_limit`.
    std::string_view bands_of = {};
    std::optional<double> weak_limit = {};
    MetricScorer scorer = MustBeGiven();  // planes inherit parent metric's scorer
    // Parent metric whose GPU/CPU choice this metric inherits when not explicitly configured
    // (for legacy settings or CLI flags; empty = none; YUV planes always inherit their parent). See device_choices.h.
    std::string_view chosen_with = {};
    // True if frame scores depend on neighboring frames (requires temporal
    // decode padding in ranged runs).
    bool looks_around = MustBeGiven();
    bool reads_chroma = MustBeGiven();  // true if metric inspects U/V planes
    // False for no-reference metrics (CAMBI).
    bool reads_reference = true;
    // Minimum picture width and height for valid scoring (0 = no minimum).
    int smallest_side = MustBeGiven();
    std::optional<FfmpegMetricBinding> ffmpeg_binding = {};  // absent for Vship-only metrics
    // Parent YUV metric key if this entry is a single plane (empty otherwise).
    std::string_view plane_of = {};
    // Target metric key whose cache file stores this Y-plane (empty if own file).
    std::string_view saved_as = {};
    // True if error-dB aggregated metric has a finite ceiling (PSNR YUV 6:1:1).
    bool has_ceiling = false;
    // True for VMAF metrics where Netflix's harmonic-mean pooling is meaningful.
    bool has_harmonic_mean = false;
    // Default UI visibility section (planes inherit parent metric's section).
    MetricSection section = MetricSection::specialized;
    // Shared-decode eligibility (defaults to always so new metrics share decode automatically).
    DecodeSharing decode_sharing = DecodeSharing::always;
    // Per-metric GPU scheduling weight and 4K VRAM overhead above base process memory (gpu_share.h).
    int gpu_weight = 0;
    int gpu_memory_mb = 0;
    // True if FFmpeg has a dedicated filter for this metric (PSNR, SSIM, XPSNR).
    bool own_ffmpeg_filter = false;

    bool is_plane() const { return !plane_of.empty(); }
    // VMAF and VMAF YUV use the same model selection.
    bool uses_vmaf_model() const { return key == "vmaf" || scorer == MetricScorer::vmaf_of_planes; }
    // True if toggled by a dedicated boolean option (MetricSwitches).
    bool has_switch() const { return ffmpeg_binding && !ffmpeg_binding->bool_option.empty(); }

    // Formats a score at `decimals` precision (infinity symbol, or dash for missing/NaN).
    std::string format_value(std::optional<double> value) const;
    // Formats a signed score delta at `decimals` precision.
    std::string format_delta(std::optional<double> value) const;

    // Marks best and worst scores across compared videos using displayed
    // precision (ties share marks; returns all `none` if <2 or all tied).
    std::vector<ScoreMark> best_and_worst(const std::vector<std::optional<double>>& scores) const;

    // True if identical frames can produce +infinity (XPSNR, PSNR-HVS-M).
    bool can_be_infinite() const { return aggregation != MetricAggregation::arithmetic && !has_ceiling; }
};

// Total number of registered metrics in metrics().
inline constexpr std::size_t metric_count = 38;

// All registered metrics in default UI order (General purpose, then Specialized).
std::span<const MetricDefinition> metrics();
std::string metric_keys_text();  // All keys in registry order for input diagnostics.

// Returns all metrics ordered by user `order` (non-plane keys), appending any
// omitted metrics in default order and placing each plane after its parent.
std::vector<const MetricDefinition*> ordered_metrics(const std::vector<std::string>& order);

// Deduplicates and sorts `keys` into registry order, preserving unknown keys at the end.
std::vector<std::string> in_metric_order(const std::vector<std::string>& keys);

// Looks up a metric by key, returning nullptr if unknown.
const MetricDefinition* find_metric(std::string_view key);

inline bool is_plane_metric(std::string_view key) {
    const auto* metric = find_metric(key);
    return metric && metric->is_plane();
}

// Looks up a metric by key, throwing std::out_of_range if unknown.
const MetricDefinition& metric_definition(std::string_view key);

// Returns MetricDefinition::scorer for `key`, or std::nullopt if unknown.
std::optional<MetricScorer> scorer_of(std::string_view key);

// Temporal metrics must see every frame even when their neighbours are sampled.
constexpr bool needs_every_frame(std::string_view key) { return key == "cvvdp" || key == "xpsnr"; }

// True if `key` may share another pass's decoded frames at `bit_depth`.
bool can_share_decode(std::string_view key, int bit_depth);

// Returns the metric key whose pass computes `key` (plane_of or `key` itself).
// Throws std::out_of_range if unknown.
std::string_view scored_by(std::string_view key);

// True if `key` depends on the run's VMAF model selection (VMAF and VMAF YUV).
bool uses_vmaf_model(std::string_view key);

// True if `key` is a VMAF model metric ("vmaf", "vmaf_neg", "vmaf_v1").
bool is_vmaf_model_key(std::string_view key);
bool has_vmaf_model_key(const std::vector<std::string>& keys);

// True if FFmpeg provides a native filter for `key` (PSNR, SSIM, XPSNR) used as a fallback
// when bundled libvmaf cannot score the input.
bool has_own_ffmpeg_filter(std::string_view key);

// True if `key` is scored exclusively by bundled libvmaf-fast (not FFmpeg
// filters). Throws std::out_of_range if unknown.
bool scored_in_app(std::string_view key);

// Expands `keys` with required input metrics (e.g., adds VMAF for VMAF YUV).
std::vector<std::string> with_metric_inputs(std::vector<std::string> keys);

// Child keys of requested YUV metrics, excluding planes already requested.
std::vector<std::string> companion_planes(const std::vector<std::string>& keys);
// Appends child plane keys for any YUV metric present in `keys`.
std::vector<std::string> with_planes(std::vector<std::string> keys);

// Returns the cache-file metric key for `key` (aliases YUV Y-planes to luma).
std::string_view saved_as(std::string_view key);

// Returns an error message listing any metrics in `keys` whose `smallest_side`
// exceeds `width` or `height`, or std::nullopt if all fit.
std::optional<std::string> too_small_problem(const std::vector<std::string>& keys, int width, int height);

// Joins metric labels for `keys` with `separator` (e.g. "VMAF v0.6.1, PSNR").
std::string metric_labels(const std::vector<std::string>& keys, std::string_view separator = ", ");

// Returns specialized metrics hidden by default in new Settings profiles.
std::vector<std::string> metrics_hidden_at_first();

// Returns a metric's UI section (planes inherit their parent metric's section).
MetricSection section_of(std::string_view key);

// Returns non-plane metric keys belonging to `section` in registry order.
std::vector<std::string_view> metrics_in(MetricSection section);

// Untranslated (N_()) UI description and score-range tooltip text for a metric
// (planes inherit their parent's guide; `ranges_source` is metadata for tests).
struct MetricGuide {
    std::string_view brief;
    std::string_view measures;
    std::string_view ranges;
    std::string_view ranges_source = {};
};
MetricGuide metric_guide(std::string_view key);

}  // namespace vml
