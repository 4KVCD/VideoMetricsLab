// The metrics VideoMetricsLab supports: each one's key, labels, number
// format, direction, way of averaging and score bands. A port of
// vmaf_app/core/metrics.py; the registry's order is the order the app shows
// the metrics in.
#pragma once

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace vml {

// Whether a metric scores each frame or the whole video.
enum class MetricKind { frame, sequence };

// Whether a higher or a lower score is better.
enum class MetricDirection { higher_is_better, lower_is_better };

// How a metric's per-frame scores become one number for the video
// (aggregate_scores in stats.h).
// The two in decibels average the frames' errors, so an identical frame
// (+infinity) adds no error: XPSNR's -20 log10(mean(10^(-dB / 20))), as
// FFmpeg's xpsnr filter averages, and PSNR-HVS-M's -10 log10(mean(10^(-dB / 10))),
// as Daala's tool averages its error.
enum class MetricAggregation { arithmetic, square_mean_root_db, mean_error_db };

// A score band, such as "> 95": the frames scoring above (comparison '>')
// or below ('<') the value.
struct Threshold {
    char comparison;
    double value;
};

// A score's place among the test videos' (MetricDefinition::best_and_worst).
enum class ScoreMark { none, best, worst };

// How an FFmpeg metric is switched on in a run's options: by an on/off
// option, or by a libvmaf feature. One of the two is set.
struct FfmpegMetricBinding {
    std::string_view bool_option;
    std::string_view libvmaf_feature;
};

// What can score a metric. Whether a run scores it on the GPU depends too on its options, its videos and what the GPU's
// checks answered (plan_tasks, plan_routing.cpp).
enum class MetricScorer {
    vmaf_model,         // VMAF and NEG: the Vulkan engine or libvmaf's CUDA code; VMAF v1: the engine. Else libvmaf
    hdr_vmaf,           // HDR VMAF: libvmaf, its features on the Vulkan engine where it can
    vmaf_of_planes,     // VMAF YUV, made of VMAF (its Y) and its U and V, which the engine or libvmaf scores
    libvmaf_or_ffmpeg,  // the app's libvmaf on the CPU, or FFmpeg's filters
    libvmaf_only,       // the app's libvmaf, on the CPU
    libvmaf_or_engine,  // the app's libvmaf on the CPU, or the Vulkan engine (gpu_metrics_of)
    vship_or_cpu,       // Vship on the GPU, or the app's own engines on the CPU
    vship_only,         // Vship, on the GPU
};

// The GPU/CPU choice a metric follows (VmafOptions::on_gpu_chosen): VMAF's, or one of its own (metric_gpu_routes).
enum class RouteChoice { vmaf, cambi, ciede2000, ms_ssim };

// The two sections Add/remove metrics and Settings > Metrics list the metrics in.
enum class MetricSection { general_purpose, specialized };

// The default of a field every entry of the registry must give. The registry is constexpr and this conversion is not, so
// an entry that leaves such a field out does not compile, where 0 or false would pass unseen.
struct MustBeGiven {
    template <typename T>
    operator T() const;  // never defined
};

// One metric, an entry of the registry in metrics.cpp. docs/ADDING_A_METRIC.md says what else a new one needs.
struct MetricDefinition {
    std::string_view key = MustBeGiven();  // as saved in results, settings and exports
    std::string_view label = MustBeGiven();
    std::string_view short_label = MustBeGiven();
    std::string_view table_header = MustBeGiven();
    std::string_view axis_label = MustBeGiven();
    int decimals = MustBeGiven();        // the precision scores are shown at
    std::string_view value_suffix = {};  // such as " dB"
    MetricKind kind = MustBeGiven();
    MetricDirection direction = MustBeGiven();
    MetricAggregation aggregation = MustBeGiven();
    std::optional<double> fixed_y_max = {};  // the graph's fixed top, if it has one
    std::span<const Threshold> thresholds = {};
    // Where Weak segments' condition starts (default_weak_condition) for a metric without bands of its own: the metric
    // on whose scale it runs and whose bands it takes, or a score of its own. CAMBI's banding is seen from about 5 (of
    // 24), Butteraugli's and CIEDE2000's differences from about 2; CVVDP's 10 JOD is no visible difference.
    std::string_view bands_of = {};
    std::optional<double> weak_limit = {};
    MetricScorer scorer = MustBeGiven();  // a plane's: its metric's
    RouteChoice route_choice = RouteChoice::vmaf;
    // Whether its score of a frame reads the frames around it, as VMAF's motion and XPSNR do: a range's run then
    // decodes those too (run_range), without which the range's first scores are wrong. Not VMAF YUV and its Y, made
    // from others' scores.
    bool looks_around = MustBeGiven();
    bool reads_chroma = MustBeGiven();  // whether its pass reads the U and V planes; a plane's: its metric's
    // False for CAMBI, which scores the test picture by itself: the engine is given no reference for it alone.
    bool reads_reference = true;
    // The smallest width and height the metric gives a real score at (0:
    // any); smaller pictures are refused (too_small_problem). SSIM's 11x11
    // window, SSIMULACRA2's and Butteraugli's 8x8 (libjxl's own tool refuses
    // less; its library and Vship give a perfect score there).
    int smallest_side = MustBeGiven();
    std::optional<FfmpegMetricBinding> ffmpeg_binding = {};  // every metric's but Vship's
    // One plane of a metric of the three planes (PSNR YUV, SSIM YUV, MS-SSIM
    // YUV, PSNR-HVS-M, VMAF YUV): that metric's key; empty for every other metric. A
    // plane is scored in its metric's pass, and is shown, saved and exported
    // as a metric of its own.
    std::string_view plane_of = {};
    // Of a Y plane that is another metric's score: that metric, whose saved file holds it (saved_as).
    std::string_view saved_as = {};
    // Averaged in decibels of its error, but never infinite: PSNR YUV
    // (6:1:1) is made of the planes' PSNRs, which libvmaf stops at 6 x bits
    // + 12 dB.
    bool has_ceiling = false;
    // General purpose only where the maintainer agrees (metrics_hidden_at_first). A plane is in its metric's
    // (section_of).
    MetricSection section = MetricSection::specialized;

    bool is_plane() const { return !plane_of.empty(); }
    // Whether the metric is switched on by an option of its own (bool_option; MetricSwitches).
    bool has_switch() const { return ffmpeg_binding && !ffmpeg_binding->bool_option.empty(); }

    // A score as shown: at the metric's precision, infinity as a sign, and
    // no value (or NaN) as a dash.
    std::string format_value(std::optional<double> value) const;
    // A difference between two scores as shown: with its sign, at the
    // metric's precision.
    std::string format_delta(std::optional<double> value) const;

    // Each of `scores` (one per video; none where a video has none) marked
    // best, worst or neither, by the metric's direction. Scores are compared
    // as shown (format_value), so scores that show the same number are
    // equally best or worst. With fewer than two to compare, or all showing
    // the same, there is neither.
    std::vector<ScoreMark> best_and_worst(const std::vector<std::optional<double>>& scores) const;

    // Whether a frame's score can be +infinity (no difference found): the
    // metrics averaged in decibels of their error, XPSNR and PSNR-HVS-M, but
    // one with a ceiling.
    bool can_be_infinite() const { return aggregation != MetricAggregation::arithmetic && !has_ceiling; }
};

// How many metrics metrics() holds.
inline constexpr std::size_t metric_count = 34;

// Every metric, in the order the app shows them until the user orders them
// (ordered_metrics): Add/remove metrics' General purpose, then Specialized.
std::span<const MetricDefinition> metrics();

// Every metric in the user's order (Settings::metric_order, keys of metrics
// that are not planes): those of `order` first, then any it lacks (a metric
// added since, or an empty order) in metrics()' order; each plane right
// after its metric. Unknown keys, planes and repeats in `order` are skipped.
std::vector<const MetricDefinition*> ordered_metrics(const std::vector<std::string>& order);

// `keys`, each once, in metrics()' order, then those this build does not know
// (a newer version's, in a saved score or a run file) in their own.
std::vector<std::string> in_metric_order(const std::vector<std::string>& keys);

// The metric with this key, or nullptr if there is none.
const MetricDefinition* find_metric(std::string_view key);

// The metric with this key. Throws std::out_of_range for an unknown key.
const MetricDefinition& metric_definition(std::string_view key);

// What scores `key` (MetricDefinition::scorer); none for an unknown key, as a saved file may hold.
std::optional<MetricScorer> scorer_of(std::string_view key);

// The metric whose pass scores `key`: a plane's metric (plane_of), or the
// metric itself. Throws std::out_of_range for an unknown key.
std::string_view scored_by(std::string_view key);

// Whether `key` is scored with the run's VMAF model, VMAF's own: VMAF, and
// VMAF YUV with its planes (chroma_vmaf.h). Their saved scores are kept by
// the same model choice.
bool uses_vmaf_model(std::string_view key);

// Whether `key` is a score a VMAF model makes: VMAF v0.6.1 ("vmaf"), NEG
// or v1. Unlike uses_vmaf_model (the run's VMAF model choice), NEG and v1
// count, and VMAF YUV does not.
bool is_vmaf_model_key(std::string_view key);
// Whether any of `keys` is (is_vmaf_model_key).
bool has_vmaf_model_key(const std::vector<std::string>& keys);

// Whether `key` is one of the metrics the app's libvmaf-fast alone scores
// (libvmaf_cpu.h), never FFmpeg's filters, or a plane of one: the 6:1:1
// metrics (PSNR YUV, SSIM YUV: FFmpeg's filters have no SSIM of the chroma
// planes), MS-SSIM, MS-SSIM YUV, PSNR-HVS-M, CAMBI, CIEDE2000 and VMAF YUV.
// Throws std::out_of_range for an unknown key.
bool scored_in_app(std::string_view key);

// `keys` (in the registry's order) with the metrics those made from others
// need: VMAF for VMAF YUV and its Y, which are made from VMAF's score.
std::vector<std::string> with_metric_inputs(std::vector<std::string> keys);

// `keys` with the planes (MetricDefinition::plane_of) of each metric among
// them that has planes, added after the rest: a run that calculates PSNR YUV
// calculates its Y, U and V with it, and saves them all, so that showing
// them later needs no run (plan_tasks).
std::vector<std::string> with_planes(std::vector<std::string> keys);

// The metric whose saved file holds `key`'s scores: a YUV metric's Y plane
// is the same score as the metric of the luma alone (PSNR YUV's Y is PSNR,
// SSIM YUV's is SSIM, MS-SSIM YUV's is MS-SSIM, VMAF YUV's is VMAF), saved
// once for both (metric_cache); `key` itself for any other.
std::string_view saved_as(std::string_view key);

// Why pictures compared at `width` x `height` cannot be scored with the
// metrics of `keys`, naming those they are too small for and the size each
// needs (MetricDefinition::smallest_side); nothing when all can be.
std::optional<std::string> too_small_problem(const std::vector<std::string>& keys, int width, int height);

// The metrics' labels with `separator` between them: "VMAF v0.6.1, PSNR".
std::string metric_labels(const std::vector<std::string>& keys, std::string_view separator = ", ");

// The metrics most users do not need at first, in the registry's order: the
// Specialized ones (MetricDefinition::section), the weightings, color and
// banding metrics that codec comparisons such as JVET's, MSU's and Xiph's
// report. New settings start with them ticked but hidden
// (Settings::hidden_metrics), so showing one is enough to calculate it. HDR
// VMAF is General purpose, shown but unticked at first
// (Settings::default_compute_vmaf_hdr).
std::vector<std::string> metrics_hidden_at_first();

// A metric's section; a plane's is its metric's.
MetricSection section_of(std::string_view key);

// The metrics a section lists, in the registry's order: every metric but the
// planes, which come with their metric (Settings::show_yuv_planes).
std::vector<std::string_view> metrics_in(MetricSection section);

// What the window says of a metric, in English (N_(): the window translates
// it): a few words beside its name in Add/remove metrics and Settings >
// Metrics; then, for its tooltip, what it measures, its unit and which way
// is better; and its broad ranges only where they have a source: the app's
// own bands (its thresholds; the YUV metrics' are PSNR's and SSIM's) or the
// metric's authors' published scale, else empty. `ranges_source` names that
// source (not shown; for review and AddingAMetric.EveryMetricHasWhatItNeeds),
// empty with no ranges. A plane has its metric's.
struct MetricGuide {
    std::string_view brief;
    std::string_view measures;
    std::string_view ranges;
    std::string_view ranges_source = {};
};
MetricGuide metric_guide(std::string_view key);

}  // namespace vml
