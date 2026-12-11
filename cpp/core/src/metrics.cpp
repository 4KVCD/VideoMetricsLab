#include "vml/metrics.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <map>
#include <stdexcept>

#include "vml/number_format.h"
#include "vml/python_text.h"
#include "vml/translatable.h"

namespace vml {

namespace {

constexpr std::array<Threshold, 6> vmaf_thresholds{{
    {'>', 95.0}, {'>', 90.0}, {'>', 85.0}, {'<', 85.0}, {'<', 80.0}, {'<', 70.0}}};
constexpr std::array<Threshold, 6> psnr_thresholds{{
    {'>', 41.0}, {'>', 38.0}, {'>', 35.0}, {'<', 35.0}, {'<', 34.0}, {'<', 32.0}}};
constexpr std::array<Threshold, 6> ssim_thresholds{{
    {'>', 0.99}, {'>', 0.98}, {'>', 0.97}, {'<', 0.97}, {'<', 0.96}, {'<', 0.95}}};
constexpr std::array<Threshold, 6> xpsnr_thresholds{{
    {'>', 38.0}, {'>', 35.0}, {'>', 33.0}, {'<', 33.0}, {'<', 30.0}, {'<', 27.0}}};
constexpr std::array<Threshold, 6> ssimulacra2_thresholds{{
    {'>', 90.0}, {'>', 80.0}, {'>', 70.0}, {'<', 70.0}, {'<', 50.0}, {'<', 30.0}}};

constexpr FfmpegMetricBinding bool_option(std::string_view name) { return {name, {}}; }
constexpr FfmpegMetricBinding libvmaf_feature(std::string_view name) { return {{}, name}; }

// The smallest width and height VMAF is calculated at: the GPU's VMAF
// engine (vmaf_vulkan) refuses anything smaller, and libvmaf's CPU code
// reads past its pictures under 17 pixels (ADM) or 8 rows (VIF). One limit
// for both, so a video is scored, or refused, alike on either.
constexpr int vmaf_smallest_side = 32;

using enum MetricKind;
using enum MetricDirection;
using enum MetricAggregation;
using enum MetricScorer;

// In the order the app shows them until the user drags a column of the
// Videos table to another place (ordered_metrics, Settings::metric_order):
// Add/remove metrics' General purpose metrics, then its Specialized ones,
// each section in this order. Key "vmaf" is the v0.6.1 family (its
// standard and 4K models), as it always was: saved scores, settings and
// exports keep the key; only the label names the version.
constexpr std::array<MetricDefinition, metric_count> registry{{
    {.key = "vmaf", .label = "VMAF v0.6.1", .short_label = "VMAF v0.6.1", .table_header = "VMAF v0.6.1",
     .axis_label = "VMAF v0.6.1", .decimals = 2, .kind = frame, .direction = higher_is_better,
     .aggregation = arithmetic, .fixed_y_max = 100.0, .thresholds = vmaf_thresholds,
     .scorer = vmaf_model, .looks_around = true, .reads_chroma = false,
     .smallest_side = vmaf_smallest_side, .ffmpeg_binding = bool_option("compute_vmaf"),
     .section = MetricSection::general_purpose},
    {.key = "vmaf_neg", .label = "VMAF NEG", .short_label = "VMAF NEG", .table_header = "VMAF NEG",
     .axis_label = "VMAF NEG", .decimals = 2, .kind = frame, .direction = higher_is_better, .aggregation = arithmetic,
     .fixed_y_max = 100.0, .thresholds = vmaf_thresholds,
     .scorer = vmaf_model, .looks_around = true, .reads_chroma = false,
     .smallest_side = vmaf_smallest_side, .ffmpeg_binding = bool_option("compute_vmaf_neg"),
     .section = MetricSection::general_purpose},
    // Netflix's VMAF v1 models, calculated in the same libvmaf pass. No
    // fixed axis: the 4K/3H model scores up to 110.
    {.key = "vmaf_v1", .label = "VMAF v1", .short_label = "VMAF v1", .table_header = "VMAF v1", .axis_label = "VMAF v1",
     .decimals = 2, .kind = frame, .direction = higher_is_better, .aggregation = arithmetic,
     .thresholds = vmaf_thresholds,
     .scorer = vmaf_model, .looks_around = true, .reads_chroma = true,
     .smallest_side = vmaf_smallest_side, .ffmpeg_binding = bool_option("compute_vmaf_v1"),
     .section = MetricSection::general_purpose},
    // Netflix's HDR VMAF models: both videos converted to ICtCp (PQ) at the
    // model's display size first, then scored as VMAF v1 is (on the GPU, or
    // by libvmaf). PQ videos only.
    {.key = "vmaf_hdr", .label = "HDR VMAF", .short_label = "HDR VMAF", .table_header = "HDR VMAF",
     .axis_label = "HDR VMAF", .decimals = 2, .kind = frame, .direction = higher_is_better, .aggregation = arithmetic,
     .thresholds = vmaf_thresholds,
     .scorer = hdr_vmaf, .looks_around = true, .reads_chroma = true,
     .smallest_side = vmaf_smallest_side, .ffmpeg_binding = bool_option("compute_vmaf_hdr"),
     .section = MetricSection::general_purpose},
    {.key = "psnr", .label = "PSNR", .short_label = "PSNR", .table_header = "PSNR", .axis_label = "PSNR (dB)",
     .decimals = 2, .value_suffix = " dB", .kind = frame, .direction = higher_is_better, .aggregation = arithmetic,
     .thresholds = psnr_thresholds,
     .scorer = libvmaf_or_ffmpeg, .looks_around = false, .reads_chroma = false,
     .smallest_side = 0, .ffmpeg_binding = libvmaf_feature("name=psnr"),
     .section = MetricSection::general_purpose},
    {.key = "ssim", .label = "SSIM", .short_label = "SSIM", .table_header = "SSIM", .axis_label = "SSIM", .decimals = 4,
     .kind = frame, .direction = higher_is_better, .aggregation = arithmetic, .thresholds = ssim_thresholds,
     .scorer = libvmaf_or_ffmpeg, .looks_around = false, .reads_chroma = false,
     .smallest_side = 11, .ffmpeg_binding = libvmaf_feature("name=float_ssim"),
     .section = MetricSection::general_purpose},
    // Infinity for a frame whose luma, all it reads, is the reference's, so
    // averaged its own way (stats.h), as PSNR-HVS-M is below.
    {.key = "xpsnr", .label = "XPSNR", .short_label = "XPSNR", .table_header = "XPSNR", .axis_label = "XPSNR (dB)",
     .decimals = 2, .value_suffix = " dB", .kind = frame, .direction = higher_is_better,
     .aggregation = square_mean_root_db, .thresholds = xpsnr_thresholds,
     .scorer = libvmaf_or_ffmpeg, .looks_around = true, .reads_chroma = false,
     .smallest_side = 0, .ffmpeg_binding = bool_option("compute_xpsnr"),
     .section = MetricSection::general_purpose},
    {.key = "ssimulacra2", .label = "SSIMULACRA2", .short_label = "SSIMULACRA2", .table_header = "SSIMULACRA2",
     .axis_label = "SSIMULACRA2", .decimals = 2, .kind = frame, .direction = higher_is_better,
     .aggregation = arithmetic, .fixed_y_max = 100.0, .thresholds = ssimulacra2_thresholds,
     .scorer = vship_or_cpu, .looks_around = false, .reads_chroma = true,
     .smallest_side = 8,
     .section = MetricSection::general_purpose},
    {.key = "butteraugli", .label = "Butteraugli", .short_label = "Butteraugli", .table_header = "Butteraugli",
     .axis_label = "Butteraugli", .decimals = 4, .kind = frame, .direction = lower_is_better, .aggregation = arithmetic,
     .weak_limit = 2.0,
     .scorer = vship_or_cpu, .looks_around = false, .reads_chroma = true,
     .smallest_side = 8,
     .section = MetricSection::general_purpose},
    // ColorVideoVDP: one score per video in JOD (just-objectionable
    // differences; 10 = no visible difference). GPU only.
    {.key = "cvvdp", .label = "CVVDP", .short_label = "CVVDP", .table_header = "CVVDP", .axis_label = "CVVDP (JOD)",
     .decimals = 3, .kind = sequence, .direction = higher_is_better, .aggregation = arithmetic, .fixed_y_max = 10.0,
     .weak_limit = 9.0,
     .scorer = vship_only, .looks_around = true, .reads_chroma = true,
     .smallest_side = 0,
     .section = MetricSection::general_purpose},
    // PSNR and SSIM of the three planes weighted 6:1:1 ((6 Y + Cb + Cr) / 8),
    // as JVET's common test conditions weigh PSNR and MSU's codec comparisons
    // weigh YUV-SSIM. Scored by the app's own
    // libvmaf-fast only: FFmpeg's filter has no SSIM of the chroma. Chroma
    // needs 11 samples for SSIM's window, so twice that for 4:2:0.
    {.key = "psnr_yuv", .label = "PSNR YUV avg. dB (6:1:1)", .short_label = "PSNR YUV avg. dB",
     .table_header = "PSNR YUV avg. dB (6:1:1)", .axis_label = "PSNR YUV avg. dB", .decimals = 2, .value_suffix = " dB",
     .kind = frame, .direction = higher_is_better, .aggregation = arithmetic, .thresholds = psnr_thresholds,
     .scorer = libvmaf_only, .looks_around = false, .reads_chroma = true,
     .smallest_side = 0, .ffmpeg_binding = bool_option("compute_psnr_yuv")},
    // The planes of PSNR YUV, SSIM YUV, MS-SSIM YUV and PSNR-HVS-M (VMAF
    // YUV's are further down, after it), each after its metric (shown with Add/remove metrics' "Y, U and V of the
    // YUV metrics"), scored in that metric's pass. No thresholds: a chroma
    // plane's PSNR runs far higher than the luma's.
    {.key = "psnr_yuv_y", .label = "PSNR Y", .short_label = "PSNR Y", .table_header = "Y", .axis_label = "PSNR Y (dB)",
     .decimals = 2, .value_suffix = " dB", .kind = frame, .direction = higher_is_better, .aggregation = arithmetic,
     .scorer = libvmaf_only, .looks_around = false, .reads_chroma = true,
     .smallest_side = 0, .ffmpeg_binding = bool_option("compute_psnr_yuv_y"),
     .plane_of = "psnr_yuv", .saved_as = "psnr"},
    {.key = "psnr_yuv_u", .label = "PSNR U", .short_label = "PSNR U", .table_header = "U", .axis_label = "PSNR U (dB)",
     .decimals = 2, .value_suffix = " dB", .kind = frame, .direction = higher_is_better, .aggregation = arithmetic,
     .scorer = libvmaf_only, .looks_around = false, .reads_chroma = true,
     .smallest_side = 0, .ffmpeg_binding = bool_option("compute_psnr_yuv_u"), .plane_of = "psnr_yuv"},
    {.key = "psnr_yuv_v", .label = "PSNR V", .short_label = "PSNR V", .table_header = "V", .axis_label = "PSNR V (dB)",
     .decimals = 2, .value_suffix = " dB", .kind = frame, .direction = higher_is_better, .aggregation = arithmetic,
     .scorer = libvmaf_only, .looks_around = false, .reads_chroma = true,
     .smallest_side = 0, .ffmpeg_binding = bool_option("compute_psnr_yuv_v"), .plane_of = "psnr_yuv"},
    // MSU's YUV-PSNR "avg. MSE" 6:1:1: the three planes' mean squared errors
    // weighted (6 Y + Cb + Cr) / 8 in each frame's value, and averaged over
    // the frames as errors too (MSU's VQMT averages a video's PSNR as its
    // frames' MSE), where PSNR YUV avg. dB averages the dB of planes and
    // frames. From the planes PSNR YUV avg. dB reads, in its pass.
    {.key = "psnr_yuv_mse", .label = "PSNR YUV (6:1:1)", .short_label = "PSNR YUV", .table_header = "PSNR YUV (6:1:1)",
     .axis_label = "PSNR YUV (dB)", .decimals = 2, .value_suffix = " dB", .kind = frame, .direction = higher_is_better,
     .aggregation = mean_error_db, .thresholds = psnr_thresholds,
     .scorer = libvmaf_only, .looks_around = false, .reads_chroma = true,
     .smallest_side = 0, .ffmpeg_binding = bool_option("compute_psnr_yuv_mse"), .has_ceiling = true},
    {.key = "ssim_yuv", .label = "SSIM YUV (6:1:1)", .short_label = "SSIM YUV", .table_header = "SSIM YUV (6:1:1)",
     .axis_label = "SSIM YUV", .decimals = 4, .kind = frame, .direction = higher_is_better, .aggregation = arithmetic,
     .thresholds = ssim_thresholds,
     .scorer = libvmaf_only, .looks_around = false, .reads_chroma = true,
     .smallest_side = 22, .ffmpeg_binding = bool_option("compute_ssim_yuv")},
    {.key = "ssim_yuv_y", .label = "SSIM Y", .short_label = "SSIM Y", .table_header = "Y", .axis_label = "SSIM Y",
     .decimals = 4, .kind = frame, .direction = higher_is_better, .aggregation = arithmetic,
     .scorer = libvmaf_only, .looks_around = false, .reads_chroma = true,
     .smallest_side = 22, .ffmpeg_binding = bool_option("compute_ssim_yuv_y"),
     .plane_of = "ssim_yuv", .saved_as = "ssim"},
    {.key = "ssim_yuv_u", .label = "SSIM U", .short_label = "SSIM U", .table_header = "U", .axis_label = "SSIM U",
     .decimals = 4, .kind = frame, .direction = higher_is_better, .aggregation = arithmetic,
     .scorer = libvmaf_only, .looks_around = false, .reads_chroma = true,
     .smallest_side = 22, .ffmpeg_binding = bool_option("compute_ssim_yuv_u"), .plane_of = "ssim_yuv"},
    {.key = "ssim_yuv_v", .label = "SSIM V", .short_label = "SSIM V", .table_header = "V", .axis_label = "SSIM V",
     .decimals = 4, .kind = frame, .direction = higher_is_better, .aggregation = arithmetic,
     .scorer = libvmaf_only, .looks_around = false, .reads_chroma = true,
     .smallest_side = 22, .ffmpeg_binding = bool_option("compute_ssim_yuv_v"), .plane_of = "ssim_yuv"},
    // Calculated by the app's own libvmaf-fast only (libvmaf_cpu.h), off by
    // default. Their size and bit-depth limits fail the metric alone
    // (cpu_metrics_unfit), not the run, so their smallest side is 0 here.
    // MS-SSIM: SSIM at five scales (Wang et al. 2003); MS-SSIM YUV its planes
    // weighted 6:1:1 as SSIM YUV.
    {.key = "ms_ssim", .label = "MS-SSIM", .short_label = "MS-SSIM", .table_header = "MS-SSIM", .axis_label = "MS-SSIM",
     .decimals = 4, .kind = frame, .direction = higher_is_better, .aggregation = arithmetic,
     .bands_of = "ssim",
     .scorer = libvmaf_or_engine, .route_choice = RouteChoice::ms_ssim, .looks_around = false, .reads_chroma = false,
     .smallest_side = 0, .ffmpeg_binding = bool_option("compute_ms_ssim")},
    {.key = "ms_ssim_yuv", .label = "MS-SSIM YUV (6:1:1)", .short_label = "MS-SSIM YUV",
     .table_header = "MS-SSIM YUV (6:1:1)", .axis_label = "MS-SSIM YUV", .decimals = 4, .kind = frame,
     .direction = higher_is_better, .aggregation = arithmetic,
     .bands_of = "ssim_yuv",
     .scorer = libvmaf_or_engine, .route_choice = RouteChoice::ms_ssim, .looks_around = false, .reads_chroma = true,
     .smallest_side = 0, .ffmpeg_binding = bool_option("compute_ms_ssim_yuv")},
    {.key = "ms_ssim_yuv_y", .label = "MS-SSIM Y", .short_label = "MS-SSIM Y", .table_header = "Y",
     .axis_label = "MS-SSIM Y", .decimals = 4, .kind = frame, .direction = higher_is_better, .aggregation = arithmetic,
     .scorer = libvmaf_or_engine, .route_choice = RouteChoice::ms_ssim, .looks_around = false, .reads_chroma = true,
     .smallest_side = 0, .ffmpeg_binding = bool_option("compute_ms_ssim_yuv_y"),
     .plane_of = "ms_ssim_yuv", .saved_as = "ms_ssim"},
    {.key = "ms_ssim_yuv_u", .label = "MS-SSIM U", .short_label = "MS-SSIM U", .table_header = "U",
     .axis_label = "MS-SSIM U", .decimals = 4, .kind = frame, .direction = higher_is_better, .aggregation = arithmetic,
     .scorer = libvmaf_or_engine, .route_choice = RouteChoice::ms_ssim, .looks_around = false, .reads_chroma = true,
     .smallest_side = 0, .ffmpeg_binding = bool_option("compute_ms_ssim_yuv_u"), .plane_of = "ms_ssim_yuv"},
    {.key = "ms_ssim_yuv_v", .label = "MS-SSIM V", .short_label = "MS-SSIM V", .table_header = "V",
     .axis_label = "MS-SSIM V", .decimals = 4, .kind = frame, .direction = higher_is_better, .aggregation = arithmetic,
     .scorer = libvmaf_or_engine, .route_choice = RouteChoice::ms_ssim, .looks_around = false, .reads_chroma = true,
     .smallest_side = 0, .ffmpeg_binding = bool_option("compute_ms_ssim_yuv_v"), .plane_of = "ms_ssim_yuv"},
    // PSNR-HVS-M (Ponomarenko et al. 2007, Xiph's code): PSNR of the
    // contrast-masked, contrast-sensitivity-weighted DCT error of 8x8 blocks,
    // 0.8 Y + 0.1 Cb + 0.1 Cr in the error (8:1:1, where the YUV metrics
    // above weigh 6:1:1). +infinity for an identical (or fully masked) frame,
    // so averaged as its error.
    {.key = "psnr_hvs", .label = "PSNR-HVS-M (8:1:1)", .short_label = "PSNR-HVS-M",
     .table_header = "PSNR-HVS-M (8:1:1)", .axis_label = "PSNR-HVS-M (dB)", .decimals = 2, .value_suffix = " dB",
     .kind = frame, .direction = higher_is_better, .aggregation = mean_error_db,
     .bands_of = "psnr",
     .scorer = libvmaf_only, .looks_around = false, .reads_chroma = true,
     .smallest_side = 0, .ffmpeg_binding = bool_option("compute_psnr_hvs")},
    {.key = "psnr_hvs_y", .label = "PSNR-HVS-M Y", .short_label = "PSNR-HVS-M Y", .table_header = "Y",
     .axis_label = "PSNR-HVS-M Y (dB)", .decimals = 2, .value_suffix = " dB", .kind = frame,
     .direction = higher_is_better, .aggregation = mean_error_db,
     .scorer = libvmaf_only, .looks_around = false, .reads_chroma = true,
     .smallest_side = 0, .ffmpeg_binding = bool_option("compute_psnr_hvs_y"), .plane_of = "psnr_hvs"},
    {.key = "psnr_hvs_u", .label = "PSNR-HVS-M U", .short_label = "PSNR-HVS-M U", .table_header = "U",
     .axis_label = "PSNR-HVS-M U (dB)", .decimals = 2, .value_suffix = " dB", .kind = frame,
     .direction = higher_is_better, .aggregation = mean_error_db,
     .scorer = libvmaf_only, .looks_around = false, .reads_chroma = true,
     .smallest_side = 0, .ffmpeg_binding = bool_option("compute_psnr_hvs_u"), .plane_of = "psnr_hvs"},
    {.key = "psnr_hvs_v", .label = "PSNR-HVS-M V", .short_label = "PSNR-HVS-M V", .table_header = "V",
     .axis_label = "PSNR-HVS-M V (dB)", .decimals = 2, .value_suffix = " dB", .kind = frame,
     .direction = higher_is_better, .aggregation = mean_error_db,
     .scorer = libvmaf_only, .looks_around = false, .reads_chroma = true,
     .smallest_side = 0, .ffmpeg_binding = bool_option("compute_psnr_hvs_v"), .plane_of = "psnr_hvs"},
    // CAMBI: Netflix's banding of the test video alone (0 none, about 5
    // annoying, 24 the most Netflix has seen; libvmaf clips at 1000).
    {.key = "cambi", .label = "CAMBI", .short_label = "CAMBI", .table_header = "CAMBI", .axis_label = "CAMBI",
     .decimals = 3, .kind = frame, .direction = lower_is_better, .aggregation = arithmetic,
     .weak_limit = 5.0,
     .scorer = libvmaf_or_engine, .route_choice = RouteChoice::cambi, .looks_around = false, .reads_chroma = false,
     .reads_reference = false, .smallest_side = 0, .ffmpeg_binding = bool_option("compute_cambi")},
    // CIEDE2000: the mean color difference ΔE00 of the frame's pixels
    // (0 identical, about 1 just noticeable).
    {.key = "ciede2000", .label = "CIEDE2000 (ΔE)", .short_label = "CIEDE2000", .table_header = "CIEDE2000 (ΔE)",
     .axis_label = "CIEDE2000 (ΔE)", .decimals = 3, .kind = frame, .direction = lower_is_better,
     .aggregation = arithmetic,
     .weak_limit = 2.0,
     .scorer = libvmaf_or_engine, .route_choice = RouteChoice::ciede2000, .looks_around = false, .reads_chroma = true,
     .smallest_side = 0, .ffmpeg_binding = bool_option("compute_ciede2000")},
    // MSU's YUV-VMAF: (6 Y + U + V) / 8 of the run's VMAF model applied to
    // each plane as to a luma plane. Y is the run's VMAF (asking for VMAF YUV
    // turns VMAF on: with_metric_inputs); U and V are scored as the app's CPU
    // metrics are (chroma_vmaf.h), and the job combines the three
    // (JobRun::merged). Chroma planes under VMAF's smallest side fail the
    // metric alone (cpu_metrics_unfit).
    {.key = "vmaf_yuv", .label = "VMAF YUV (6:1:1)", .short_label = "VMAF YUV", .table_header = "VMAF YUV (6:1:1)",
     .axis_label = "VMAF YUV", .decimals = 2, .kind = frame, .direction = higher_is_better, .aggregation = arithmetic,
     .fixed_y_max = 100.0, .thresholds = vmaf_thresholds,
     .scorer = vmaf_of_planes, .looks_around = false, .reads_chroma = true,
     .smallest_side = 0, .ffmpeg_binding = bool_option("compute_vmaf_yuv")},
    {.key = "vmaf_yuv_y", .label = "VMAF Y", .short_label = "VMAF Y", .table_header = "Y", .axis_label = "VMAF Y",
     .decimals = 2, .kind = frame, .direction = higher_is_better, .aggregation = arithmetic, .fixed_y_max = 100.0,
     .scorer = vmaf_of_planes, .looks_around = false, .reads_chroma = true,
     .smallest_side = 0, .ffmpeg_binding = bool_option("compute_vmaf_yuv_y"),
     .plane_of = "vmaf_yuv", .saved_as = "vmaf"},
    {.key = "vmaf_yuv_u", .label = "VMAF U", .short_label = "VMAF U", .table_header = "U", .axis_label = "VMAF U",
     .decimals = 2, .kind = frame, .direction = higher_is_better, .aggregation = arithmetic, .fixed_y_max = 100.0,
     .scorer = vmaf_of_planes, .looks_around = true, .reads_chroma = true,
     .smallest_side = 0, .ffmpeg_binding = bool_option("compute_vmaf_yuv_u"), .plane_of = "vmaf_yuv"},
    {.key = "vmaf_yuv_v", .label = "VMAF V", .short_label = "VMAF V", .table_header = "V", .axis_label = "VMAF V",
     .decimals = 2, .kind = frame, .direction = higher_is_better, .aggregation = arithmetic, .fixed_y_max = 100.0,
     .scorer = vmaf_of_planes, .looks_around = true, .reads_chroma = true,
     .smallest_side = 0, .ffmpeg_binding = bool_option("compute_vmaf_yuv_v"), .plane_of = "vmaf_yuv"},
}};

}  // namespace

std::string MetricDefinition::format_value(std::optional<double> value) const {
    if (!value || std::isnan(*value)) {
        return "—";
    }
    if (std::isinf(*value)) {
        return *value > 0 ? "∞" : "−∞";  // U+2212, the minus sign, as the app shows it
    }
    return format_fixed(*value, decimals);
}

std::string MetricDefinition::format_delta(std::optional<double> value) const {
    if (!value || std::isnan(*value)) {
        return "—";
    }
    if (std::isinf(*value)) {
        return *value > 0 ? "+∞" : "−∞";
    }
    return (std::signbit(*value) ? "" : "+") + format_fixed(*value, decimals);
}

std::vector<ScoreMark> MetricDefinition::best_and_worst(const std::vector<std::optional<double>>& scores) const {
    std::vector<ScoreMark> marks(scores.size(), ScoreMark::none);
    std::vector<std::size_t> order;  // the videos with a score, lowest first (equal ones in their order)
    for (std::size_t index = 0; index < scores.size(); ++index) {
        if (scores[index] && !std::isnan(*scores[index])) {
            order.push_back(index);
        }
    }
    if (order.size() < 2) {
        return marks;
    }
    std::stable_sort(order.begin(), order.end(),
                     [&scores](std::size_t a, std::size_t b) { return *scores[a] < *scores[b]; });
    const bool lowest_best = direction == MetricDirection::lower_is_better;
    const std::string best = format_value(scores[lowest_best ? order.front() : order.back()]);
    const std::string worst = format_value(scores[lowest_best ? order.back() : order.front()]);
    if (best == worst) {
        return marks;
    }
    for (const std::size_t index : order) {
        const std::string shown = format_value(scores[index]);
        marks[index] = shown == best ? ScoreMark::best : shown == worst ? ScoreMark::worst : ScoreMark::none;
    }
    return marks;
}

std::span<const MetricDefinition> metrics() { return registry; }

std::vector<const MetricDefinition*> ordered_metrics(const std::vector<std::string>& order) {
    std::vector<const MetricDefinition*> leading;  // the metrics that are not planes, in the user's order
    for (const std::string& key : order) {
        const MetricDefinition* metric = find_metric(key);
        if (metric != nullptr && !metric->is_plane() &&
            std::find(leading.begin(), leading.end(), metric) == leading.end()) {
            leading.push_back(metric);
        }
    }
    for (const MetricDefinition& metric : registry) {
        if (!metric.is_plane() && std::find(leading.begin(), leading.end(), &metric) == leading.end()) {
            leading.push_back(&metric);
        }
    }
    std::vector<const MetricDefinition*> ordered;
    ordered.reserve(registry.size());
    for (const MetricDefinition* metric : leading) {
        ordered.push_back(metric);
        for (const MetricDefinition& plane : registry) {
            if (plane.plane_of == metric->key) {
                ordered.push_back(&plane);
            }
        }
    }
    return ordered;
}

std::vector<std::string> in_metric_order(const std::vector<std::string>& keys) {
    std::vector<std::string> ordered;
    for (const MetricDefinition& metric : registry) {
        if (std::find(keys.begin(), keys.end(), metric.key) != keys.end()) {
            ordered.emplace_back(metric.key);
        }
    }
    for (const std::string& key : keys) {
        if (std::find(ordered.begin(), ordered.end(), key) == ordered.end()) {
            ordered.push_back(key);
        }
    }
    return ordered;
}

const MetricDefinition* find_metric(std::string_view key) {
    for (const MetricDefinition& metric : registry) {
        if (metric.key == key) {
            return &metric;
        }
    }
    return nullptr;
}

const MetricDefinition& metric_definition(std::string_view key) {
    if (const MetricDefinition* metric = find_metric(key)) {
        return *metric;
    }
    throw std::out_of_range("unknown metric: " + std::string(key));
}

std::string_view scored_by(std::string_view key) {
    const MetricDefinition& metric = metric_definition(key);
    return metric.is_plane() ? metric.plane_of : metric.key;
}

std::optional<MetricScorer> scorer_of(std::string_view key) {
    const MetricDefinition* metric = find_metric(key);
    return metric != nullptr ? std::optional(metric->scorer) : std::nullopt;
}

bool uses_vmaf_model(std::string_view key) {
    return key == "vmaf" || metric_definition(key).scorer == vmaf_of_planes;
}

bool is_vmaf_model_key(std::string_view key) { return scorer_of(key) == vmaf_model; }

bool has_vmaf_model_key(const std::vector<std::string>& keys) {
    return std::any_of(keys.begin(), keys.end(), [](const std::string& key) { return is_vmaf_model_key(key); });
}

bool scored_in_app(std::string_view key) {
    const MetricScorer scorer = metric_definition(key).scorer;
    return scorer == libvmaf_only || scorer == libvmaf_or_engine || scorer == vmaf_of_planes;
}

std::vector<std::string> with_planes(std::vector<std::string> keys) {
    const std::vector<std::string> asked = keys;
    for (const MetricDefinition& metric : metrics()) {
        const std::string key(metric.key);
        if (metric.is_plane() && std::find(asked.begin(), asked.end(), metric.plane_of) != asked.end() &&
            std::find(asked.begin(), asked.end(), key) == asked.end()) {
            keys.push_back(key);
        }
    }
    return keys;
}

std::string_view saved_as(std::string_view key) {
    const MetricDefinition* metric = find_metric(key);
    return metric != nullptr && !metric->saved_as.empty() ? metric->saved_as : key;
}

std::vector<std::string> with_metric_inputs(std::vector<std::string> keys) {
    const auto has = [&keys](std::string_view key) { return std::find(keys.begin(), keys.end(), key) != keys.end(); };
    if ((has("vmaf_yuv") || has("vmaf_yuv_y")) && !has("vmaf")) {
        keys.insert(keys.begin(), "vmaf");  // first in the registry
    }
    return keys;
}

std::optional<std::string> too_small_problem(const std::vector<std::string>& keys, int width, int height) {
    // The metrics the pictures are too small for, by the size each needs,
    // largest first: "VMAF v0.6.1 and VMAF NEG (at least 32x32); SSIM (...)".
    std::map<int, std::vector<std::string_view>, std::greater<>> refused;
    for (const std::string& key : keys) {
        const MetricDefinition& metric = metric_definition(key);
        if (width < metric.smallest_side || height < metric.smallest_side) {
            refused[metric.smallest_side].push_back(metric.label);
        }
    }
    if (refused.empty()) {
        return std::nullopt;
    }
    std::vector<std::string> needs;
    for (const auto& [side, labels] : refused) {
        const std::string size = std::to_string(side);
        needs.push_back(join(labels, " and ") + " (at least " + size + "x" + size + ")");
    }
    return "The compared pictures, " + std::to_string(width) + "x" + std::to_string(height) +
           ", are too small for " + join(needs, "; ") + ".";
}

namespace {

// The app's bands (the thresholds above) in words: the edges Metric Graphs'
// statistics count frames past.
constexpr const char* vmaf_ranges = N_("VideoMetricsLab's bands: above 95 hard to tell apart, 90 to 95 very good, 85 to 90 good, 80 to 85 some loss, 70 to 80 visible loss, below 70 poor.");
constexpr const char* psnr_ranges = N_("VideoMetricsLab's bands: above 41 dB excellent, 38 to 41 very good, 35 to 38 good, 34 to 35 some loss, 32 to 34 visible loss, below 32 poor.");
constexpr const char* ssim_ranges = N_("VideoMetricsLab's bands: above 0.99 excellent, 0.98 to 0.99 very good, 0.97 to 0.98 good, 0.96 to 0.97 some loss, 0.95 to 0.96 visible loss, below 0.95 poor.");

// Each listed metric's guide (metric_guide), by key.
struct KeyedGuide {
    std::string_view key;
    MetricGuide guide;
};
const std::array<KeyedGuide, 19> guides{{
    {"vmaf",
     {N_("Netflix's score, trained on viewers"),
      N_("Netflix's VMAF: how viewers would rate the test video against the reference, by a model trained on their ratings. 0 to 100, higher is better."),
      vmaf_ranges, "the app's VMAF bands, vmaf_thresholds above"}},
    {"vmaf_neg",
     {N_("VMAF without credit for sharpening"),
      N_("VMAF without the credit it gives sharpening and contrast boosts (No Enhancement Gain), so it runs a few points below VMAF where an encoder or filter sharpens. 0 to 100, higher is better."),
      vmaf_ranges, "the app's VMAF bands, vmaf_thresholds above"}},
    {"vmaf_v1",
     {N_("Netflix's newer VMAF models"),
      N_("Netflix's VMAF v1 models, calculated in the same pass as VMAF v0.6.1. 0 to 100 (the 4K model up to 110), higher is better."),
      vmaf_ranges, "the app's VMAF bands, vmaf_thresholds above"}},
    {"vmaf_hdr",
     {N_("VMAF of HDR10 video"),
      N_("Netflix's HDR VMAF: both videos converted to ICtCp (PQ), then scored as VMAF v1 is. PQ (HDR10) videos only: another video fails HDR VMAF alone, with the reason. Higher is better."),
      vmaf_ranges, "the app's VMAF bands, vmaf_thresholds above"}},
    {"psnr",
     {N_("pixel error of the brightness, in dB"),
      N_("Peak signal-to-noise ratio of the luma (Y) plane: the pixels' mean squared error, in dB. Higher is better."),
      psnr_ranges, "the app's PSNR bands, psnr_thresholds above"}},
    {"ssim",
     {N_("structure kept, of the brightness"),
      N_("Structural similarity of the luma (Y) plane: how much of the pictures' local structure, contrast and brightness is kept. Up to 1, higher is better."),
      ssim_ranges, "the app's SSIM bands, ssim_thresholds above"}},
    {"psnr_yuv",
     {N_("PSNR with color, averaging dB as JVET does"),
      N_("(6 x Y + Cb + Cr) / 8 of the three planes' PSNR, averaged over the frames in dB, as JVET's common test conditions weigh it. A little above PSNR YUV (6:1:1), which averages the errors. In dB, higher is better."),
      psnr_ranges, "the app's PSNR bands, psnr_thresholds above"}},
    {"psnr_yuv_mse",
     {N_("PSNR with color, averaging errors as MSU does"),
      N_("PSNR of the three planes' squared errors weighted (6 x Y + Cb + Cr) / 8 and averaged over the frames before turning into dB, as MSU's codec comparisons report YUV-PSNR (avg. MSE). A little below PSNR YUV avg. dB, more so where a few frames or one plane are much worse. In dB, higher is better."),
      psnr_ranges, "the app's PSNR bands, psnr_thresholds above"}},
    {"ssim_yuv",
     {N_("SSIM with color, as MSU weighs it"),
      N_("(6 x Y + Cb + Cr) / 8 of the three planes' SSIM, as MSU's codec comparisons weigh YUV-SSIM. Up to 1, higher is better."),
      ssim_ranges, "the app's SSIM bands, ssim_thresholds above"}},
    {"xpsnr",
     {N_("PSNR weighted by how visible errors are"),
      N_("Extended perceptually weighted PSNR (XPSNR) of the luma (Y) plane: each block's error weighted by how visible it is. In dB, higher is better."),
      N_("VideoMetricsLab's bands: above 38 dB excellent, 35 to 38 very good, 33 to 35 good, 30 to 33 some loss, 27 to 30 visible loss, below 27 poor."),
      "the app's XPSNR bands, xpsnr_thresholds above"}},
    {"ms_ssim",
     {N_("SSIM at five scales, as MSU reports it"),
      N_("SSIM of the luma (Y) plane at five scales (Wang et al. 2003), as MSU's codec comparisons report it. Up to 1, higher is better."),
      {}}},
    {"ms_ssim_yuv",
     {N_("MS-SSIM with color"),
      N_("(6 x Y + Cb + Cr) / 8 of the three planes' MS-SSIM, as SSIM YUV weighs them. Up to 1, higher is better."),
      {}}},
    {"psnr_hvs",
     {N_("PSNR weighted by the eye, as Xiph reports it"),
      N_("PSNR of the 8x8 blocks' error weighted by the eye's sensitivity to contrast and its masking (Ponomarenko et al. 2007), of 0.8 Y + 0.1 Cb + 0.1 Cr, as Xiph's codec tests report it. In dB, higher is better."),
      {}}},
    {"cambi",
     {N_("banding in the test video"),
      N_("Netflix's banding score of the test video alone, without the reference. Lower is better."),
      N_("Netflix's scale: 0 is no banding, about 5 starts to annoy, and 24 is the most Netflix has seen."),
      "Netflix's CAMBI scale, as the user guide and the registry's CAMBI entry give it"}},
    {"ciede2000",
     {N_("color difference"),
      N_("The mean color difference (CIEDE2000 ΔE) of the pixels. Lower is better."),
      N_("CIEDE2000's scale: 0 is identical, and about 1 is just noticeable."),
      "the CIEDE2000 (ΔE00) scale, as the user guide and the registry's CIEDE2000 entry give it"}},
    {"vmaf_yuv",
     {N_("VMAF with color, as MSU reports it"),
      N_("(6 x Y + U + V) / 8 of VMAF's model applied to each plane, as MSU's codec comparisons report YUV-VMAF. Its Y is the VMAF score, so VMAF is calculated with it. 0 to 100, higher is better."),
      vmaf_ranges, "the app's VMAF bands, vmaf_thresholds above"}},
    {"ssimulacra2",
     {N_("JPEG XL's perceptual score"),
      N_("SSIMULACRA2, from the JPEG XL project: a perceptual score of the structure, color and edge errors at several scales. 100 is identical, higher is better."),
      N_("VideoMetricsLab's bands are at 90, 80, 70, 50 and 30; the JPEG XL project calls 90 very high quality (hard to tell from the original side by side), 70 high, 50 medium and 30 low."),
      "the app's SSIMULACRA2 bands, ssimulacra2_thresholds above; the words: libjxl's tools/ssimulacra2 README"}},
    {"butteraugli",
     {N_("JPEG XL's visible-difference model"),
      N_("Butteraugli, from the JPEG XL project: how visible the differences are, by a model of the eye. VideoMetricsLab shows its 3-norm, a mean of the frame's differences that weighs the larger ones more, not their maximum. 0 is identical, lower is better."),
      {}}},
    {"cvvdp",
     {N_("visible difference on your display"),
      N_("ColorVideoVDP: how visible the difference is to a viewer of the display chosen (CVVDP display), over the whole video. One score per video, in JOD (just-objectionable differences), higher is better."),
      N_("Its authors' scale: 10 means no visible difference, and one JOD lower means 75% of viewers would pick the better video."),
      "ColorVideoVDP's JOD scale (Mantiuk et al. 2024), as the app's CVVDP score tooltip gives it"}},
}};

}  // namespace

MetricSection section_of(std::string_view key) { return metric_definition(scored_by(key)).section; }

std::vector<std::string_view> metrics_in(MetricSection section) {
    std::vector<std::string_view> keys;
    for (const MetricDefinition& metric : registry) {
        if (!metric.is_plane() && section_of(metric.key) == section) {
            keys.push_back(metric.key);
        }
    }
    return keys;
}

std::vector<std::string> metrics_hidden_at_first() {
    const std::vector<std::string_view> keys = metrics_in(MetricSection::specialized);
    return {keys.begin(), keys.end()};
}

MetricGuide metric_guide(std::string_view key) {
    const std::string_view metric = scored_by(key);
    for (const KeyedGuide& item : guides) {
        if (item.key == metric) {
            return item.guide;
        }
    }
    return {};
}

std::string metric_labels(const std::vector<std::string>& keys, std::string_view separator) {
    std::vector<std::string_view> labels;
    labels.reserve(keys.size());
    for (const std::string& key : keys) {
        labels.push_back(metric_definition(key).label);
    }
    return join(labels, separator);
}

}  // namespace vml
