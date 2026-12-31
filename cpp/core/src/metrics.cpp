#include "vml/metrics.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <map>
#include <stdexcept>

#include "vml/append.h"
#include "vml/number_format.h"
#include "vml/python_text.h"
#include "vml/translatable.h"

namespace vml {

namespace {

constexpr std::array<Threshold, 5> vmaf_thresholds{{
    {'>', 95.0}, {'>', 90.0}, {'<', 85.0}, {'<', 80.0}, {'<', 70.0}}};
constexpr std::array<Threshold, 5> psnr_thresholds{{
    {'>', 41.0}, {'>', 38.0}, {'<', 35.0}, {'<', 34.0}, {'<', 32.0}}};
constexpr std::array<Threshold, 5> ssim_thresholds{{
    {'>', 0.99}, {'>', 0.98}, {'<', 0.97}, {'<', 0.96}, {'<', 0.95}}};
constexpr std::array<Threshold, 5> xpsnr_thresholds{{
    {'>', 38.0}, {'>', 35.0}, {'<', 33.0}, {'<', 30.0}, {'<', 27.0}}};
constexpr std::array<Threshold, 5> ssimulacra2_thresholds{{
    {'>', 90.0}, {'>', 80.0}, {'<', 70.0}, {'<', 50.0}, {'<', 30.0}}};
constexpr std::array<Threshold, 5> butteraugli_thresholds{{
    {'<', 0.5}, {'<', 1.0}, {'>', 2.0}, {'>', 3.0}, {'>', 5.0}}};
constexpr std::array<Threshold, 5> cvvdp_thresholds{{
    {'>', 9.5}, {'<', 9.0}, {'<', 8.5}, {'<', 8.0}, {'<', 7.0}}};
constexpr std::array<Threshold, 5> cambi_thresholds{{
    {'<', 1.0}, {'<', 2.0}, {'>', 5.0}, {'>', 10.0}, {'>', 15.0}}};
constexpr std::array<Threshold, 5> ciede2000_thresholds{{
    {'<', 0.5}, {'<', 1.0}, {'>', 2.0}, {'>', 3.0}, {'>', 5.0}}};

constexpr FfmpegMetricBinding bool_option(std::string_view name, std::string_view feature = {}) {
    return {name, feature};
}

// Minimum dimension for VMAF (matches vmaf_vulkan's limit and avoids libvmaf CPU over-reads below 17 px / 8 rows).
constexpr int vmaf_smallest_side = 32;

using enum MetricKind;
using enum MetricDirection;
using enum MetricAggregation;
using enum MetricScorer;

// Default metric registry order: General purpose metrics followed by Specialized metrics.
// Key "vmaf" is retained for v0.6.1 compatibility in saved caches, settings, and exports.
constexpr std::array<MetricDefinition, metric_count> registry{{
    {.key = "vmaf", .label = "VMAF v0.6.1", .short_label = "VMAF v0.6.1", .table_header = "VMAF v0.6.1",
     .axis_label = "VMAF v0.6.1", .decimals = 2, .kind = frame, .direction = higher_is_better,
     .aggregation = arithmetic, .fixed_y_max = 100.0, .thresholds = vmaf_thresholds,
     .scorer = vmaf_model, .looks_around = true, .reads_chroma = false,
     .smallest_side = vmaf_smallest_side, .ffmpeg_binding = bool_option("compute_vmaf"), .has_harmonic_mean = true,
     .section = MetricSection::general_purpose, .gpu_weight = 20, .gpu_memory_mb = 380},
    {.key = "vmaf_neg", .label = "VMAF NEG", .short_label = "VMAF NEG", .table_header = "VMAF NEG",
     .axis_label = "VMAF NEG", .decimals = 2, .kind = frame, .direction = higher_is_better, .aggregation = arithmetic,
     .fixed_y_max = 100.0, .thresholds = vmaf_thresholds,
     .scorer = vmaf_model, .chosen_with = "vmaf", .looks_around = true, .reads_chroma = false,
     .smallest_side = vmaf_smallest_side, .ffmpeg_binding = bool_option("compute_vmaf_neg"), .has_harmonic_mean = true,
     .section = MetricSection::general_purpose},
    // Netflix VMAF v1 models (no fixed y-max: the 4K/3H model scores up to 110).
    {.key = "vmaf_v1", .label = "VMAF v1", .short_label = "VMAF v1", .table_header = "VMAF v1", .axis_label = "VMAF v1",
     .decimals = 2, .kind = frame, .direction = higher_is_better, .aggregation = arithmetic,
     .thresholds = vmaf_thresholds,
     .scorer = vmaf_model, .chosen_with = "vmaf", .looks_around = true, .reads_chroma = true,
     .smallest_side = vmaf_smallest_side, .ffmpeg_binding = bool_option("compute_vmaf_v1"), .has_harmonic_mean = true,
     .section = MetricSection::general_purpose, .gpu_weight = 10, .gpu_memory_mb = 660},
    // Netflix HDR VMAF (PQ videos only): converts to ICtCp at the model's display size, then scores like VMAF v1.
    {.key = "vmaf_hdr", .label = "HDR VMAF", .short_label = "HDR VMAF", .table_header = "HDR VMAF",
     .axis_label = "HDR VMAF", .decimals = 2, .kind = frame, .direction = higher_is_better, .aggregation = arithmetic,
     .thresholds = vmaf_thresholds,
     .scorer = hdr_vmaf, .chosen_with = "vmaf", .looks_around = true, .reads_chroma = true,
     .smallest_side = vmaf_smallest_side, .ffmpeg_binding = bool_option("compute_vmaf_hdr"), .has_harmonic_mean = true,
     .section = MetricSection::general_purpose, .gpu_weight = 40, .gpu_memory_mb = 1200},
    {.key = "psnr", .label = "PSNR", .short_label = "PSNR", .table_header = "PSNR", .axis_label = "PSNR (dB)",
     .decimals = 2, .value_suffix = " dB", .kind = frame, .direction = higher_is_better, .aggregation = arithmetic,
     .thresholds = psnr_thresholds,
     .scorer = libvmaf_or_engine, .chosen_with = "vmaf", .looks_around = false, .reads_chroma = false,
     .smallest_side = 0, .ffmpeg_binding = bool_option("compute_psnr", "name=psnr"),
     .section = MetricSection::general_purpose, .gpu_weight = 2, .gpu_memory_mb = 0, .own_ffmpeg_filter = true},
    {.key = "ssim", .label = "SSIM", .short_label = "SSIM", .table_header = "SSIM", .axis_label = "SSIM", .decimals = 4,
     .kind = frame, .direction = higher_is_better, .aggregation = arithmetic, .thresholds = ssim_thresholds,
     .scorer = libvmaf_or_engine, .chosen_with = "vmaf", .looks_around = false, .reads_chroma = false,
     .smallest_side = 11, .ffmpeg_binding = bool_option("compute_ssim", "name=float_ssim"),
     .section = MetricSection::general_purpose, .gpu_weight = 3, .gpu_memory_mb = 10, .own_ffmpeg_filter = true},
    // Identical luma frames produce +inf; aggregated via square_mean_root_db (stats.h).
    {.key = "xpsnr", .label = "XPSNR", .short_label = "XPSNR", .table_header = "XPSNR", .axis_label = "XPSNR (dB)",
     .decimals = 2, .value_suffix = " dB", .kind = frame, .direction = higher_is_better,
     .aggregation = square_mean_root_db, .thresholds = xpsnr_thresholds,
     .scorer = libvmaf_or_engine, .chosen_with = "vmaf", .looks_around = true, .reads_chroma = false,
     .smallest_side = 0, .ffmpeg_binding = bool_option("compute_xpsnr"),
     .section = MetricSection::general_purpose, .gpu_weight = 5, .gpu_memory_mb = 40, .own_ffmpeg_filter = true},
    {.key = "ssimulacra2", .label = "SSIMULACRA2", .short_label = "SSIMULACRA2", .table_header = "SSIMULACRA2",
     .axis_label = "SSIMULACRA2", .decimals = 2, .kind = frame, .direction = higher_is_better,
     .aggregation = arithmetic, .fixed_y_max = 100.0, .thresholds = ssimulacra2_thresholds,
     .scorer = vship_or_cpu, .looks_around = false, .reads_chroma = true,
     .smallest_side = 8,
     .section = MetricSection::general_purpose, .decode_sharing = DecodeSharing::up_to_10bit,
     .gpu_weight = 70, .gpu_memory_mb = 1400},
    {.key = "butteraugli", .label = "Butteraugli", .short_label = "Butteraugli", .table_header = "Butteraugli",
     .axis_label = "Butteraugli", .decimals = 4, .kind = frame, .direction = lower_is_better, .aggregation = arithmetic,
     .thresholds = butteraugli_thresholds,
     .scorer = vship_or_cpu, .looks_around = false, .reads_chroma = true,
     .smallest_side = 8,
     .section = MetricSection::general_purpose, .decode_sharing = DecodeSharing::up_to_10bit,
     .gpu_weight = 150, .gpu_memory_mb = 2250},
    // ColorVideoVDP: single sequence score in JOD (10 = no visible difference); GPU only.
    {.key = "cvvdp", .label = "CVVDP", .short_label = "CVVDP", .table_header = "CVVDP", .axis_label = "CVVDP (JOD)",
     .decimals = 3, .kind = sequence, .direction = higher_is_better, .aggregation = arithmetic, .fixed_y_max = 10.0,
     .thresholds = cvvdp_thresholds,
     .scorer = vship_only, .looks_around = true, .reads_chroma = true,
     .smallest_side = 0,
     .section = MetricSection::general_purpose, .decode_sharing = DecodeSharing::up_to_10bit,
     .gpu_weight = 105, .gpu_memory_mb = 1050},
    // 6:1:1 weighted YUV PSNR/SSIM ((6*Y + Cb + Cr) / 8), scored in-app via libvmaf-fast.
    // SSIM requires an 11x11 window per plane (22x22 in 4:2:0).
    {.key = "psnr_yuv", .label = "PSNR YUV avg. dB (6:1:1)", .short_label = "PSNR YUV avg. dB",
     .table_header = "PSNR YUV avg. dB (6:1:1)", .axis_label = "PSNR YUV avg. dB", .decimals = 2, .value_suffix = " dB",
     .kind = frame, .direction = higher_is_better, .aggregation = arithmetic, .thresholds = psnr_thresholds,
     .scorer = libvmaf_or_engine, .chosen_with = "psnr", .looks_around = false, .reads_chroma = true,
     .smallest_side = 0, .ffmpeg_binding = bool_option("compute_psnr_yuv"), .gpu_weight = 3, .gpu_memory_mb = 20},
    // Individual Y/U/V plane metrics (no quality thresholds because chroma PSNR runs much higher than luma).
    {.key = "psnr_yuv_y", .label = "PSNR Y", .short_label = "PSNR Y", .table_header = "Y", .axis_label = "PSNR Y (dB)",
     .decimals = 2, .value_suffix = " dB", .kind = frame, .direction = higher_is_better, .aggregation = arithmetic,
     .scorer = libvmaf_or_engine, .looks_around = false, .reads_chroma = true,
     .smallest_side = 0, .ffmpeg_binding = bool_option("compute_psnr_yuv_y"),
     .plane_of = "psnr_yuv", .saved_as = "psnr"},
    {.key = "psnr_yuv_u", .label = "PSNR U", .short_label = "PSNR U", .table_header = "U", .axis_label = "PSNR U (dB)",
     .decimals = 2, .value_suffix = " dB", .kind = frame, .direction = higher_is_better, .aggregation = arithmetic,
     .scorer = libvmaf_or_engine, .looks_around = false, .reads_chroma = true,
     .smallest_side = 0, .ffmpeg_binding = bool_option("compute_psnr_yuv_u"), .plane_of = "psnr_yuv"},
    {.key = "psnr_yuv_v", .label = "PSNR V", .short_label = "PSNR V", .table_header = "V", .axis_label = "PSNR V (dB)",
     .decimals = 2, .value_suffix = " dB", .kind = frame, .direction = higher_is_better, .aggregation = arithmetic,
     .scorer = libvmaf_or_engine, .looks_around = false, .reads_chroma = true,
     .smallest_side = 0, .ffmpeg_binding = bool_option("compute_psnr_yuv_v"), .plane_of = "psnr_yuv"},
    // MSU-style 6:1:1 YUV PSNR: averages MSE across planes and frames before converting to dB.
    {.key = "psnr_yuv_mse", .label = "PSNR YUV (6:1:1)", .short_label = "PSNR YUV", .table_header = "PSNR YUV (6:1:1)",
     .axis_label = "PSNR YUV (dB)", .decimals = 2, .value_suffix = " dB", .kind = frame, .direction = higher_is_better,
     .aggregation = mean_error_db, .thresholds = psnr_thresholds,
     .scorer = libvmaf_or_engine, .chosen_with = "psnr", .looks_around = false, .reads_chroma = true,
     .smallest_side = 0, .ffmpeg_binding = bool_option("compute_psnr_yuv_mse"), .has_ceiling = true,
     .gpu_weight = 3, .gpu_memory_mb = 20},
    {.key = "ssim_yuv", .label = "SSIM YUV (6:1:1)", .short_label = "SSIM YUV", .table_header = "SSIM YUV (6:1:1)",
     .axis_label = "SSIM YUV", .decimals = 4, .kind = frame, .direction = higher_is_better, .aggregation = arithmetic,
     .thresholds = ssim_thresholds,
     .scorer = libvmaf_or_engine, .chosen_with = "ssim", .looks_around = false, .reads_chroma = true,
     .smallest_side = 22, .ffmpeg_binding = bool_option("compute_ssim_yuv"), .gpu_weight = 5, .gpu_memory_mb = 30},
    {.key = "ssim_yuv_y", .label = "SSIM Y", .short_label = "SSIM Y", .table_header = "Y", .axis_label = "SSIM Y",
     .decimals = 4, .kind = frame, .direction = higher_is_better, .aggregation = arithmetic,
     .scorer = libvmaf_or_engine, .looks_around = false, .reads_chroma = true,
     .smallest_side = 22, .ffmpeg_binding = bool_option("compute_ssim_yuv_y"),
     .plane_of = "ssim_yuv", .saved_as = "ssim"},
    {.key = "ssim_yuv_u", .label = "SSIM U", .short_label = "SSIM U", .table_header = "U", .axis_label = "SSIM U",
     .decimals = 4, .kind = frame, .direction = higher_is_better, .aggregation = arithmetic,
     .scorer = libvmaf_or_engine, .looks_around = false, .reads_chroma = true,
     .smallest_side = 22, .ffmpeg_binding = bool_option("compute_ssim_yuv_u"), .plane_of = "ssim_yuv"},
    {.key = "ssim_yuv_v", .label = "SSIM V", .short_label = "SSIM V", .table_header = "V", .axis_label = "SSIM V",
     .decimals = 4, .kind = frame, .direction = higher_is_better, .aggregation = arithmetic,
     .scorer = libvmaf_or_engine, .looks_around = false, .reads_chroma = true,
     .smallest_side = 22, .ffmpeg_binding = bool_option("compute_ssim_yuv_v"), .plane_of = "ssim_yuv"},
    // Specialized metrics scored in-app via libvmaf-fast (per-metric dimension/bit-depth limits enforced in cpu_metrics_unfit).
    // MS-SSIM: 5-scale SSIM (Wang et al. 2003) and its 6:1:1 YUV variant.
    {.key = "ms_ssim", .label = "MS-SSIM", .short_label = "MS-SSIM", .table_header = "MS-SSIM", .axis_label = "MS-SSIM",
     .decimals = 4, .kind = frame, .direction = higher_is_better, .aggregation = arithmetic,
     .thresholds = ssim_thresholds,
     .scorer = libvmaf_or_engine, .chosen_with = "vmaf", .looks_around = false, .reads_chroma = false,
     .smallest_side = 0, .ffmpeg_binding = bool_option("compute_ms_ssim"), .gpu_weight = 20, .gpu_memory_mb = 0},
    {.key = "ms_ssim_yuv", .label = "MS-SSIM YUV (6:1:1)", .short_label = "MS-SSIM YUV",
     .table_header = "MS-SSIM YUV (6:1:1)", .axis_label = "MS-SSIM YUV", .decimals = 4, .kind = frame,
     .direction = higher_is_better, .aggregation = arithmetic,
     .thresholds = ssim_thresholds,
     .scorer = libvmaf_or_engine, .chosen_with = "ms_ssim", .looks_around = false, .reads_chroma = true,
     .smallest_side = 0, .ffmpeg_binding = bool_option("compute_ms_ssim_yuv"), .gpu_weight = 30, .gpu_memory_mb = 70},
    {.key = "ms_ssim_yuv_y", .label = "MS-SSIM Y", .short_label = "MS-SSIM Y", .table_header = "Y",
     .axis_label = "MS-SSIM Y", .decimals = 4, .kind = frame, .direction = higher_is_better, .aggregation = arithmetic,
     .scorer = libvmaf_or_engine, .looks_around = false, .reads_chroma = true,
     .smallest_side = 0, .ffmpeg_binding = bool_option("compute_ms_ssim_yuv_y"),
     .plane_of = "ms_ssim_yuv", .saved_as = "ms_ssim"},
    {.key = "ms_ssim_yuv_u", .label = "MS-SSIM U", .short_label = "MS-SSIM U", .table_header = "U",
     .axis_label = "MS-SSIM U", .decimals = 4, .kind = frame, .direction = higher_is_better, .aggregation = arithmetic,
     .scorer = libvmaf_or_engine, .looks_around = false, .reads_chroma = true,
     .smallest_side = 0, .ffmpeg_binding = bool_option("compute_ms_ssim_yuv_u"), .plane_of = "ms_ssim_yuv"},
    {.key = "ms_ssim_yuv_v", .label = "MS-SSIM V", .short_label = "MS-SSIM V", .table_header = "V",
     .axis_label = "MS-SSIM V", .decimals = 4, .kind = frame, .direction = higher_is_better, .aggregation = arithmetic,
     .scorer = libvmaf_or_engine, .looks_around = false, .reads_chroma = true,
     .smallest_side = 0, .ffmpeg_binding = bool_option("compute_ms_ssim_yuv_v"), .plane_of = "ms_ssim_yuv"},
    // PSNR-HVS-M (Ponomarenko et al. 2007, Xiph Daala): 8:1:1 weighted contrast-masked 8x8 DCT PSNR.
    // Identical frames produce +inf; aggregated via mean_error_db.
    // More accurate than Netflix's libvmaf, which adds up a frame in single precision and so reads slightly high (up to
    // 0.02 dB at 4K in our tests): libvmaf-fast adds in double on the CPU, and exactly between blocks on the GPU.
    {.key = "psnr_hvs", .label = "PSNR-HVS-M (8:1:1)", .short_label = "PSNR-HVS-M",
     .table_header = "PSNR-HVS-M (8:1:1)", .axis_label = "PSNR-HVS-M (dB)", .decimals = 2, .value_suffix = " dB",
     .kind = frame, .direction = higher_is_better, .aggregation = mean_error_db,
     .thresholds = psnr_thresholds,
     .scorer = libvmaf_or_engine, .chosen_with = "vmaf", .looks_around = false, .reads_chroma = true,
     .smallest_side = 0, .ffmpeg_binding = bool_option("compute_psnr_hvs"), .gpu_weight = 8, .gpu_memory_mb = 30},
    {.key = "psnr_hvs_y", .label = "PSNR-HVS-M Y", .short_label = "PSNR-HVS-M Y", .table_header = "Y",
     .axis_label = "PSNR-HVS-M Y (dB)", .decimals = 2, .value_suffix = " dB", .kind = frame,
     .direction = higher_is_better, .aggregation = mean_error_db,
     .scorer = libvmaf_or_engine, .looks_around = false, .reads_chroma = true,
     .smallest_side = 0, .ffmpeg_binding = bool_option("compute_psnr_hvs_y"), .plane_of = "psnr_hvs"},
    {.key = "psnr_hvs_u", .label = "PSNR-HVS-M U", .short_label = "PSNR-HVS-M U", .table_header = "U",
     .axis_label = "PSNR-HVS-M U (dB)", .decimals = 2, .value_suffix = " dB", .kind = frame,
     .direction = higher_is_better, .aggregation = mean_error_db,
     .scorer = libvmaf_or_engine, .looks_around = false, .reads_chroma = true,
     .smallest_side = 0, .ffmpeg_binding = bool_option("compute_psnr_hvs_u"), .plane_of = "psnr_hvs"},
    {.key = "psnr_hvs_v", .label = "PSNR-HVS-M V", .short_label = "PSNR-HVS-M V", .table_header = "V",
     .axis_label = "PSNR-HVS-M V (dB)", .decimals = 2, .value_suffix = " dB", .kind = frame,
     .direction = higher_is_better, .aggregation = mean_error_db,
     .scorer = libvmaf_or_engine, .looks_around = false, .reads_chroma = true,
     .smallest_side = 0, .ffmpeg_binding = bool_option("compute_psnr_hvs_v"), .plane_of = "psnr_hvs"},
    // Netflix CAMBI: no-reference banding detector (0 = none, ~5 = annoying, 24 = max observed; capped at 1000).
    {.key = "cambi", .label = "CAMBI", .short_label = "CAMBI", .table_header = "CAMBI", .axis_label = "CAMBI",
     .decimals = 3, .kind = frame, .direction = lower_is_better, .aggregation = arithmetic,
     .thresholds = cambi_thresholds,
     .scorer = libvmaf_or_engine, .chosen_with = "vmaf", .looks_around = false, .reads_chroma = false,
     .reads_reference = false, .smallest_side = 0, .ffmpeg_binding = bool_option("compute_cambi"),
     .gpu_weight = 25, .gpu_memory_mb = 50},
    // CIEDE2000: mean perceptual pixel color difference (0 = identical, ~1 = just noticeable).
    {.key = "ciede2000", .label = "CIEDE2000 (ΔE)", .short_label = "CIEDE2000", .table_header = "CIEDE2000 (ΔE)",
     .axis_label = "CIEDE2000 (ΔE)", .decimals = 3, .kind = frame, .direction = lower_is_better,
     .aggregation = arithmetic,
     .thresholds = ciede2000_thresholds,
     .scorer = libvmaf_or_engine, .chosen_with = "vmaf", .looks_around = false, .reads_chroma = true,
     .smallest_side = 0, .ffmpeg_binding = bool_option("compute_ciede2000"), .gpu_weight = 5, .gpu_memory_mb = 40},
    // MSU 6:1:1 YUV-VMAF ((6*Y + U + V) / 8): Y comes from standard VMAF; U/V from chroma_vmaf.h; combined in JobRun::merged().
    {.key = "vmaf_yuv", .label = "VMAF YUV (6:1:1)", .short_label = "VMAF YUV", .table_header = "VMAF YUV (6:1:1)",
     .axis_label = "VMAF YUV", .decimals = 2, .kind = frame, .direction = higher_is_better, .aggregation = arithmetic,
     .fixed_y_max = 100.0, .thresholds = vmaf_thresholds,
     .scorer = vmaf_of_planes, .chosen_with = "vmaf", .looks_around = false, .reads_chroma = true,
     .smallest_side = 0, .ffmpeg_binding = bool_option("compute_vmaf_yuv"), .has_harmonic_mean = true},
    {.key = "vmaf_yuv_y", .label = "VMAF Y", .short_label = "VMAF Y", .table_header = "Y", .axis_label = "VMAF Y",
     .decimals = 2, .kind = frame, .direction = higher_is_better, .aggregation = arithmetic, .fixed_y_max = 100.0,
     .scorer = vmaf_of_planes, .looks_around = false, .reads_chroma = true,
     .smallest_side = 0, .ffmpeg_binding = bool_option("compute_vmaf_yuv_y"),
     .plane_of = "vmaf_yuv", .saved_as = "vmaf", .has_harmonic_mean = true},
    {.key = "vmaf_yuv_u", .label = "VMAF U", .short_label = "VMAF U", .table_header = "U", .axis_label = "VMAF U",
     .decimals = 2, .kind = frame, .direction = higher_is_better, .aggregation = arithmetic, .fixed_y_max = 100.0,
     .scorer = vmaf_of_planes, .looks_around = true, .reads_chroma = true,
     .smallest_side = 0, .ffmpeg_binding = bool_option("compute_vmaf_yuv_u"), .plane_of = "vmaf_yuv",
     .has_harmonic_mean = true, .gpu_weight = 5, .gpu_memory_mb = 265},
    {.key = "vmaf_yuv_v", .label = "VMAF V", .short_label = "VMAF V", .table_header = "V", .axis_label = "VMAF V",
     .decimals = 2, .kind = frame, .direction = higher_is_better, .aggregation = arithmetic, .fixed_y_max = 100.0,
     .scorer = vmaf_of_planes, .looks_around = true, .reads_chroma = true,
     .smallest_side = 0, .ffmpeg_binding = bool_option("compute_vmaf_yuv_v"), .plane_of = "vmaf_yuv",
     .has_harmonic_mean = true},
    {.key = "3ssim", .label = "3-SSIM", .short_label = "3-SSIM", .table_header = "3-SSIM",
     .axis_label = "3-SSIM", .decimals = 5, .kind = frame,
     .direction = higher_is_better, .aggregation = arithmetic, .fixed_y_max = 1.0, .thresholds = ssim_thresholds,
     .scorer = structural, .looks_around = false, .reads_chroma = false,
     .smallest_side = 11, .decode_sharing = DecodeSharing::up_to_10bit, .gpu_weight = 10, .gpu_memory_mb = 120},
    {.key = "hdr_psnr", .label = "HDR PSNR", .short_label = "HDR PSNR", .table_header = "HDR PSNR",
     .axis_label = "HDR PSNR", .decimals = 2, .value_suffix = " dB", .kind = frame,
     .direction = higher_is_better, .aggregation = arithmetic, .thresholds = psnr_thresholds,
     .scorer = structural, .looks_around = false, .reads_chroma = true,
     .smallest_side = 1, .decode_sharing = DecodeSharing::up_to_10bit, .gpu_weight = 5, .gpu_memory_mb = 60},
    {.key = "hdr_ssim", .label = "HDR SSIM", .short_label = "HDR SSIM", .table_header = "HDR SSIM",
     .axis_label = "HDR SSIM", .decimals = 5, .kind = frame,
     .direction = higher_is_better, .aggregation = arithmetic, .fixed_y_max = 1.0, .thresholds = ssim_thresholds,
     .scorer = structural, .looks_around = false, .reads_chroma = true,
     .smallest_side = 11, .decode_sharing = DecodeSharing::up_to_10bit, .gpu_weight = 10, .gpu_memory_mb = 120},
    {.key = "hdr_ms_ssim", .label = "HDR MS-SSIM", .short_label = "HDR MS-SSIM", .table_header = "HDR MS-SSIM",
     .axis_label = "HDR MS-SSIM", .decimals = 5, .kind = frame,
     .direction = higher_is_better, .aggregation = arithmetic, .fixed_y_max = 1.0, .thresholds = ssim_thresholds,
     .scorer = structural, .looks_around = false, .reads_chroma = true,
     .smallest_side = 176, .decode_sharing = DecodeSharing::up_to_10bit, .gpu_weight = 15, .gpu_memory_mb = 140},
}};

}  // namespace

std::string MetricDefinition::format_value(std::optional<double> value) const {
    if (!value || std::isnan(*value)) {
        return "—";
    }
    if (std::isinf(*value)) {
        return *value > 0 ? "∞" : "−∞";  // U+2212 minus sign.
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
    // Match stable ascending order, including signed zero: first minimum, last maximum.
    std::optional<double> low, high;
    for (const auto score : scores) {
        if (!score || std::isnan(*score)) continue;
        if (!low || *score < *low) low = score;
        if (!high || *score >= *high) high = score;
    }
    if (!low) return marks;
    const bool lowest_best = direction == MetricDirection::lower_is_better;
    const std::string best = format_value(lowest_best ? low : high);
    const std::string worst = format_value(lowest_best ? high : low);
    if (best == worst) return marks;
    for (std::size_t index = 0; index < scores.size(); ++index) {
        if (!scores[index] || std::isnan(*scores[index])) continue;
        const std::string shown = format_value(scores[index]);
        marks[index] = shown == best ? ScoreMark::best : shown == worst ? ScoreMark::worst : ScoreMark::none;
    }
    return marks;
}

std::span<const MetricDefinition> metrics() { return registry; }

std::string metric_keys_text() {
    std::string keys;
    for (const auto& metric : registry) {
        if (!keys.empty()) keys += ", ";
        keys += metric.key;
    }
    return keys;
}

std::vector<const MetricDefinition*> ordered_metrics(const std::vector<std::string>& order) {
    std::vector<const MetricDefinition*> ordered;
    ordered.reserve(registry.size());
    const auto add_group = [&](const MetricDefinition& metric) {
        if (metric.is_plane() || std::ranges::find(ordered, &metric) != ordered.end()) return;
        ordered.push_back(&metric);
        for (const auto& plane : registry) {
            if (plane.plane_of == metric.key) ordered.push_back(&plane);
        }
    };
    for (const auto& key : order) {
        if (const auto* metric = find_metric(key)) add_group(*metric);
    }
    for (const auto& metric : registry) add_group(metric);
    return ordered;
}

std::vector<std::string> in_metric_order(const std::vector<std::string>& keys) {
    std::vector<std::string> ordered;
    ordered.reserve(keys.size());
    for (const auto& metric : registry) {
        if (std::ranges::find(keys, metric.key) != keys.end()) ordered.emplace_back(metric.key);
    }
    // The common case contains every key exactly once and no unknowns.
    if (ordered.size() == keys.size()) return ordered;
    for (const auto& key : keys) {
        if (std::ranges::find(ordered, key) == ordered.end()) ordered.push_back(key);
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

bool can_share_decode(std::string_view key, int bit_depth) {
    const MetricDefinition* metric = find_metric(key);
    if (metric == nullptr) {
        return false;
    }
    switch (metric->decode_sharing) {
    case DecodeSharing::always:
        return true;
    case DecodeSharing::up_to_10bit:
        return bit_depth <= 10;
    case DecodeSharing::separate:
        return false;
    }
    return false;
}

bool uses_vmaf_model(std::string_view key) {
    return metric_definition(key).uses_vmaf_model();
}

bool is_vmaf_model_key(std::string_view key) { return scorer_of(key) == vmaf_model; }

bool has_vmaf_model_key(const std::vector<std::string>& keys) {
    return std::any_of(keys.begin(), keys.end(), [](const std::string& key) { return is_vmaf_model_key(key); });
}

bool has_own_ffmpeg_filter(std::string_view key) {
    const MetricDefinition* metric = find_metric(key);
    return metric != nullptr && metric->own_ffmpeg_filter;
}

bool scored_in_app(std::string_view key) {
    const auto& metric = metric_definition(key);
    const auto scorer = metric.scorer;
    return (scorer == libvmaf_only || scorer == libvmaf_or_engine || scorer == vmaf_of_planes) &&
           !metric.own_ffmpeg_filter;
}

std::vector<std::string> companion_planes(const std::vector<std::string>& keys) {
    std::vector<std::string> planes;
    for (const auto& metric : metrics()) {
        if (metric.is_plane() && std::ranges::find(keys, metric.plane_of) != keys.end() &&
            std::ranges::find(keys, metric.key) == keys.end()) {
            planes.emplace_back(metric.key);
        }
    }
    return planes;
}

std::vector<std::string> with_planes(std::vector<std::string> keys) {
    append(keys, companion_planes(keys));
    return keys;
}

std::string_view saved_as(std::string_view key) {
    const MetricDefinition* metric = find_metric(key);
    return metric != nullptr && !metric->saved_as.empty() ? metric->saved_as : key;
}

std::vector<std::string> with_metric_inputs(std::vector<std::string> keys) {
    const auto has = [&keys](std::string_view key) { return std::find(keys.begin(), keys.end(), key) != keys.end(); };
    if ((has("vmaf_yuv") || has("vmaf_yuv_y")) && !has("vmaf")) {
        keys.insert(keys.begin(), "vmaf");  // Keep registry order ("vmaf" is first).
    }
    return keys;
}

std::optional<std::string> too_small_problem(const std::vector<std::string>& keys, int width, int height) {
    // Group rejected metrics by minimum required dimension, largest first.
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

// Human-readable quality band descriptions matching the threshold tables above.
constexpr const char* vmaf_ranges = N_("VideoMetricsLab bands: >95 virtually transparent, 90–95 very good, 85–90 good, 80–85 minor loss, 70–80 visible loss, <70 poor.");
constexpr const char* psnr_ranges = N_("VideoMetricsLab bands: >41 dB excellent, 38–41 very good, 35–38 good, 34–35 minor loss, 32–34 visible loss, <32 poor.");
constexpr const char* ssim_ranges = N_("VideoMetricsLab bands: >0.99 excellent, 0.98–0.99 very good, 0.97–0.98 good, 0.96–0.97 minor loss, 0.95–0.96 visible loss, <0.95 poor.");

// User-facing tooltip/guide text keyed by metric key.
struct KeyedGuide {
    std::string_view key;
    MetricGuide guide;
};
const std::array<KeyedGuide, 23> guides{{
    {"vmaf",
     {N_("Perceptual quality score trained on viewer ratings"),
      N_("Netflix VMAF: predicts how viewers rate the encode against the reference. 0–100, higher is better."),
      vmaf_ranges, "the app's VMAF bands, vmaf_thresholds above"}},
    {"vmaf_neg",
     {N_("VMAF without credit for sharpening or contrast boost"),
      N_("VMAF No Enhancement Gain (NEG): disables credit for sharpening and contrast boosts, so sharpened encodes score slightly lower than standard VMAF. 0–100, higher is better."),
      vmaf_ranges, "the app's VMAF bands, vmaf_thresholds above"}},
    {"vmaf_v1",
     {N_("Netflix's next-generation VMAF v1 models"),
      N_("Netflix VMAF v1 models, computed in the same pass as VMAF v0.6.1. 0–100 (up to 110 for the 4K model), higher is better."),
      vmaf_ranges, "the app's VMAF bands, vmaf_thresholds above"}},
    {"3ssim", {N_("Structure weighted by edges, textures and smooth areas"), N_("Three-component SSIM gives edges half the weight and divides the rest between texture and smooth areas. Higher is better."), ssim_ranges, "the app's SSIM bands, ssim_thresholds above"}},
    {"hdr_psnr", {N_("Luminance error in PU21 units (dB)"), N_("PU21 PSNR compares absolute luminance on two PQ videos. Higher is better."), psnr_ranges, "the app's PSNR bands, psnr_thresholds above"}},
    {"hdr_ssim", {N_("Structural similarity on PU21 luminance"), N_("PU21 SSIM compares local structure on two PQ videos. Higher is better."), ssim_ranges, "the app's SSIM bands, ssim_thresholds above"}},
    {"hdr_ms_ssim", {N_("Five-scale structural similarity on PU21 luminance"), N_("PU21 MS-SSIM compares structure at five scales on two PQ videos. Higher is better."), ssim_ranges, "the app's SSIM bands, ssim_thresholds above"}},
    {"vmaf_hdr",
     {N_("Perceptual VMAF for PQ (HDR10) video"),
      N_("Netflix HDR VMAF: converts both videos to ICtCp (PQ) and scores with HDR models. PQ (HDR10) only; non-PQ videos skip HDR VMAF while scoring other metrics. Higher is better."),
      vmaf_ranges, "the app's VMAF bands, vmaf_thresholds above"}},
    {"psnr",
     {N_("Luma pixel error in dB"),
      N_("Peak signal-to-noise ratio of the luma (Y) plane based on mean squared pixel error. In dB, higher is better."),
      psnr_ranges, "the app's PSNR bands, psnr_thresholds above"}},
    {"ssim",
     {N_("Luma structural similarity"),
      N_("Structural similarity (SSIM) of the luma (Y) plane, measuring local structure, contrast, and brightness preservation. Up to 1, higher is better."),
      ssim_ranges, "the app's SSIM bands, ssim_thresholds above"}},
    {"psnr_yuv",
     {N_("6:1:1 YUV PSNR averaged in dB (JVET CTC)"),
      N_("6:1:1 weighted YUV PSNR ((6×Y + Cb + Cr) / 8) averaged across frames in dB, matching JVET common test conditions. Slightly higher than MSE-averaged PSNR YUV. In dB, higher is better."),
      psnr_ranges, "the app's PSNR bands, psnr_thresholds above"}},
    {"psnr_yuv_mse",
     {N_("6:1:1 YUV PSNR averaged by MSE (MSU VQMT)"),
      N_("6:1:1 weighted YUV PSNR averaging squared errors across planes and frames before converting to dB, matching MSU VQMT. Slightly lower than dB-averaged PSNR YUV when a few frames or one plane degrade sharply. In dB, higher is better."),
      psnr_ranges, "the app's PSNR bands, psnr_thresholds above"}},
    {"ssim_yuv",
     {N_("6:1:1 YUV SSIM (MSU convention)"),
      N_("6:1:1 weighted SSIM ((6×Y + Cb + Cr) / 8) across luma and chroma planes, matching MSU codec comparisons. Up to 1, higher is better."),
      ssim_ranges, "the app's SSIM bands, ssim_thresholds above"}},
    {"xpsnr",
     {N_("Perceptually weighted luma PSNR"),
      N_("Extended perceptually weighted PSNR (XPSNR) of the luma (Y) plane, weighting each block's error by visual sensitivity. In dB, higher is better."),
      N_("VideoMetricsLab bands: >38 dB excellent, 35–38 very good, 33–35 good, 30–33 minor loss, 27–30 visible loss, <27 poor."),
      "the app's XPSNR bands, xpsnr_thresholds above"}},
    {"ms_ssim",
     {N_("Multi-scale luma SSIM (5 scales)"),
      N_("Multi-scale SSIM of the luma (Y) plane across five resolution scales (Wang et al. 2003), matching MSU codec comparisons. Up to 1, higher is better."),
      ssim_ranges, "the app's SSIM bands, ssim_thresholds above"}},
    {"ms_ssim_yuv",
     {N_("6:1:1 YUV multi-scale SSIM"),
      N_("6:1:1 weighted MS-SSIM ((6×Y + Cb + Cr) / 8) across luma and chroma planes. Up to 1, higher is better."),
      ssim_ranges, "the app's SSIM bands, ssim_thresholds above"}},
    {"psnr_hvs",
     {N_("Contrast-masked DCT PSNR (Xiph Daala)"),
      N_("PSNR-HVS-M: 8×8 DCT block error weighted by human contrast sensitivity and masking (Ponomarenko et al. 2007; 0.8 Y + 0.1 Cb + 0.1 Cr), matching Xiph's Daala tools. In dB, higher is better."),
      psnr_ranges, "the app's PSNR bands, psnr_thresholds above"}},
    {"cambi",
     {N_("No-reference banding detector"),
      N_("Netflix CAMBI: detects banding artifacts in the test video alone without needing the reference. Lower is better."),
      N_("Netflix scale: 0 = no banding, ~5 = noticeable/annoying, 24 = maximum observed."),
      "Netflix's CAMBI scale, as the user guide and the registry's CAMBI entry give it"}},
    {"ciede2000",
     {N_("Perceptual pixel color difference (ΔE00)"),
      N_("Mean perceptual color difference (CIEDE2000 ΔE00) across pixels. Lower is better."),
      N_("CIEDE2000 scale: 0 = identical, ~1 = just noticeable difference."),
      "the CIEDE2000 (ΔE00) scale, as the user guide and the registry's CIEDE2000 entry give it"}},
    {"vmaf_yuv",
     {N_("6:1:1 YUV VMAF (MSU convention)"),
      N_("6:1:1 weighted YUV VMAF ((6×Y + U + V) / 8) applying VMAF to all three planes, matching MSU codec comparisons. Automatically calculates VMAF for the Y plane. 0–100, higher is better."),
      vmaf_ranges, "the app's VMAF bands, vmaf_thresholds above"}},
    {"ssimulacra2",
     {N_("JPEG XL perceptual image quality metric"),
      N_("SSIMULACRA2 (from JPEG XL): multi-scale perceptual score measuring structure, color, and edge fidelity. 100 = identical, higher is better."),
      N_("VideoMetricsLab bands at 90, 80, 70, 50, and 30; JPEG XL defines 90 as very high quality (virtually indistinguishable), 70 high, 50 medium, and 30 low."),
      "the app's SSIMULACRA2 bands, ssimulacra2_thresholds above; the words: libjxl's tools/ssimulacra2 README"}},
    {"butteraugli",
     {N_("JPEG XL psychovisual difference metric (3-norm)"),
      N_("Butteraugli (from JPEG XL): psychovisual difference model. VideoMetricsLab reports the 3-norm, emphasizing larger visible artifacts over uniform noise. 0 = identical, lower is better."),
      N_("VideoMetricsLab bands: <0.5 indistinguishable, 0.5–1 subtle, 1–2 minor, 2–3 visible, 3–5 obvious, >5 severe."),
      "the app's Butteraugli bands, butteraugli_thresholds above"}},
    {"cvvdp",
     {N_("Display-aware perceptual video quality (JOD)"),
      N_("ColorVideoVDP: models perceived quality across the whole video on the selected display preset. Single score per video in JOD (just-objectionable differences); higher is better."),
      N_("Authors' scale: 10 = no visible difference; each 1 JOD drop means 75% of viewers prefer the reference."),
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
