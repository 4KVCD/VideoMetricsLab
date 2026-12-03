// A comparison's settings: which of FFmpeg's metrics to calculate, and how
// (the Python app's VmafOptions, a row's settings in the window).
#pragma once

#include <array>
#include <filesystem>
#include <cmath>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "vml/compared_range.h"
#include "vml/option_values.h"
#include "vml/range_seek.h"
#include "vml/video.h"

namespace vml {

// The two special model choices: "Auto" (the 4K model for a 4K comparison)
// and a custom model file.
inline constexpr std::string_view auto_model_choice = "__auto__";
inline constexpr std::string_view custom_model_choice = "__custom__";

// A resolution test's scaling algorithm (one of `scalers`) unless another is chosen, and the
// one written nowhere: a test with it has the identity, path and saved files
// tests had before they had a choice (the Options scaler, bicubic by default;
// a test saved with another is told apart by its saved scale_algorithm).
inline constexpr std::string_view default_resample_scaler = default_scaler;

// What a resolution test scales the reference down to (and back up from): a
// width, the height following from the reference's shape, and a label
// ("1080p"); and the scaling algorithm of both steps, which makes the test
// video, so it is part of what the test is (VmafOptions::scale_algorithm
// does not apply to it). A resolution test has no second file: both videos
// are made from the reference during the run, to see what a resolution
// alone costs.
struct ResampleTarget {
    int width = 0;
    std::string label;
    std::string scaler = std::string(default_resample_scaler);

    bool operator==(const ResampleTarget&) const = default;
};

// The resolution tests offered, largest first.
const std::vector<ResampleTarget>& resample_target_choices();
// The test of a width typed: the listed one of that width, with its saved
// scores, or one named by its width alone, as the height depends on the black
// bars found in the run ("1002w").
ResampleTarget resample_target_of_width(int width);

// A made-up path that stands for a second run of the same test video with
// the other scale direction (the Python app's
// synthetic_scale_direction_variant_path). Both directions can then be rows
// of their own, side by side, without one taking the other's saved scores or
// graph line.
std::filesystem::path synthetic_scale_direction_variant_path(const std::filesystem::path& distorted,
                                                             ScaleDirection direction);

// What that path adds to the video's name: " [upscale-distorted-to-source]"
// or " [downscale-source-to-distorted]".
std::string_view scale_direction_variant_suffix(ScaleDirection direction);

// A made-up path that stands for a second row of the same test video scored
// with the other film grain choice ("film [without film grain].mkv"), so that
// the video can be scored with its film grain and without it side by side.
std::filesystem::path synthetic_film_grain_variant_path(const std::filesystem::path& distorted, bool with_film_grain);

// What that path adds to the video's name: " [with film grain]" or
// " [without film grain]".
std::string_view film_grain_variant_suffix(bool with_film_grain);

// The film grain choice `path` stands for when it is `distorted`'s
// synthetic_film_grain_variant_path; nothing otherwise.
std::optional<bool> film_grain_variant_choice(const std::filesystem::path& path,
                                              const std::filesystem::path& distorted);

// A made-up path that stands for a row scoring CVVDP alone, on another
// display, for the row of `row_path` ("film [CVVDP on 65-inch TV].mkv"), so
// that a video's CVVDP on several displays sits side by side. Characters a
// file name cannot hold are replaced in the display's name: it only names.
std::filesystem::path synthetic_cvvdp_display_variant_path(const std::filesystem::path& row_path,
                                                           const std::string& display);

// The path of the row `path` scores another display for, when it is a
// synthetic_cvvdp_display_variant_path; nothing otherwise.
std::optional<std::filesystem::path> cvvdp_display_variant_parent(const std::filesystem::path& path);

// Which bundled Vship build calculates SSIMULACRA2, Butteraugli and CVVDP on
// the GPU: Vship-fast, which computes as libjxl and pycvvdp do, or stock Vship:
// its Vulkan build (5.1.2), or for a GPU whose Vulkan driver has problems its HIP
// (5.1.1, AMD) or CUDA (5.1.2, NVIDIA) build. Vship-fast's scores differ slightly
// and are saved and reused apart; stock Vship's three share theirs, as one.
enum class VshipBuild { fast, stock, hip, cuda };
inline constexpr std::array<VshipBuild, 4> vship_builds{VshipBuild::fast, VshipBuild::stock, VshipBuild::hip,
                                                        VshipBuild::cuda};

// A build as settings, run files and the command line name it: "vship-fast",
// "vship", "vship-hip" or "vship-cuda"; and back, any other text being Vship-fast.
std::string_view vship_build_value(VshipBuild build);
VshipBuild vship_build_from(std::string_view value);
// A build's name for the log: "Vship-fast", "Vship 5.1.2", "Vship 5.1.1 HIP" or
// "Vship 5.1.2 CUDA".
std::string_view vship_build_label(VshipBuild build);

// Where FFmpeg starts reading each video of a ranged run (ffmpeg_range_seek,
// gpu_frames.h); none: at the video's start.
struct RangeSeeks {
    std::optional<RangeSeek> source;
    std::optional<RangeSeek> distorted;

    bool operator==(const RangeSeeks&) const = default;
};

struct VmafOptions {
    std::string model = "version=vmaf_v0.6.1";  // the FFmpeg model= value a run uses
    // What the user chose, from which `model` is worked out.
    std::string model_choice = std::string(auto_model_choice);
    std::string custom_model_path;
    std::vector<std::string> extra_features;  // libvmaf features: "name=psnr", "name=float_ssim"
    int n_threads = 0;                        // 0: let the app decide (every core)
    int n_subsample = 1;
    std::string scale_algorithm = std::string(default_scaler);
    ScaleDirection scale_direction = ScaleDirection::source_to_distorted;
    bool compute_xpsnr = false;
    // PSNR and SSIM of the three planes weighted 6:1:1, as JVET's PSNR and MSU's YUV-SSIM:
    // scored by the app's own libvmaf-fast only (its SSIM of the chroma is
    // not upstream libvmaf's, which FFmpeg's filter runs).
    bool compute_psnr_yuv = false;
    // MSU's YUV-PSNR avg. MSE 6:1:1, from PSNR YUV's planes (metrics.cpp).
    bool compute_psnr_yuv_mse = false;
    bool compute_ssim_yuv = false;
    // MS-SSIM, MS-SSIM YUV, PSNR-HVS-M, CAMBI and CIEDE2000: also scored by
    // the app's own libvmaf-fast only (libvmaf_cpu.h).
    bool compute_ms_ssim = false;
    bool compute_ms_ssim_yuv = false;
    bool compute_psnr_hvs = false;
    // The Y, U and V planes of PSNR YUV, SSIM YUV, MS-SSIM YUV, PSNR-HVS-M
    // and VMAF YUV, as metrics of their own (MetricDefinition::plane_of):
    // scored in their metric's pass, at no extra cost. Each named
    // "compute_" and its key.
    bool compute_psnr_yuv_y = false;
    bool compute_psnr_yuv_u = false;
    bool compute_psnr_yuv_v = false;
    bool compute_ssim_yuv_y = false;
    bool compute_ssim_yuv_u = false;
    bool compute_ssim_yuv_v = false;
    bool compute_ms_ssim_yuv_y = false;
    bool compute_ms_ssim_yuv_u = false;
    bool compute_ms_ssim_yuv_v = false;
    bool compute_psnr_hvs_y = false;
    bool compute_psnr_hvs_u = false;
    bool compute_psnr_hvs_v = false;
    bool compute_cambi = false;
    bool compute_ciede2000 = false;
    // MSU's YUV-VMAF 6:1:1, and its planes: Y is VMAF's score, U and V the
    // VMAF model on the chroma planes (chroma_vmaf.h).
    bool compute_vmaf_yuv = false;
    bool compute_vmaf_yuv_y = false;
    bool compute_vmaf_yuv_u = false;
    bool compute_vmaf_yuv_v = false;
    bool compute_vmaf = true;
    bool compute_vmaf_neg = false;
    // VMAF v1, with its own model: what the user chose, and what a run
    // worked it out to be ("path=<file>").
    bool compute_vmaf_v1 = false;
    std::string model_choice_v1 = std::string(auto_model_choice);
    std::string model_v1;
    // HDR VMAF (Netflix's HDR models, which convert both videos to ICtCp
    // first), the same way.
    bool compute_vmaf_hdr = false;
    std::string model_choice_hdr = std::string(auto_model_choice);
    std::string model_hdr;
    // The range compared, in whole seconds of the reference counted as CVVDP
    // counts them (frame_range.h), in frames (range_in_frames), or in
    // milliseconds (range_in_milliseconds, a time that is not whole
    // seconds): from range_start to range_end, the first second, frame or
    // millisecond past it; range_end 0 compares to the videos' end. Both 0:
    // the whole videos.
    long long range_start = 0;
    long long range_end = 0;
    bool range_in_frames = false;
    bool range_in_milliseconds = false;
    // Both videos are decoded on the GPU where they can be (each falls back
    // to software on its own).
    bool gpu_decode = true;
    // A VVC video decoded on the GPU by vvdec-vulkan where the GPU metrics can take its pictures there
    // (Settings::vvc_decode_on_gpu; only with gpu_decode, vvdec_wanted).
    bool vvc_on_gpu = false;
    GpuVendor gpu_vendor = GpuVendor::automatic;
    // VMAF v0.6.1, NEG and v1 on the GPU when a GPU can score them.
    bool vmaf_on_gpu = true;
    // CAMBI, CIEDE2000 and MS-SSIM (MS-SSIM YUV with it) on the Vulkan engine's GPU where it scores them, each
    // chosen apart from VMAF (on_gpu_chosen). Their scores agree with the CPU's, so the choice is no part of a
    // comparison's identity.
    bool cambi_on_gpu = true;
    bool ciede2000_on_gpu = true;
    bool ms_ssim_on_gpu = true;
    VshipBuild vship_build = VshipBuild::fast;
    CropMode crop_mode = CropMode::automatic;
    // The crops entered by hand, used with CropMode::manual only: what is cut
    // from each video (none: its full frame).
    CropEdges manual_source_crop;
    CropEdges manual_test_crop;
    // When set, a resolution test (ResampleTarget) instead of a comparison
    // of two files.
    std::optional<ResampleTarget> resample_test;
    // Not a choice of the user's: set where a run hands its two videos to FFmpeg.
    RangeSeeks range_seeks;
    // Each video's lead: the frames at its start passed over before the two
    // are paired, so that the test video's frame N + test_lead_frames is
    // compared with the source's N + source_lead_frames (a test video that
    // starts 36 frames later: test_lead_frames 36). Frames stay the
    // reference's: the range, the scores, the graphs and the frames shown
    // (frame_range.h's with_leads, FrameComparison). At most one is above
    // 0 as content alignment sets them (content_alignment.h); both 0: frame N
    // with frame N, as always. Part of the comparison's identity where above 0
    // (ComparisonRecipe). Not with a resolution test, which has one video.
    long long source_lead_frames = 0;
    long long test_lead_frames = 0;
    // A lead given as a time (seconds, above 0), at most one: where the test starts in the reference (a sample
    // cut from it, the reference's), or how far into the test the reference's start comes, roughly. The pair
    // is lined up by content around it (PairAlignmentRequest::center), which sets the leads above to the
    // frame. Not part of the comparison's identity: the leads found are.
    double source_lead_near = 0.0;
    double test_lead_near = 0.0;

    ComparedRange compared_range() const {
        return {range_start, range_end, range_in_frames, range_in_milliseconds && !range_in_frames};
    }
    // A range of time, from `start` to `end` in milliseconds (time_range_of).
    void set_time_range(long long start_ms, long long end_ms) {
        set_compared_range(time_range_of(start_ms, end_ms));
    }
    // The range `range`, in its unit.
    void set_compared_range(const ComparedRange& range) {
        range_start = range.start;
        range_end = range.end;
        range_in_frames = range.in_frames;
        range_in_milliseconds = range.in_milliseconds && !range.in_frames;
    }
    // A time of this range (range_start or range_end, not of frames) in milliseconds.
    long long range_time_ms(long long value) const { return range_in_milliseconds ? value : value * 1000; }
    CropChoice crop_choice() const { return CropChoice(crop_mode, manual_source_crop, manual_test_crop); }
    bool has_lead() const { return source_lead_frames != 0 || test_lead_frames != 0; }
    // The offset (test minus reference) a lead given as a time centres lining up on, at `fps`; nothing without.
    std::optional<long long> lead_center(double fps) const {
        if (source_lead_near > 0 && fps > 0) {
            return -std::llround(source_lead_near * fps);
        }
        if (test_lead_near > 0 && fps > 0) {
            return std::llround(test_lead_near * fps);
        }
        return std::nullopt;
    }
    // The keys of FFmpeg's metrics these options ask for, in the registry's
    // order.
    std::vector<std::string> requested_metrics() const;
    // Whether these options ask for one of FFmpeg's metrics.
    bool metric_enabled(std::string_view key) const;
    // Turns one of FFmpeg's metrics on or off. Throws std::invalid_argument
    // for a metric that is not FFmpeg's.
    void set_metric_enabled(std::string_view key, bool enabled);
    // Whether metric `key` is set to the GPU: CAMBI, CIEDE2000 and MS-SSIM (with MS-SSIM YUV and its planes) by
    // their own choice, every other one by VMAF's (vmaf_on_gpu), which VMAF YUV and HDR VMAF follow.
    bool on_gpu_chosen(std::string_view key) const;

    bool operator==(const VmafOptions&) const = default;
};

// The metrics with a GPU/CPU choice of their own (VmafOptions::on_gpu_chosen): the metric, its option's name (the
// Options panel's field; Settings keeps the default as default_<field>), and the option.
struct MetricGpuRoute {
    std::string_view key;
    std::string_view field;
    bool VmafOptions::*on_gpu;
};
inline constexpr std::array<MetricGpuRoute, 3> metric_gpu_routes{{
    {"cambi", "cambi_on_gpu", &VmafOptions::cambi_on_gpu},
    {"ciede2000", "ciede2000_on_gpu", &VmafOptions::ciede2000_on_gpu},
    {"ms_ssim", "ms_ssim_on_gpu", &VmafOptions::ms_ssim_on_gpu},
}};

// The metrics switched on by a compute_<key> field of their own (VMAF, VMAF
// NEG, XPSNR, CAMBI ...), in the registry's order: not PSNR and SSIM (libvmaf
// features, in extra_features), and not the planes, which come with their
// metric's tick (MetricDefinition::plane_of).
const std::vector<std::string_view>& switched_metrics();

// The metrics `options` and `extra` (the metrics FFmpeg does not calculate)
// tick, in the registry's order: a plane with its metric, as it has no tick
// of its own (the registry lists a metric before its planes).
std::vector<std::string> ticked_metrics(const VmafOptions& options, const std::set<std::string>& extra);

}  // namespace vml
