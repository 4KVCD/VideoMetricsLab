// Compatibility IDs and colour-tag mapping identifiers used to key saved
// scores. Shared between score writers and readers so changing any constant
// invalidates only the affected saved scores.
#pragma once

#include <string>
#include <string_view>

namespace vml::score_identity {

// FFmpeg libvmaf or built-in libvmaf (VMAF v0.6.1, VMAF NEG, VMAF v1, PSNR, SSIM).
inline constexpr std::string_view libvmaf = "ffmpeg-libvmaf-v1";

// XPSNR weighted by reference activity (v1 mistakenly weighted by test activity).
inline constexpr std::string_view xpsnr = "ffmpeg-xpsnr-v2";

// Vship GPU score IDs: v2 for Vship-fast (matching libjxl and pycvvdp), v1 for
// stock Vship 5.1.2 (and legacy HIP/CUDA/app builds). Each video row selects one
// VshipBuild and only reuses scores from that build since they differ slightly.
// Legacy v1 scores are invalidated on colour-handling mismatches (stale_score in
// score_validity.cpp).
//
// CPU SSIMULACRA2 and Butteraugli keep the "libjxl-cpu-v1" suffix from libjxl
// 0.12.0; auto/fallback requests accept either GPU or CPU per Vship build.
// Older Vship 5.1 scores embedded the version ("<key>-vship-5.1.0-gpu-v1").
// The Linux CUDA source build scores SSIMULACRA2 differently from the
// distributed Windows CUDA binary, even on identical input planes. Use a
// distinct revision that legacy readers cannot mistake for stock GPU v1.
inline constexpr std::string_view linux_cuda_ssimu2 = "ssimulacra2-vship-linux-cuda-v1";
inline constexpr std::string_view linux_cuda_or_cpu = "ssimulacra2-vship-linux-cuda-or-libjxl-v1";
inline constexpr std::string_view vship_gpu_suffix = "-vship-gpu-v2";
inline constexpr std::string_view vship51_gpu_suffix = "-vship-gpu-v1";
inline std::string vship_gpu(std::string_view key) { return std::string(key) + std::string(vship_gpu_suffix); }
inline std::string vship51_gpu(std::string_view key) { return std::string(key) + std::string(vship51_gpu_suffix); }
inline bool is_vship51_gpu(std::string_view key, std::string_view id) {
    const std::string prefix = std::string(key) + "-vship-";
    return id.starts_with(prefix) && id.ends_with("-gpu-v1");
}
// 3-SSIM and the HDR (PU21) metrics: the GPU's and the CPU's scores agree to within a millionth (HDR PSNR: 0.0001 dB),
// so either answers for the other. The "cpu" in the name is from before the GPU's were saved as the same.
inline std::string structural(std::string_view key) {
    return std::string(key) + (key == "3ssim" ? "-structural-cpu-v2" : "-structural-cpu-v1");
}
// Their implementation versions. v3: 3-SSIM from FFmpeg's gray pictures of the video's own luma. Those of v2 could
// hold a converted luma (stale_score).
inline constexpr std::string_view structural_v1 = "structural-v1";
inline constexpr std::string_view structural_v2 = "structural-v2";
inline constexpr std::string_view structural_v3 = "structural-v3";
inline std::string libjxl_cpu(std::string_view key) { return std::string(key) + "-libjxl-cpu-v1"; }
inline constexpr std::string_view gpu_or_cpu_suffix = "-auto-or-libjxl-cpu-v1";
inline std::string gpu_or_cpu(std::string_view key) { return std::string(key) + std::string(gpu_or_cpu_suffix); }
inline constexpr std::string_view vship51_gpu_or_cpu_suffix = "-vship51-or-libjxl-cpu-v1";
inline std::string vship51_gpu_or_cpu(std::string_view key) {
    return std::string(key) + std::string(vship51_gpu_or_cpu_suffix);
}

// True if `id` is a stock Vship 5.1 GPU score ID.
inline bool is_vship51_id(std::string_view id) {
    return id.ends_with(vship51_gpu_suffix) || is_vship51_gpu("ssimulacra2", id) || is_vship51_gpu("butteraugli", id);
}
// True if `id` is a Vship-fast GPU score ID.
inline bool is_vship_fast_id(std::string_view id) { return id.ends_with(vship_gpu_suffix); }

// Film-grain synthesis identifiers recorded with scores (film_grain_identity in
// film_grain_scoring.h): H.274 via VVdeC, AFGS1 via FFmpeg, AV2 via splot (keeps
// the legacy "av2-dav2d-v1" tag), or "without" when grain is omitted. AV1 grain
// is identical across decoders so scores omit it; `film_grain_av1` is used only
// for non-Windows route comparisons (film_grain_route_identity).
// h274-vvdec-v2 reflects per-picture grain seeds (VVdeC #486); later minor fixes
// (#486 review, #490 Cr scale) keep v2 to avoid invalidating saved scores.
inline constexpr std::string_view film_grain_h274 = "h274-vvdec-v2";
inline constexpr std::string_view film_grain_afgs1 = "afgs1-ffmpeg-v1";
inline constexpr std::string_view film_grain_av1 = "av1-v1";
inline constexpr std::string_view film_grain_av2 = "av2-dav2d-v1";
inline constexpr std::string_view film_grain_left_out = "without";

// Colour-tag mapping versions recorded with perceptual scores. Older versions
// are invalidated only for video pairs where the fix changes the result
// (stale_score in score_validity.cpp):
// - GPU (ffvship-5.1.1): /2 shares chroma siting, /3 shares colour matrix,
//   /4 shares all missing colour tags (with_shared_colours).
// - CPU (vship-5.1.1): /2 converts scaled video to RGB after tagging, /3 shares
//   colour matrix, /4 fixes 8-bit YUV->RGB precision, /5 shares missing colour tags.
inline constexpr std::string_view vship_colour_tags = "ffvship-5.1.1/4";
inline constexpr std::string_view cpu_colour_tags = "vship-5.1.1/5";
// Previous versions before sharing missing colour tags (colours_lent).
inline constexpr std::string_view vship_colour_tags_unlent = "ffvship-5.1.1/3";
inline constexpr std::string_view cpu_colour_tags_unlent = "vship-5.1.1/4";
// CPU version before the 8-bit 4:2:0/4:2:2 RGB precision fix (~2/255 too dark).
inline constexpr std::string_view cpu_colour_tags_8_bit_rgb = "vship-5.1.1/3";
// Versions before sharing missing colour matrices (matrix_shared).
inline constexpr std::string_view vship_colour_tags_unshared_matrix = "ffvship-5.1.1/2";
inline constexpr std::string_view cpu_colour_tags_unshared_matrix = "vship-5.1.1/2";
// GPU version before sharing chroma siting when only one video specifies it.
inline constexpr std::string_view vship_colour_tags_unshared_siting = "ffvship-5.1.1";

// Parameter key recording the downscale target "[w,h]" for CPU SSIMULACRA2 /
// Butteraugli resolution tests. Scores lacking it were computed before the CPU
// worker received resolution-test info (scoring source vs itself) and are
// invalidated by stale_score().
inline constexpr std::string_view cpu_resample_via = "resample_via";

}  // namespace vml::score_identity
