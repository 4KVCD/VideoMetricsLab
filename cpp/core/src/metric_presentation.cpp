#include "vml/metric_presentation.h"

#include <algorithm>
#include <array>

#include "vml/metrics.h"
#include "vml/translatable.h"

namespace vml {

namespace {

constexpr std::array<std::string_view, 10> general_purpose_keys{{
    "vmaf",
    "vmaf_neg",
    "vmaf_v1",
    "vmaf_hdr",
    "psnr",
    "ssim",
    "xpsnr",
    "ssimulacra2",
    "butteraugli",
    "cvvdp",
}};

constexpr std::array<std::string_view, 5> harmonic_mean_keys{{
    "vmaf",
    "vmaf_neg",
    "vmaf_v1",
    "vmaf_hdr",
    "vmaf_yuv",
}};

// Human-readable quality band descriptions matching the threshold tables in metrics.cpp.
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
      vmaf_ranges, "the app's VMAF bands, vmaf_thresholds in metrics.cpp"}},
    {"vmaf_neg",
     {N_("VMAF without credit for sharpening or contrast boost"),
      N_("VMAF No Enhancement Gain (NEG): disables credit for sharpening and contrast boosts, so sharpened encodes score slightly lower than standard VMAF. 0–100, higher is better."),
      vmaf_ranges, "the app's VMAF bands, vmaf_thresholds in metrics.cpp"}},
    {"vmaf_v1",
     {N_("Netflix's next-generation VMAF v1 models"),
      N_("Netflix VMAF v1 models, computed in the same pass as VMAF v0.6.1. 0–100 (up to 110 for the 4K model), higher is better."),
      vmaf_ranges, "the app's VMAF bands, vmaf_thresholds in metrics.cpp"}},
    {"3ssim",
     {N_("Structure weighted by edges, textures and smooth areas"),
      N_("Three-component SSIM gives edges half the weight and divides the rest between texture and smooth areas. Higher is better."),
      ssim_ranges, "the app's SSIM bands, ssim_thresholds in metrics.cpp"}},
    {"hdr_psnr",
     {N_("Luminance error in PU21 units (dB)"),
      N_("PU21 PSNR compares absolute luminance on two PQ videos. Higher is better."),
      psnr_ranges, "the app's PSNR bands, psnr_thresholds in metrics.cpp"}},
    {"hdr_ssim",
     {N_("Structural similarity on PU21 luminance"),
      N_("PU21 SSIM compares local structure on two PQ videos. Higher is better."),
      ssim_ranges, "the app's SSIM bands, ssim_thresholds in metrics.cpp"}},
    {"hdr_ms_ssim",
     {N_("Five-scale structural similarity on PU21 luminance"),
      N_("PU21 MS-SSIM compares structure at five scales on two PQ videos. Higher is better."),
      ssim_ranges, "the app's SSIM bands, ssim_thresholds in metrics.cpp"}},
    {"vmaf_hdr",
     {N_("Perceptual VMAF for PQ (HDR10) video"),
      N_("Netflix HDR VMAF: converts both videos to ICtCp (PQ) and scores with HDR models. PQ (HDR10) only; non-PQ videos skip HDR VMAF while scoring other metrics. Higher is better."),
      vmaf_ranges, "the app's VMAF bands, vmaf_thresholds in metrics.cpp"}},
    {"psnr",
     {N_("Luma pixel error in dB"),
      N_("Peak signal-to-noise ratio of the luma (Y) plane based on mean squared pixel error. In dB, higher is better."),
      psnr_ranges, "the app's PSNR bands, psnr_thresholds in metrics.cpp"}},
    {"ssim",
     {N_("Luma structural similarity"),
      N_("Structural similarity (SSIM) of the luma (Y) plane, measuring local structure, contrast, and brightness preservation. Up to 1, higher is better."),
      ssim_ranges, "the app's SSIM bands, ssim_thresholds in metrics.cpp"}},
    {"psnr_yuv",
     {N_("6:1:1 YUV PSNR averaged in dB (JVET CTC)"),
      N_("6:1:1 weighted YUV PSNR ((6×Y + Cb + Cr) / 8) averaged across frames in dB, matching JVET common test conditions. Slightly higher than MSE-averaged PSNR YUV. In dB, higher is better."),
      psnr_ranges, "the app's PSNR bands, psnr_thresholds in metrics.cpp"}},
    {"psnr_yuv_mse",
     {N_("6:1:1 YUV PSNR averaged by MSE (MSU VQMT)"),
      N_("6:1:1 weighted YUV PSNR averaging squared errors across planes and frames before converting to dB, matching MSU VQMT. Slightly lower than dB-averaged PSNR YUV when a few frames or one plane degrade sharply. In dB, higher is better."),
      psnr_ranges, "the app's PSNR bands, psnr_thresholds in metrics.cpp"}},
    {"ssim_yuv",
     {N_("6:1:1 YUV SSIM (MSU convention)"),
      N_("6:1:1 weighted SSIM ((6×Y + Cb + Cr) / 8) across luma and chroma planes, matching MSU codec comparisons. Up to 1, higher is better."),
      ssim_ranges, "the app's SSIM bands, ssim_thresholds in metrics.cpp"}},
    {"xpsnr",
     {N_("Perceptually weighted luma PSNR"),
      N_("Extended perceptually weighted PSNR (XPSNR) of the luma (Y) plane, weighting each block's error by visual sensitivity. In dB, higher is better."),
      N_("VideoMetricsLab bands: >38 dB excellent, 35–38 very good, 33–35 good, 30–33 minor loss, 27–30 visible loss, <27 poor."),
      "the app's XPSNR bands, xpsnr_thresholds in metrics.cpp"}},
    {"ms_ssim",
     {N_("Multi-scale luma SSIM (5 scales)"),
      N_("Multi-scale SSIM of the luma (Y) plane across five resolution scales (Wang et al. 2003), matching MSU codec comparisons. Up to 1, higher is better."),
      ssim_ranges, "the app's SSIM bands, ssim_thresholds in metrics.cpp"}},
    {"ms_ssim_yuv",
     {N_("6:1:1 YUV multi-scale SSIM"),
      N_("6:1:1 weighted MS-SSIM ((6×Y + Cb + Cr) / 8) across luma and chroma planes. Up to 1, higher is better."),
      ssim_ranges, "the app's SSIM bands, ssim_thresholds in metrics.cpp"}},
    {"psnr_hvs",
     {N_("Contrast-masked DCT PSNR (Xiph Daala)"),
      N_("PSNR-HVS-M: 8×8 DCT block error weighted by human contrast sensitivity and masking (Ponomarenko et al. 2007; 0.8 Y + 0.1 Cb + 0.1 Cr), matching Xiph's Daala tools. In dB, higher is better."),
      psnr_ranges, "the app's PSNR bands, psnr_thresholds in metrics.cpp"}},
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
      vmaf_ranges, "the app's VMAF bands, vmaf_thresholds in metrics.cpp"}},
    {"ssimulacra2",
     {N_("JPEG XL perceptual image quality metric"),
      N_("SSIMULACRA2 (from JPEG XL): multi-scale perceptual score measuring structure, color, and edge fidelity. 100 = identical, higher is better."),
      N_("VideoMetricsLab bands at 90, 80, 70, 50, and 30; JPEG XL defines 90 as very high quality (virtually indistinguishable), 70 high, 50 medium, and 30 low."),
      "the app's SSIMULACRA2 bands, ssimulacra2_thresholds in metrics.cpp; the words: libjxl's tools/ssimulacra2 README"}},
    {"butteraugli",
     {N_("JPEG XL psychovisual difference metric (3-norm)"),
      N_("Butteraugli (from JPEG XL): psychovisual difference model. VideoMetricsLab reports the 3-norm, emphasizing larger visible artifacts over uniform noise. 0 = identical, lower is better."),
      N_("VideoMetricsLab bands: <0.5 indistinguishable, 0.5–1 subtle, 1–2 minor, 2–3 visible, 3–5 obvious, >5 severe."),
      "the app's Butteraugli bands, butteraugli_thresholds in metrics.cpp"}},
    {"cvvdp",
     {N_("Display-aware perceptual video quality (JOD)"),
      N_("ColorVideoVDP: models perceived quality across the whole video on the selected display preset. Single score per video in JOD (just-objectionable differences); higher is better."),
      N_("Authors' scale: 10 = no visible difference; each 1 JOD drop means 75% of viewers prefer the reference."),
      "ColorVideoVDP's JOD scale (Mantiuk et al. 2024), as the app's CVVDP score tooltip gives it"}},
}};

}  // namespace

MetricSection section_of(std::string_view key) {
    const std::string_view parent = scored_by(key);
    return std::ranges::find(general_purpose_keys, parent) != general_purpose_keys.end()
               ? MetricSection::general_purpose
               : MetricSection::specialized;
}

std::vector<std::string_view> metrics_in(MetricSection section) {
    std::vector<std::string_view> keys;
    for (const MetricDefinition& metric : metrics()) {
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

bool has_harmonic_mean(std::string_view key) {
    const std::string_view parent = scored_by(key);
    return std::ranges::find(harmonic_mean_keys, parent) != harmonic_mean_keys.end();
}

}  // namespace vml
