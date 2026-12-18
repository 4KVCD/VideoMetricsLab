// Synthesizes composite YUV metrics (VMAF YUV and 6:1:1 PSNR/SSIM YUV) from plane scores.
// Private to vml_core.
#pragma once

#include <array>
#include <string>
#include <string_view>
#include <vector>

#include "vml/results.h"

namespace vml::job_parts {

// Maps a 6:1:1 composite metric key to its Y, U, and V plane keys.
struct PlanesMetric {
    std::string_view key, y, u, v;
};
inline constexpr std::array<PlanesMetric, 3> planes_metrics{{{"psnr_yuv", "psnr_yuv_y", "psnr_yuv_u", "psnr_yuv_v"},
                                                             {"psnr_yuv_mse", "psnr_yuv_y", "psnr_yuv_u", "psnr_yuv_v"},
                                                             {"ssim_yuv", "ssim_yuv_y", "ssim_yuv_u", "ssim_yuv_v"}}};

// Synthesizes VMAF YUV (and its Y plane) when requested and VMAF + U/V are present.
void make_vmaf_yuv(MetricResultSet& results, const std::vector<std::string>& asked);
// Returns the exact-score Y-plane result for `y` (or its plain metric alias), else nullptr.
const FrameMetricResult* exact_luma(const MetricResultSet& results, std::string_view y);
// Synthesizes requested 6:1:1 metrics from exact Y, U, and V plane scores.
void make_611(MetricResultSet& results, const std::vector<std::string>& asked);

}  // namespace vml::job_parts
