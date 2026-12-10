// The YUV metrics made of their planes' scores: VMAF YUV, and PSNR's and SSIM's
// 6:1:1 ones. Private to vml_core.
#pragma once

#include <array>
#include <string>
#include <string_view>
#include <vector>

#include "vml/results.h"

namespace vml::job_parts {

// A 6:1:1 metric of the CPU's libvmaf and its planes' keys (made_of_exact_planes).
struct PlanesMetric {
    std::string_view key, y, u, v;
};
inline constexpr std::array<PlanesMetric, 3> planes_metrics{{{"psnr_yuv", "psnr_yuv_y", "psnr_yuv_u", "psnr_yuv_v"},
                                                             {"psnr_yuv_mse", "psnr_yuv_y", "psnr_yuv_u", "psnr_yuv_v"},
                                                             {"ssim_yuv", "ssim_yuv_y", "ssim_yuv_u", "ssim_yuv_v"}}};

// Adds VMAF YUV (and its Y plane) where `asked` has it and `results` its parts.
void make_vmaf_yuv(MetricResultSet& results, const std::vector<std::string>& asked);
// The Y plane `y` of `results` with its scores as calculated; null where it has none.
const FrameMetricResult* exact_luma(const MetricResultSet& results, std::string_view y);
// Adds each of planes_metrics that `asked` has and `results` has the planes of.
void make_611(MetricResultSet& results, const std::vector<std::string>& asked);

}  // namespace vml::job_parts
