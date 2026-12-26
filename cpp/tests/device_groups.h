// Choosing what calculates metrics in tests.
#pragma once

#include <algorithm>
#include <array>
#include <string_view>
#include <vector>

#include "vml/device_choices.h"

namespace vml::test {

// Puts `key` and its kin on `device`: VMAF's other models and VMAF YUV with VMAF, the YUV versions with PSNR, SSIM and
// MS-SSIM, and the HDR metrics with 3-SSIM.
inline void put(DeviceChoices& devices, std::string_view key, MetricDevice device) {
    static const std::vector<std::vector<std::string_view>> kin{
        {"vmaf", "vmaf_neg", "vmaf_v1", "vmaf_hdr", "vmaf_yuv"},
        {"psnr", "psnr_yuv", "psnr_yuv_mse"},
        {"ssim", "ssim_yuv"},
        {"ms_ssim", "ms_ssim_yuv"},
        {"3ssim", "hdr_psnr", "hdr_ssim", "hdr_ms_ssim"},
    };
    const auto found = std::ranges::find(kin, key, [](const auto& keys) { return keys.front(); });
    for (const std::string_view each : found != kin.end() ? *found : std::vector{key}) {
        devices.set(each, device);
    }
}

}  // namespace vml::test
