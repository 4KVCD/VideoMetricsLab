#include "typical_speeds.h"

#include <algorithm>
#include <array>
#include <string_view>

#include "vml/device.h"
#include "vml/metrics.h"

namespace vml {

namespace {

struct Typical {
    std::string_view key;
    double cpu;  // milliseconds a 1080p frame
    double gpu;
};

// Timed on an RTX 3070 with a Core i7-10700: VMAF, MS-SSIM, CAMBI, CIEDE2000, VMAF YUV and HDR VMAF on the GPU; VMAF,
// PSNR, SSIM, MS-SSIM and XPSNR on the CPU. The others are put beside those by what they cost on other PCs.
constexpr std::array<Typical, 19> typical{{
    {"vmaf", 7.8, 2.2},         {"vmaf_neg", 7.8, 2.2},       {"vmaf_v1", 20.0, 2.5},   {"vmaf_hdr", 30.0, 2.5},
    {"psnr", 0.6, 0.2},         {"ssim", 1.5, 0.4},           {"psnr_yuv", 0.9, 0.3},   {"psnr_yuv_mse", 0.9, 0.3},
    {"ssim_yuv", 2.3, 0.6},     {"xpsnr", 2.5, 0.6},          {"ms_ssim", 8.0, 1.4},    {"ms_ssim_yuv", 12.0, 1.9},
    {"psnr_hvs", 10.0, 10.0},   {"cambi", 20.0, 1.6},         {"ciede2000", 15.0, 1.5}, {"vmaf_yuv", 16.0, 3.5},
    {"ssimulacra2", 60.0, 8.0}, {"butteraugli", 110.0, 7.0}, {"cvvdp", 300.0, 13.0},
}};
constexpr double decoding = 2.6;  // both videos, on the one hardware decoder they share
constexpr double full_hd_pixels = 1920.0 * 1080.0;

// Whether `key` is the metric or one of its planes, which are calculated together.
bool calculates(std::string_view key, std::string_view metric) {
    const MetricDefinition* const found = find_metric(key);
    return key == metric || (found != nullptr && found->plane_of == metric);
}

}  // namespace

double typical_seconds_per_frame(const PassState& pass, long long pixels) {
    // The decoders, the CPU and the GPU work side by side: the slowest sets the pace.
    double cpu = 0.0;
    double gpu = 0.0;
    for (const Typical& one : typical) {
        const auto found = std::find_if(pass.metrics.begin(), pass.metrics.end(),
                                        [&one](const MetricState& metric) { return calculates(metric.key, one.key); });
        if (found != pass.metrics.end()) {
            (found->place == Device::gpu ? gpu : cpu) += found->place == Device::gpu ? one.gpu : one.cpu;
        }
    }
    const double milliseconds = std::max({decoding, cpu, gpu});
    return milliseconds / 1000.0 * (pixels > 0 ? static_cast<double>(pixels) / full_hd_pixels : 1.0);
}

}  // namespace vml
