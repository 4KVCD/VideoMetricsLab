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
    double cpu;  // Milliseconds per 1080p frame
    double gpu;
};

// Baseline 1080p frame times (ms) measured on an RTX 3070 + Core i7-10700 for the main
// GPU/CPU metrics, with remaining metrics estimated relative to those.
constexpr std::array<Typical, 23> typical{{
    {"vmaf", 7.8, 2.2},         {"vmaf_neg", 7.8, 2.2},       {"vmaf_v1", 20.0, 2.5},   {"vmaf_hdr", 30.0, 2.5},
    {"psnr", 0.6, 0.1},         {"ssim", 1.5, 0.2},           {"psnr_yuv", 0.9, 0.2},   {"psnr_yuv_mse", 0.9, 0.2},
    {"ssim_yuv", 2.3, 0.3},     {"xpsnr", 2.5, 0.3},          {"ms_ssim", 8.0, 1.4},    {"ms_ssim_yuv", 12.0, 1.9},
    {"psnr_hvs", 10.0, 0.5},    {"cambi", 20.0, 1.6},         {"ciede2000", 15.0, 1.5}, {"vmaf_yuv", 16.0, 3.5},
    {"3ssim", 0.9, 0.6},        {"hdr_psnr", 0.8, 0.3},       {"hdr_ssim", 1.1, 0.7},   {"hdr_ms_ssim", 1.3, 0.9},
    {"ssimulacra2", 60.0, 8.0}, {"butteraugli", 110.0, 7.0}, {"cvvdp", 300.0, 13.0},
}};
constexpr double decoding = 2.6;  // Both videos sharing a single hardware decoder
constexpr double full_hd_pixels = 1920.0 * 1080.0;

// Returns true if `key` is `metric` itself or one of its component planes.
bool calculates(std::string_view key, std::string_view metric) {
    const MetricDefinition* const found = find_metric(key);
    return key == metric || (found != nullptr && found->plane_of == metric);
}

}  // namespace

double typical_seconds_per_frame(const PassState& pass, long long pixels) {
    // Decode, CPU scoring, and GPU scoring overlap; the slowest stage determines frame time.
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
