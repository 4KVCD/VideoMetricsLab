// Metric placement decisions: which metrics run in-app, which follow Vulkan
// VMAF onto the GPU, and when passes share a single decode.
#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "vml/cancel.h"
#include "vml/geometry.h"
#include "vml/hardware_decoding.h"
#include "vml/options.h"
#include "vml/video.h"

namespace vml {

// Returns true if in-app CPU libvmaf scoring is enabled (library bundled and
// VML_CPU_METRICS != "ffmpeg").
bool cpu_metrics_in_app();

// Returns true for metrics scored via libvmaf's CPU extractors (PSNR, SSIM,
// XPSNR, PSNR YUV, SSIM YUV).
bool is_cpu_metric(std::string_view key);

// Returns true if `keys` must decode every frame regardless of subsampling
// (XPSNR requires a full-rate side scorer on a sampled pass).
bool cpu_metrics_need_every_frame(const std::vector<std::string>& keys, int n_subsample);

struct SharedDecodeEligibility {
    bool cpu_metrics;
    bool side_scorers;
};

// With comparison dimensions, also check whether both decoders can feed Vship.
SharedDecodeEligibility decode_sharing(const VideoInfo& source, const VideoInfo& test, const VmafOptions& options,
                             const DecodingCapabilities& capabilities, std::optional<Size> side_size);

inline bool shares_decode(const VideoInfo& source, const VideoInfo& test, const VmafOptions& options,
                          const DecodingCapabilities& capabilities) {
    return decode_sharing(source, test, options, capabilities, std::nullopt).cpu_metrics;
}

// True if `video` is a VVC that the GPU VVC decoder (vvdec-vulkan) decodes for this comparison.
bool decodes_on_vvdec_vulkan(const VideoInfo& video, const VmafOptions& options);

// Returns true if those of `keys` that are 3-SSIM or HDR metrics can be scored from the pictures of another metric's
// pass. The pass refuses the same videos (StructuralBeside), but by then it is too late to run both side by side.
bool structural_can_share(const std::vector<std::string>& keys, const VideoInfo& source, const VideoInfo& test,
                          const VmafOptions& options);

// Returns true if `key` offloads to the Vulkan engine whenever VMAF runs on it
// (CAMBI, CIEDE2000, MS-SSIM, MS-SSIM YUV, VMAF YUV U/V, and HDR VMAF features).
bool follows_vulkan_engine(std::string_view key);

// Resolved placement for follows_vulkan_engine() metrics: on Vulkan `device`
// when Vulkan VMAF passed its probe, else CPU.
struct EnginePlace {
    bool on_engine = false;
    int device = -1;  // Vulkan device index, or -1 if unspecified
};

// Queries gpu_vmaf_backend() under `cancel` to determine EnginePlace.
EnginePlace engine_place(const CancelToken& cancel);

}  // namespace vml
