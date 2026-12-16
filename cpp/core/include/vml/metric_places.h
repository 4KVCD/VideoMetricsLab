// Where a run's metrics are scored: which the app scores itself, which follow VMAF's
// place on the GPU, and whether two parts of a run share one decode.
#pragma once

#include <string>
#include <string_view>
#include <vector>

#include "vml/cancel.h"
#include "vml/hardware_decoding.h"
#include "vml/options.h"
#include "vml/video.h"

namespace vml {

// Whether the app may score PSNR, SSIM and XPSNR itself: its libvmaf is
// bundled, and the environment variable VML_CPU_METRICS does not send them
// to FFmpeg ("ffmpeg").
bool cpu_metrics_in_app();

// Whether `key` is PSNR, SSIM, XPSNR, PSNR YUV or SSIM YUV: the metrics the
// app scores itself with libvmaf's CPU extractors, where the GPU scores the
// others (VMAF, NEG and VMAF v1); FFmpeg's filters score the first three
// otherwise, and the 6:1:1 two not at all.
bool is_cpu_metric(std::string_view key);

// Whether the CPU metrics `keys` are scored on every frame whatever the GPU's
// metrics subsample: XPSNR alone, as run_cpu_metrics scores it. They cannot
// share a pass that scores fewer frames.
bool cpu_metrics_need_every_frame(const std::vector<std::string>& keys, int n_subsample);

// Whether a run of VMAF on the GPU and PSNR, SSIM and XPSNR in the app should
// score both from one decode of each video (plan_tasks's share_decode): when
// the app scores those (cpu_metrics_in_app) and a second decode of the videos
// would cost about as much again: either video decoded on the CPU (GPU
// decoding off, no GPU decoder for it on this PC, or film grain only the
// app's decoder adds), or both on a GPU whose decoder the two parts would
// share and which sets the pace at 4K (RTX 5090, a 4K HEVC remux against itself:
// VMAF and NEG 267 frames a second with the decoder 90% busy, with PSNR beside
// them in a task of its own 150). On this PC's decoders (`capabilities`,
// DecodingCapabilities::remembered).
bool shares_decode(const VideoInfo& source, const VideoInfo& test, const VmafOptions& options,
                   const DecodingCapabilities& capabilities);

// Whether Vship scores the pictures VMAF's pass on the GPU decodes as it would its own pass's, to the last bit
// (plan_tasks's share_vship), as far as it is known before the run: no resolution test; both videos decoded in the app,
// in a form that is the same for both libraries (vmaf_form_refusal), by decoders that feed both
// (GpuDecoder::feeds_two_libraries: not vvdec-vulkan, checked on an RTX 5090 alone). On this PC's decoders
// (`capabilities`). False where it cannot be told: Vship's metrics then have passes of their own.
bool feeds_vship(const VideoInfo& source, const VideoInfo& test, const VmafOptions& options,
                 const DecodingCapabilities& capabilities);

// Whether metric `key` follows VMAF's place when VMAF is set to the GPU: CAMBI, CIEDE2000, MS-SSIM, MS-SSIM YUV
// (engine_takes_cpu_metric), VMAF YUV with its U and V, and HDR VMAF's features go to the Vulkan engine with it where the engine scores VMAF, and stay on the CPU
// otherwise.
bool follows_vulkan_engine(std::string_view key);

// Where the metrics that follow VMAF's place (follows_vulkan_engine) run when VMAF is set to the GPU: on the Vulkan
// engine's GPU where the engine scores VMAF here, else on the CPU. Where VMAF is libvmaf's CUDA code, or the
// engine's check failed, the engine is not trusted on that GPU.
struct EnginePlace {
    bool on_engine = false;
    int device = -1;  // the engine's GPU (Vulkan's number), -1 where the check named none
};

// The place the GPU's check (gpu_vmaf_backend) gives them, asked under `cancel`.
EnginePlace engine_place(const CancelToken& cancel);

}  // namespace vml
