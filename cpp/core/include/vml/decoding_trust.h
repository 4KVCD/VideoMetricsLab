// What a run no longer does once a decoder has failed or refused in it: decode on
// the GPU, decode VVC with vvdec-vulkan or ProRes with FFmpeg's Vulkan decoder,
// seek to a range.
#pragma once

#include <optional>
#include <string>
#include <string_view>

#include "vml/decode_errors.h"

namespace vml {

// The GPU's video decoding found wrong in this run: another program loading
// the GPU heavily can make its decoder give wrong pictures, which FFmpeg's
// -hwaccel decoding does not notice at all (an RTX 5090: NVDEC's pictures
// wrong under a long compute dispatch of another process, FFmpeg's and
// D3D11VA's too). Once the app's decoder has seen it fail, nothing more of
// the run decodes on the GPU (ffmpeg_run.cpp's and perceptual_routing.cpp's re-runs).
// Process-wide, as the GPU is; `reason`: what the decoder said, the first one
// kept. Reset when a run starts (trust_gpu_decoding, which also turns the two Vulkan decoders below on again).
void distrust_gpu_decoding(const std::string& reason);
std::optional<std::string> gpu_decoding_distrusted();
void trust_gpu_decoding();

// The status shown when decoding in the app failed after it had started,
// naming the GPU's decoder or the app's own, and what decodes the video
// instead (`instead`: the caller's fallback, e.g. "through FFmpeg").
std::string decoding_failed_status(const GpuDecodeFailedError& error, std::string_view instead);

// Whether a run wants vvdec-vulkan for its VVC videos: GPU decoding on (`gpu_decode`), the VVC decoder on the GPU
// (`vvc_on_gpu`, Settings' VVC decoder), and not turned off in this run. Once it has refused, failed or crashed
// (turn_off_vvdec_vulkan), the passes after decode VVC with the app's VVdeC on the CPU; the other GPU decoders stay
// trusted. Process-wide, as the GPU is (each child process keeps its own); trust_gpu_decoding clears it as a run
// starts.
bool vvdec_wanted(bool gpu_decode, bool vvc_on_gpu);
void turn_off_vvdec_vulkan(const std::string& reason);
bool vvdec_turned_off();
// Whether vvdec-vulkan's library is in the app (a file check: the library is not loaded), as the window's choice of
// the VVC decoder is shown only then.
bool vvdec_vulkan_bundled();

// FFmpeg's Vulkan decoder of ProRes refused, failed or crashed in this run: the passes after decode ProRes with the
// software decoder (decoder_here); the other GPU decoders stay trusted. Process-wide, and cleared as a run starts, as
// vvdec-vulkan's.
void note_vulkan_prores_failed(const std::string& reason);
bool vulkan_prores_turned_off();
// The name a plan (HardwareDecoding) has for that decoder: its row's hwaccel (gpu_decoders.cpp).
inline constexpr std::string_view vulkan_prores_hwaccel = "vulkan";

// No more seeks in this run: one was refused (SeekRefused). trust_gpu_decoding
// clears it as a run starts. The processes the run then starts keep it
// (run_isolated).
void turn_off_range_seek(const std::string& reason);
bool range_seek_turned_off();

}  // namespace vml
