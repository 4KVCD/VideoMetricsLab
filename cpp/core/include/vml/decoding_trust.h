// Per-run trust flags tracking decoders and features disabled after a runtime
// failure: GPU decoding, vvdec-vulkan, Vulkan ProRes, and range seeking.
#pragma once

#include <optional>
#include <string>
#include <string_view>

#include "vml/decode_errors.h"

namespace vml {

// Marks GPU video decoding as untrusted for the rest of the run after an in-app
// decoder detects corruption or failure (e.g., NVDEC/D3D11VA corruption under
// heavy external GPU load, which FFmpeg -hwaccel ignores). Keeps the first
// reason. Process-wide; reset by trust_gpu_decoding() at the start of a run
// (which also re-enables vvdec-vulkan, Vulkan ProRes, and range seeking).
void distrust_gpu_decoding(const std::string& reason);
std::optional<std::string> gpu_decoding_distrusted();
void trust_gpu_decoding();

// Formats a status line for a mid-stream in-app decode failure, naming the
// failed decoder and the fallback (e.g., "through FFmpeg").
std::string decoding_failed_status(const GpuDecodeFailedError& error, std::string_view instead);

// vvdec-vulkan state: enabled when GPU decoding and VVC-on-GPU are both on and
// vvdec-vulkan has not been disabled in this run. Disabling it falls back to
// CPU VVdeC while leaving other GPU decoders trusted. Process-wide; reset by
// trust_gpu_decoding().
bool vvdec_wanted(bool gpu_decode, bool vvc_on_gpu);
void turn_off_vvdec_vulkan(const std::string& reason);
bool vvdec_turned_off();
// File-existence check for vvdec-vulkan (does not load the library); controls
// visibility of the VVC decoder option in the UI.
bool vvdec_vulkan_bundled();

// Disables FFmpeg's Vulkan ProRes decoder for the rest of the run after a
// refusal, failure, or crash; subsequent passes use the software decoder while
// other GPU decoders stay trusted. Reset by trust_gpu_decoding().
void note_vulkan_prores_failed(const std::string& reason);
bool vulkan_prores_turned_off();
// HardwareDecoding hwaccel token representing the Vulkan ProRes decoder.
inline constexpr std::string_view vulkan_prores_hwaccel = "vulkan";

// Disables range seeking for the rest of the run after a SeekRefused failure
// (propagated to child processes via run_isolated). Reset by trust_gpu_decoding().
void turn_off_range_seek(const std::string& reason);
bool range_seek_turned_off();

}  // namespace vml
