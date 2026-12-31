#pragma once

#include <array>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "vml/video.h"

namespace vml {

// Canonical decoder backend identifiers used by GpuFrameStream and errors.
// VA-API plans retain the selected DRM node even in a separate worker.
inline constexpr std::string_view vaapi_prefix = "vaapi:";
inline constexpr std::string_view nvidia_decoder = "nvidia";
inline constexpr std::string_view intel_decoder = "intel";
inline constexpr std::string_view amd_decoder = "amd";
inline constexpr std::string_view apple_decoder = "apple";
// In-app software decoder backed by FFmpeg's libavcodec.
inline constexpr std::string_view software_decoder = "software";
// GPU VVC decoder (vvdec-vulkan): hands frames directly to Vulkan VMAF or
// copies into imported host memory for Vship and CPU scorers.
inline constexpr std::string_view vvdec_decoder = "vvdec";
// The pinned VVdeC external-memory interface requires Win32 handles.
#ifdef __linux__
inline constexpr bool vvdec_host_pictures = true;
#else
inline constexpr bool vvdec_host_pictures = false;
#endif
// Vulkan compute ProRes 422 decoder (FFmpeg Vulkan inside software_frames):
// hands luma directly to Vulkan VMAF; falls back to software on failure.
inline constexpr std::string_view vulkan_decoder = "vulkan";

// Returns true if `decoder` runs on its own Vulkan device (exports/imports
// Vulkan memory and signals a timeline semaphore).
constexpr bool decodes_with_vulkan(std::string_view decoder) {
    return decoder == vvdec_decoder || decoder == vulkan_decoder;
}

// Eligibility for zero-copy GPU handover to GPU metrics (AMD and Vulkan
// decoders only hand over unscaled frames).
enum class HandOver { never, when_unscaled, always };

// Standard capabilities tracked across GPU vendor decoders; missing entries
// must be documented in GpuDecoder::gaps (enforced by gpu_frames_test).
enum class Capability {
    decodes_in_app,       // in-process decoder library (no FFmpeg frame pipes)
    hands_over,           // zero-copy GPU handover to GPU metrics
    scales_in_two_steps,  // two-step downscale/upscale for resolution tests
    feeds_two_libraries,  // shares one GPU pass between VMAF and Vship
    takes_other_chroma,   // supports 4:2:2 / 4:4:4 (and ProRes 422)
};
inline constexpr std::array all_capabilities{Capability::decodes_in_app, Capability::hands_over,
                                             Capability::scales_in_two_steps, Capability::feeds_two_libraries,
                                             Capability::takes_other_chroma};

// Reason a vendor decoder lacks a capability: hardware limit, design choice, or unimplemented.
enum class GapKind { hardware, decided, todo };
struct Gap {
    Capability capability;
    GapKind kind;
    std::string_view why;
};

// A command-line method can be shared by multiple vendor routes. The route
// identifies the decoder in a plan, while the method is what FFmpeg accepts.
struct FfmpegAcceleration {
    std::string_view method;
    std::string_view output_format;
    std::span<const std::string_view> codecs = {};
    bool downloads = false;  // Returns CPU frames if no output format is requested.
    bool supports(std::string_view codec) const;
};

// Static capability descriptor for a decoder backend. Callers query this table
// rather than branching on decoder names so new vendor support is data-driven.
struct GpuDecoder {
    std::string_view name;

    GpuVendor vendor = GpuVendor::none;
    std::string_view route = {};       // Stable identifier in plans and diagnostics.
    FfmpegAcceleration ffmpeg = {};    // Empty for in-process-only decoders.

    // In-process decoder properties.
    std::string_view library = {};  // native library name (empty = FFmpeg pipes)
    std::span<const std::string_view> app_codecs = {};  // what it decodes there (decodes_codec)
    HandOver hand_over = HandOver::never;
    bool cuda_copies = false;          // supports CUDA page-locked host copies and GPU luma handover
    bool scales_in_two_steps = false;  // supports resolution-test two-step scaling
    // True if VMAF and Vship can safely score frames in the same process on
    // this vendor's GPU without changing scores; otherwise Vship runs separately.
    bool feeds_two_libraries = false;
    // Verified with a single GPU task at a time on a small integrated GPU.
    bool shares_when_serial = false;
    // True if decoder supports 8/10-bit 4:2:2 and 4:4:4 (probed via `probe`).
    bool takes_other_chroma = false;
    std::string_view probe = {};

    // Explicit rationale for every Capability this vendor decoder lacks.
    std::span<const Gap> gaps = {};

    std::string_view label() const;
};

// Returns true if `decoder` implements `capability`.
bool has_capability(const GpuDecoder& decoder, Capability capability);

// All decoder rows (four GPU vendors, Vulkan ProRes, software, and vvdec).
std::span<const GpuDecoder> gpu_decoders();

// Looks up a decoder row by name (returns an all-false sentinel row if unknown).
const GpuDecoder& gpu_decoder(std::string_view name);

// Looks up a decoder row by GpuVendor (excluding Apple) or plan route; nullptr if none.
const GpuDecoder* decoder_of_vendor(GpuVendor vendor);
const GpuDecoder* decoder_for_route(std::string_view route);

// Maps CLI `--gpu-decode` vendor tokens to GpuVendor and lists all valid tokens.
std::optional<GpuVendor> gpu_vendor_named(std::string_view word);
std::vector<std::string> gpu_maker_words();

// Returns true if libvmaf CUDA can consume frames from `decoder` (via GPU copy
// or host upload from software/Vulkan).
bool libvmaf_cuda_takes(std::string_view decoder);

// Returns true if `decoder` can DMA directly into caller-pinned host memory (pin()).
bool copies_into_known_memory(std::string_view decoder);

}  // namespace vml
