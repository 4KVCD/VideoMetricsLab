// In-app decoder discovery, capability queries, handover eligibility, and
// backend selection for video pairs.
#pragma once

#include <filesystem>
#include <future>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "vml/decode_plan.h"
#include "vml/hardware_decoding.h"
#include "vml/video.h"

namespace vml {

// Returns true if decoding `source` and `distorted` uses a GPU decoder
// (named in `decoding`, or vvdec-vulkan for VVC when `want_vvdec` is true).
// Used to request graceful cancellation of GPU child processes (isolated.h ChildGpu).
bool decodes_on_gpu(const HardwareDecoding& decoding, const VideoInfo& source, const VideoInfo& distorted,
                    bool want_vvdec);

// Environment variable: when set to "ffmpeg", routes software-decoded videos
// through FFmpeg pipes instead of the in-app software decoder (for comparison).
inline constexpr std::string_view software_decode_variable = "VML_SOFTWARE_DECODE";

// Returns true if `backend` ("nvidia", "intel", "amd", "software") handles
// `codec`: GPU backends handle H.264/HEVC/AV1; software handles those plus
// VVC, VP9, MPEG-2, FFV1, and ProRes.
bool decodes_codec(std::string_view codec, std::string_view backend);

// Fast file-presence check for the in-app software decoder and FFmpeg libs
// (returns false if VML_SOFTWARE_DECODE=ffmpeg). Use decoder_supports() for
// full runtime verification.
bool software_decoder_bundled();

// Returns true if `backend`'s decoder library is present and loads (no GPU query).
bool decoder_available(std::string_view backend);
// Returns why `backend` is unavailable (missing, load error, or outdated), or std::nullopt.
std::optional<std::string> decoder_unavailable_reason(std::string_view backend);

// Windows Media Foundation decoder backend for AMD GPUs (GPU handover only);
// tried before AMF when handover is eligible.
inline constexpr std::string_view media_foundation_decoder = "amd-mf";

// Returns true if `backend` supports zero-copy GPU handover for `plan`:
// always for NVIDIA; for AMD only when neither scaled nor widened.
bool can_hand_over(const DecodePlan& plan, std::string_view backend);

// vvdec_takes: true if vvdec-vulkan supports `plan` (unscaled, unwidened VVC;
// H.274 grain allowed since handover adds it, AFGS1 not supported).
// vvdec_chosen: also requires `wanted` (vvdec_wanted) and decoder_available().
bool vvdec_takes(const DecodePlan& plan);
bool vvdec_chosen(const DecodePlan& plan, bool wanted);

// Describes vvdec-vulkan assignment for a pair in an in-app scoring pass:
// `mixed` hands the test video directly on the GPU to Vulkan VMAF alongside a
// CPU-uploaded reference (only when no CPU metrics run alongside); otherwise
// the GPU copies frames into host-imported memory (HostPairs) for all scorers.
struct VvdecUse {
    bool test = false;
    bool reference = false;
    bool mixed = false;
    bool any() const { return test || reference; }
};
VvdecUse vvdec_use(bool test_chosen, bool reference_chosen, bool cpu_metrics_beside);

// Returns true if `backend` can lend decoded host-memory planes directly
// without copying (software decoder, unscaled, unwidened, 10-bit low-aligned).
bool can_lend_planes(const DecodePlan& plan, std::string_view backend);

// Returns true if `backend` can hand over decoded frames directly as GPU
// textures (AMD via Media Foundation when bundled; per-stream availability
// depends on GpuFrameStream::gives_textures).
bool hands_over_textures(std::string_view backend);

// Lists codecs the software decoder can decode on this PC (plus error reason
// if none). Used by self-test; AV1 requires dav1d beside FFmpeg libraries.
std::pair<std::vector<std::string>, std::string> software_codecs();
// Lists supported codecs (plus error reason) for any in-app decoder backend.
std::pair<std::vector<std::string>, std::string> decoder_codecs(std::string_view backend);

// Path to bundled dav1d library for software AV1 decoding and playback.
std::filesystem::path dav1d_library_path();

// Path to bundled splot library for AV2 decoding (beside dav1d). On Windows,
// uses x86-64-v3 (AVX2/FMA/BMI2) when supported, else splot-x86-64-v2.dll.
std::filesystem::path splot_library_path();

// Checks whether `backend` on `device` supports `plan`'s codec, bit depth,
// and dimensions, returning {ok, reason}.
std::pair<bool, std::string> decoder_supports(int device, const DecodePlan& plan, std::string_view backend);

// Maps `device` to the device index expected by `backend`: Vulkan scoring GPU
// for FFmpeg Vulkan, DirectX adapter index (matching FFmpeg D3D11VA, or -1 for
// first AMD GPU) for AMD AMF/MF, and `device` unchanged for all other backends.
int decoder_device(std::string_view backend, int device);

// Probes whether CUDA device 0 supports 10-bit H.264 NVDEC (RTX 50 series+).
// Throws GpuDecodeUnavailableError if the probe cannot run (isolated "nvdec-probe").
bool nvidia_decodes_10bit_h264();

// Probes which 4:2:2/4:4:4 formats `backend` (nvidia_decoder or intel_decoder)
// supports, matching DecodingCapabilities::other_chroma. Throws
// GpuDecodeUnavailableError if the probe cannot run ("nvdec-probe" / "vpl-probe").
std::vector<std::string> other_chroma_decoded(std::string_view backend);

// Probes whether FFmpeg's Vulkan decoder supports ProRes 422 on the Vulkan
// scoring GPU. Skips integrated GPUs by default (override with VML_VULKAN_PRORES=1/0).
// Throws GpuDecodeUnavailableError if the library cannot load ("vulkan-prores-probe").
bool vulkan_decodes_prores();

// Maps a HardwareDecoding plan to in-app decoder backend names {source, test},
// or std::nullopt if FFmpeg must decode (never mixes two GPU vendors).
std::optional<std::pair<std::string, std::string>> decoders_here(const HardwareDecoding& decoding);

// Like decoders_here(), but returns std::nullopt if either video changes
// resolution mid-stream (size_changes.h) or the pair previously failed in-app
// decoding (app_decoding_refused). Does not spawn ffprobe; timestamp checks
// run when the pass begins.
std::optional<std::pair<std::string, std::string>> app_decoders(const VideoInfo& source, const VideoInfo& distorted,
                                                                const HardwareDecoding& decoding);

// Returns the in-app decoder backend for a single FFmpeg `hwaccel` (falling
// back to software if Vulkan ProRes was disabled), or std::nullopt for FFmpeg.
std::optional<std::string> decoder_here(const std::optional<std::string>& hwaccel);

// Starts VideoToolbox warm-up asynchronously on a background thread when the
// Apple decoder is used; hold the returned future until the pass finishes.
[[nodiscard]] std::future<void> warm_apple_decoder(std::string_view decoder);
[[nodiscard]] std::future<void> warm_apple_decoder(const HardwareDecoding& decoding);

// Returns true if two streams using these decoders can safely download frames
// concurrently on separate threads (software, NVIDIA, and vvdec-vulkan isolate
// per-stream state; other backends such as AMD share internal buffers).
bool downloads_at_once(const std::string& source_decoder, const std::string& test_decoder);

// Count of decoders whose close timed out and was abandoned in this process.
// Child processes with stuck decoders exit immediately because driver locks
// may prevent clean shutdown.
int stuck_decoders();

}  // namespace vml
