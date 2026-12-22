// Hardware video decoding selection (FFmpeg `-hwaccel` and in-app GPU decoders),
// pixel format helpers, and per-system capability detection.
//
// Each video in a pair is planned independently and conservatively, with
// automatic fallback to software decoding if hardware init fails.
#pragma once

#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "vml/video.h"

namespace vml {

// Parses bit depth from an FFmpeg pixel format name (e.g., yuv420p10le -> 10,
// nv12 -> 8); defaults to 8 if unspecified or unrecognized.
int bit_depth(const std::string& pix_fmt);

// Common 4:2:0 comparison pixel format at the highest bit depth among `pix_fmts`
// (`yuv420p`, `yuv420p10le`, or `yuv420p12le`).
std::string analysis_pix_fmt(const std::vector<std::string>& pix_fmts);

// Host download format for GPU decoder surfaces (NV12, P010 or VideoToolbox P416).
std::string hw_native_format(const std::string& pix_fmt);

// Selected FFmpeg `-hwaccel` per video (std::nullopt = software decoding).
struct HardwareDecoding {
    std::optional<std::string> source;
    std::optional<std::string> distorted;

    bool uses_gpu() const { return source.has_value() || distorted.has_value(); }
    // Human-readable summary for status lines (e.g., "source NVIDIA GPU, test CPU" or "off").
    std::string describe() const;
    bool operator==(const HardwareDecoding&) const = default;
};

// Probed hardware decoding capabilities for this machine and FFmpeg build.
struct DecodingCapabilities {
    std::set<std::string> hwaccels;
    // False if `ffmpeg -hwaccels` timed out (do not cache result).
    bool hwaccels_said = true;
    std::vector<GpuVendor> vendors;
    std::set<std::string> videotoolbox_codecs;
    bool videotoolbox_prores_4444 = false;
    bool videotoolbox_prores_xq = false;
    // Codecs with a hardware decoder profile on the D3D11VA adapter (Windows);
    // std::nullopt if unknown (tries all supported codecs).
    std::optional<std::set<std::string>> d3d11va_codecs;
    // True on RTX 50-series GPUs that decode 10-bit and lossless 4:4:4 H.264
    // bit-accurately (earlier GPUs corrupt lossless 4:4:4 silently); std::nullopt if unknown.
    std::optional<bool> nvidia_decodes_10bit_h264;
    // Supported 4:2:2 / 4:4:4 "<codec> <pix_fmt>" pairs per hwaccel (probed per GPU).
    std::map<std::string, std::set<std::string>> other_chroma;
    // True if FFmpeg's Vulkan compute decoder supports ProRes 422 on this GPU.
    bool vulkan_prores = false;

    // Probes `ffmpeg -hwaccels` and OS/GPU decoder capabilities.
    static DecodingCapabilities detect(const std::string& ffmpeg);
    // Thread-safe cached detect() keyed by `ffmpeg` path (cleared by forget_remembered()).
    static DecodingCapabilities remembered(const std::string& ffmpeg);
    // Invalidates cached capabilities (e.g., after changing FFmpeg path in Settings).
    static void forget_remembered();
};

// Detected GPU vendors in auto-selection priority (chosen GPU's vendor first,
// then NVIDIA, Intel, AMD).
std::vector<GpuVendor> detected_gpu_vendors();
// DirectX adapter index for D3D11VA (chosen AMD/Intel GPU, else first AMD GPU;
// std::nullopt on non-Windows or if none found).
std::optional<unsigned> d3d11va_adapter();

// Returns true if FFmpeg hardware decoding produces bit-exact host frames for
// `pix_fmt` and dimensions (8/10-bit 4:2:0 with even width and height).
bool downloads_from_gpu(const std::string& pix_fmt, int width, int height);

// Returns true if GPU decoders match FFmpeg software decoding bit-for-bit for
// `codec` (excludes MPEG-2 and MPEG-4 Part 2 whose IDCT rounding drifts across
// predicted frames; allows intra-only ProRes where error does not accumulate).
bool gpu_decodes_exactly(const std::string& codec);

// Pre-warms macOS VideoToolbox once per process (~70 ms first-session overhead
// hidden ahead of decoding). No-op on non-macOS platforms.
void warm_video_toolbox();

// Controls whether macOS VideoToolbox GPU decoding is enabled (disabled for
// FFmpeg playback fallback where macOS has no Vulkan libplacebo path).
enum class MacGpuDecoding { off, on };

// Selects an FFmpeg `-hwaccel` for a codec/format/size, or std::nullopt for software.
std::optional<std::string> pick_decode(const DecodingCapabilities& capabilities, GpuVendor vendor,
                                       const std::string& codec, const std::string& pix_fmt, int width, int height,
                                       MacGpuDecoding mac = MacGpuDecoding::on);

// Returns true if `video` uses an H.264 4:4:4 profile (which may carry lossless frames).
bool h264_444_profile(const VideoInfo& video);

// Returns true if `video` is H.264 with an unknown profile (legacy unprobed run).
bool h264_profile_unknown(const VideoInfo& video);

// Backfills fields missing from legacy saved VideoInfo (`saved`) using a fresh
// probe (`read`): container, start time, profile, monochrome_h264, vvc_palette.
// Returns true if anything changed.
bool take_read_details(VideoInfo& saved, const VideoInfo& read);

// Full VideoInfo overload of pick_decode(): enforces profile/chroma accuracy
// rules (H.264 4:4:4 lossless only on Apple/RTX 50, monochrome H.264 software-only,
// 4:2:2/4:4:4 via probed `other_chroma`, ProRes 422 via VideoToolbox or Vulkan).
std::optional<std::string> pick_decode(const DecodingCapabilities& capabilities, GpuVendor vendor,
                                       const VideoInfo& video, MacGpuDecoding mac = MacGpuDecoding::on);

// Returns true if `video`'s film grain requires software decoding instead of
// `hwaccel` (H.274/AFGS1 synthesis, or AV1 on VideoToolbox).
bool grain_needs_software_decoding(const VideoInfo& video, const std::string& hwaccel);

// Formats a log explanation for why `info` is decoded in software.
std::string software_decoding_reason(const VideoInfo& info, bool gpu_decode);

// Returns the rule-based reason `info` cannot use GPU decoding, or std::nullopt
// if allowed by policy (runtime capability or failure determines fallback).
std::optional<std::string> software_decoding_rule(const VideoInfo& info, bool gpu_decode);

// Per-side software decoding reasons exported to results JSON (empty when GPU-decoded).
struct SoftwareDecodingWhy {
    std::string source;
    std::string distorted;
    bool operator==(const SoftwareDecodingWhy&) const = default;
};

// Computes SoftwareDecodingWhy for a pass from its decode plan, policy rules,
// and any runtime GPU decoding failure.
SoftwareDecodingWhy software_decoding_why(const std::optional<HardwareDecoding>& plan, const VideoInfo& source,
                                          const VideoInfo& distorted, bool gpu_decode,
                                          const std::optional<std::string>& gpu_decoding_failure);

// Plans HardwareDecoding for both videos (forces software for mid-stream size changes).
HardwareDecoding plan_hardware_decoding(const DecodingCapabilities& capabilities, GpuVendor vendor,
                                        const VideoInfo& source, const VideoInfo& distorted,
                                        MacGpuDecoding mac = MacGpuDecoding::on);

// Filters out in-app-only decoders such as ProRes 422 for direct FFmpeg execution.
std::optional<std::string> ffmpeg_hwaccel(const std::optional<std::string>& hwaccel, const VideoInfo& video);

// Selects a seek-safe `-hwaccel` for `-ss` reads (black-bar previews, alignment):
// replaces Intel QSV (which returns frames early after `-ss`) with D3D11VA, or
// software for codecs D3D11VA does not support (e.g., VP8).
std::optional<std::string> seek_safe_decoder(const std::optional<std::string>& gpu_decoder, const VideoInfo& video);

// Builds FFmpeg pre-input `-hwaccel` flags for one video (single-threaded CUDA,
// GPU surfaces, and device selection via hwaccel_device_args()).
std::vector<std::string> hwaccel_args(const std::optional<std::string>& hwaccel);
// Returns `-hwaccel_device` flags for D3D11VA or non-default CUDA GPUs.
std::vector<std::string> hwaccel_device_args(const std::string& hwaccel);
// Sets/queries the process-wide D3D11VA adapter index used by FFmpeg and AMD decoders.
void use_d3d11va_adapter(std::optional<unsigned> adapter);
std::optional<unsigned> d3d11va_adapter_used();

}  // namespace vml
