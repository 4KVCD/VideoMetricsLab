// FFmpeg command-line and filtergraph builders for standard comparisons and
// synthetic resolution tests.
#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "vml/hardware_decoding.h"
#include "vml/options.h"
#include "vml/video.h"

namespace vml {

// Builds the FFmpeg filtergraph for a comparison: optional GPU download, crop,
// format conversion, scaling, frame numbering, and libvmaf/xpsnr filters.
// When XPSNR runs alongside libvmaf, emits two newline-separated graphs.
// `model` is the libvmaf `model=` value; `cores` sets thread count for "Auto".
std::string build_filtergraph(const VideoInfo& source, const VideoInfo& distorted, const VmafOptions& options,
                              const std::optional<CropBox>& source_crop, const std::optional<CropBox>& distorted_crop,
                              const HardwareDecoding& decoding, const std::string& log_name, const std::string& model,
                              const std::optional<std::string>& xpsnr_log_name, unsigned cores);

// Per-input FFmpeg pre-input options (e.g., raw frame rate, film-grain flags),
// or full replacement rawvideo pipe arguments (`*_fed`) when the app feeds
// decoded pictures directly (grain_feed.h).
struct InputOptions {
    std::vector<std::string> distorted;
    std::vector<std::string> source;
    std::optional<std::vector<std::string>> distorted_fed;
    std::optional<std::vector<std::string>> source_fed;
};

// Builds an FFmpeg command line for `filtergraph` (distorted input first, source second).
std::vector<std::string> build_ffmpeg_command(const std::string& ffmpeg, const std::filesystem::path& distorted,
                                              const std::filesystem::path& source, const std::string& filtergraph,
                                              const HardwareDecoding& decoding, const InputOptions& inputs = {});

// Builds the single-input filtergraph for a resolution test (VmafOptions::resample_test):
// decodes `source` once, splits into an untouched reference and a distorted branch
// downscaled to the target width (preserving aspect ratio) and upscaled back.
std::string build_resample_filtergraph(const VideoInfo& source, const VmafOptions& options,
                                       const std::optional<CropBox>& source_crop,
                                       const std::optional<std::string>& hwaccel, const std::string& log_name,
                                       const std::string& model, const std::optional<std::string>& xpsnr_log_name,
                                       unsigned cores);

// Builds an FFmpeg command line for a resolution test; `source_options` precede
// `-i`, or `source_fed` replaces the input arguments with a rawvideo pipe.
std::vector<std::string> build_resample_command(const std::string& ffmpeg, const std::filesystem::path& source,
                                                const std::string& filtergraph,
                                                const std::optional<std::string>& hwaccel,
                                                const std::vector<std::string>& source_options = {},
                                                const std::optional<std::vector<std::string>>& source_fed = {});

// Builds separate per-video filtergraphs ({distorted, source}) for GPU VMAF,
// outputting `[vmaf_dist]` and `[vmaf_ref]` for the app to pair directly.
std::pair<std::string, std::string> build_stream_graphs(const VideoInfo& source, const VideoInfo& distorted,
                                                        const VmafOptions& options,
                                                        const std::optional<CropBox>& source_crop,
                                                        const std::optional<CropBox>& distorted_crop,
                                                        const HardwareDecoding& decoding);

// Builds the pair of FFmpeg commands ({distorted, source}) for GPU VMAF,
// wiring each filtergraph to its pipe outputs (GpuAttempt::output_args).
std::vector<std::vector<std::string>> build_stream_commands(
    const std::string& ffmpeg, const std::filesystem::path& distorted, const std::filesystem::path& source,
    const std::pair<std::string, std::string>& graphs, const HardwareDecoding& decoding,
    const std::pair<std::vector<std::string>, std::vector<std::string>>& outputs, const InputOptions& inputs = {});

// Returns a synthetic distorted path identifying a resolution test by target
// resolution and non-default scaling algorithm so distinct tests do not collide.
std::filesystem::path synthetic_resample_distorted_path(const std::filesystem::path& source,
                                                        const ResampleTarget& target);

// Reason message shown when HDR VMAF is skipped in resolution tests (the
// synthetic test branch is built inside FFmpeg without HDR VMAF conversion).
inline constexpr const char* hdr_vmaf_in_resolution_tests = "HDR VMAF is not calculated in resolution tests";

}  // namespace vml
