// Translates `compare` CLI flags and saved Settings into VmafOptions, device
// selections, CVVDP displays, and validation errors.
#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "arguments.h"
#include "vml/cvvdp.h"
#include "vml/device.h"
#include "vml/options.h"
#include "vml/platform/system.h"
#include "vml/settings.h"
#include "vml/video.h"

namespace vml::cli {

// Lists CLI flag names (e.g. "--metrics", "--vship") omitted from `arguments`
// whose defaults were filled from Settings (reported in JSON profile metadata).
std::vector<std::string> options_from_settings(const CompareArguments& arguments, bool gpu_from_settings);

// Builds VmafOptions by overlaying explicit CLI `arguments` onto `settings`.
VmafOptions row_options(const CompareArguments& arguments, const Settings& settings,
                        const std::vector<std::string>& metric_keys);

// Selects GPU vs CPU backends for SSIMULACRA2 and Butteraugli (GPU with CPU
// fallback by default, matching the GUI; forced CPU when `--cpu` is set).
PerceptualBackends perceptual_backends(const CompareArguments& arguments);

// Resolves film-grain synthesis choice from `--film-grain` or `settings`
// (std::nullopt if the setting is "ask", which defaults to keeping film grain).
std::optional<bool> film_grain_choice(const CompareArguments& arguments, const Settings& settings);

// Validates `--gpu-decode <vendor>` against enumerated GPUs `found` (when
// `listed` is true on Windows); returns an error message if that vendor is absent.
std::optional<std::string> missing_gpu_maker(const std::optional<std::string>& gpu_decode,
                                             const std::vector<GpuVendor>& found, bool listed);

#ifdef __APPLE__
// Rejects vendor-specific `--gpu-decode` values on macOS (only "auto" is valid).
std::optional<std::string> mac_gpu_decode_refusal(const std::optional<std::string>& gpu_decode);
#endif

// Named CVVDP display preset paired with its settings.
using CvvdpDisplayChoice = std::pair<std::string, CvvdpSettings>;

// Resolves deduplicated CVVDP display presets from `--cvvdp-display` or
// `settings` (empty vector means Automatic, chosen per reference by display_for()).
// Throws std::invalid_argument for unknown preset names.
std::vector<CvvdpDisplayChoice> cvvdp_displays(const CompareArguments& arguments, const Settings& settings);

// Returns the primary CVVDP display for a video: `displays.front()`, or
// automatic_cvvdp_preset(reference) when `displays` is empty.
CvvdpDisplayChoice display_for(const std::vector<CvvdpDisplayChoice>& displays, const VideoInfo& reference,
                               bool fill);

// Validates explicit `--gpu` against DXGI `adapters` (returns an error if it
// matches 0 or >1 adapters; returns std::nullopt for "auto" or non-DXGI OSes).
std::optional<std::string> gpu_refusal(const std::optional<std::string>& gpu,
                                       const std::vector<platform::GpuAdapter>& adapters);

// Like gpu_refusal(), for a GPU configured via Settings or VML_GPU: returns a
// warning message instead of a hard usage error (e.g. an unplugged eGPU) so
// scripts fall back cleanly to CPU.
std::optional<std::string> chosen_gpu_problem(const std::optional<std::string>& gpu, bool from_settings,
                                              const std::vector<platform::GpuAdapter>& adapters);

// Validates that `--difference` received exactly two test video inputs.
std::optional<std::string> difference_refusal(std::size_t test_count);
// Validates that the planned video count for `--difference` is still 2 (rejects
// flag combinations like `--scale-to both`, `--film-grain both`, or `--resolution-test`).
std::optional<std::string> difference_videos_refusal(std::size_t video_count, const CompareArguments& arguments);

}  // namespace vml::cli
