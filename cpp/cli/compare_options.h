// What the compare command's options mean: the settings that fill in those left
// out, the options a video's scores are calculated with, and why one cannot be
// used.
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

// The options left out of the command that the settings fill in, as they are
// written (--metrics, --vship...): whether or not the run uses them.
std::vector<std::string> options_from_settings(const CompareArguments& arguments, bool gpu_from_settings);

// The options the window's row would hold for these choices: the command's,
// else the app's (Settings).
VmafOptions row_options(const CompareArguments& arguments, const Settings& settings,
                        const std::vector<std::string>& metric_keys);

// Where SSIMULACRA2 and Butteraugli run: as the window runs them, on the GPU
// where one can and on the CPU without one (so that a score of theirs saved
// from the CPU is calculated again where the GPU can); on the CPU with --cpu.
PerceptualBackends perceptual_backends(const CompareArguments& arguments);

// Whether videos are scored with their film grain: --film-grain's choice,
// else the app's default (Settings), or nothing where the app asks (they
// are then scored with it, as the window's dialog has it chosen).
std::optional<bool> film_grain_choice(const CompareArguments& arguments, const Settings& settings);

// Why --gpu-decode (`gpu_decode`) cannot be used: it names a maker none of
// whose GPUs is among those `found` where the system lists its GPUs
// (`listed`: Windows; a Mac or Linux PC decodes with what it has). Nothing
// when it can.
std::optional<std::string> missing_gpu_maker(const std::optional<std::string>& gpu_decode,
                                             const std::vector<GpuVendor>& found, bool listed);

#ifdef __APPLE__
// Why --gpu-decode (`gpu_decode`) cannot name a maker on a Mac, which decodes
// with its own media engine; nothing for auto.
std::optional<std::string> mac_gpu_decode_refusal(const std::optional<std::string>& gpu_decode);
#endif

// A display CVVDP models, by its preset's name.
using CvvdpDisplayChoice = std::pair<std::string, CvvdpSettings>;

// The CVVDP displays to score on: those --cvvdp-display names, each once in
// the order given, else the app's default; none for Automatic, the default
// unless Settings name a preset, which gives each video its reference's
// (display_for). Each with its frames scaled to fill it by --cvvdp-fill.
// Throws std::invalid_argument for a name that is no preset.
std::vector<CvvdpDisplayChoice> cvvdp_displays(const CompareArguments& arguments, const Settings& settings);

// The display a video's CVVDP models first: the first of `displays`, or with
// none (Automatic) its reference's, SDR or HDR (automatic_cvvdp_preset),
// filled with `fill`.
CvvdpDisplayChoice display_for(const std::vector<CvvdpDisplayChoice>& displays, const VideoInfo& reference,
                               bool fill);

// Why --gpu cannot be used: it names none of `adapters`, the GPUs DirectX
// lists (gpu_choice.h's chosen_among: a whole name or a part of one), or a
// part of a name that more than one has (which would leave each API to take
// a GPU of its own). Nothing
// when it can, for auto, and where the system lists no GPUs (Vulkan's names
// are then matched as the metrics start).
std::optional<std::string> gpu_refusal(const std::optional<std::string>& gpu,
                                       const std::vector<platform::GpuAdapter>& adapters);

// The same for a GPU chosen without --gpu: by the settings
// (`from_settings`), else by VML_GPU. Not refused (a choice made in the
// window, of an eGPU now unplugged, should not stop a script), but said as
// a problem: the GPU metrics then use no GPU. Nothing where gpu_refusal
// finds nothing.
std::optional<std::string> chosen_gpu_problem(const std::optional<std::string>& gpu, bool from_settings,
                                              const std::vector<platform::GpuAdapter>& adapters);

// Why --difference cannot be used with `test_count` test videos (as
// expand_tests finds them): it needs exactly two. Nothing when it can.
std::optional<std::string> difference_refusal(std::size_t test_count);
// The same once the two files are planned, as `video_count` videos: a file
// compared twice (--scale-to both, --film-grain both) and a resolution test
// are videos of their own, and the difference is of two. Names the options
// of `arguments` that made the others; nothing at two.
std::optional<std::string> difference_videos_refusal(std::size_t video_count, const CompareArguments& arguments);

}  // namespace vml::cli
