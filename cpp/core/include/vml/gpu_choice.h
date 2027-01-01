// Multi-GPU selection via Settings or CLI `--gpu`, propagated to child
// processes through the VML_GPU environment variable. When set, Vulkan VMAF,
// Vship, and auto hardware decoding all target the chosen GPU; when unset,
// each subsystem picks automatically (discrete GPU preferred).
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "vml/platform/system.h"

namespace vml {

inline constexpr const char* gpu_variable = "VML_GPU";

// Visible hardware for the selector and scoring. Vulkan software devices
// are excluded. Indices here are not CUDA ordinals or DRM node numbers.
std::vector<platform::GpuAdapter> scoring_adapters();

// Preserve enumeration order and duplicates for ordinal and alias matching.
std::vector<std::string> adapter_names(const std::vector<platform::GpuAdapter>& adapters);

// Returns the active VML_GPU selection, or std::nullopt for automatic.
std::optional<std::string> chosen_gpu();

// Sets VML_GPU for this process and its children (std::nullopt or empty = automatic).
void choose_gpu(const std::optional<std::string>& name);

// Builds unique display/settings labels for `names`, appending " #2", " #3",
// etc. when multiple identical GPUs share a name.
std::vector<std::string> gpu_choice_texts(const std::vector<std::string>& names);

// Returns indices in `names` matching `chosen` (case-insensitive): exact match,
// disambiguated "... #N" match, or substring match. Empty if `chosen` is empty.
std::vector<std::size_t> gpus_named(const std::vector<std::string>& names, std::string_view chosen);

// Returns the unique index in `names` matching `chosen`, or std::nullopt if
// zero or multiple GPUs match (avoids inconsistent picks across API orderings).
std::optional<std::size_t> chosen_among(const std::vector<std::string>& names, std::string_view chosen);

// Only numbered choices require consulting the system list for identical cards.
std::uint64_t numbered_adapter_luid(const std::string& chosen,
                                    const std::function<std::vector<platform::GpuAdapter>()>& adapters);
// If the driver supplies any IDs, a missing match means the card is hidden.
std::optional<std::size_t> chosen_device_among(const std::vector<std::string>& names, std::string_view chosen,
                                               std::uint64_t luid, const std::function<std::uint64_t(std::size_t)>& id_at);

// Returns a stable GPU identifier string for speed history (speed_history.h)
// without running GPU probes: the matched GPU name, or all GPUs sorted and
// joined with " + " in automatic mode; empty if none matches or none listed.
std::string scoring_gpu(const std::optional<std::string>& chosen, const std::vector<std::string>& names);

// Canonicalizes VML_GPU at startup to the exact gpu_choice_texts() label of the
// matching DirectX adapter so substring queries (e.g., "radeon") match
// consistently across Vulkan, CUDA, and Vship. No-op on macOS or ambiguous names.
void resolve_chosen_gpu();

// Strip only the WSLg Vulkan wrapper so CUDA and Vulkan can agree on a name.
std::string display_adapter_name(std::string_view name);

// CUDA GPU entry with name and adapter LUID (0 on platforms without LUID).
struct CudaGpu {
    std::string name;
    std::uint64_t luid = 0;
};
// Resolves the CUDA device index for `chosen` across DirectX `adapters` and
// lazily queried `cuda_gpus()`: returns 0 for automatic / non-NVIDIA / single
// NVIDIA GPU, matches by LUID (or name fallback) for multi-NVIDIA systems, or
// std::nullopt if hidden by CUDA_VISIBLE_DEVICES.
std::optional<int> chosen_cuda_device_among(const std::optional<std::string>& chosen,
                                            const std::vector<platform::GpuAdapter>& adapters,
                                            const std::function<std::vector<CudaGpu>()>& cuda_gpus);

std::vector<CudaGpu> visible_cuda_gpus();
// Selected CUDA ordinal, or no value if the chosen GPU is hidden.
std::optional<int> chosen_cuda_device();

}  // namespace vml
