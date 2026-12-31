// Static metadata table for each VshipBuild (UI display names live in vship_names.h).
#pragma once

#include <array>
#include <cstddef>
#include <string_view>

#include "vml/device_choices.h"
#include "vml/video.h"

namespace vml {

struct VshipBuildFacts {
    VshipBuild build;
    std::string_view value;    // CLI/settings identifier (vship_build_value)
    std::string_view label;    // Short label (vship_build_label)
    std::string_view folder;   // Subdirectory under tools/vship
    std::string_view api;      // API display name (vship_build_api)
    std::string_view backend;  // Backend string recorded in score provenance
    // Prefix/suffix wrapped around the runtime library version by vship_build_name().
    std::string_view name;
    std::string_view name_end;
    // Required GPU vendor, or GpuVendor::none for any Vulkan-capable GPU.
    GpuVendor vendor;
    std::string_view needs;  // Vendor requirement suffix shown when library loading fails
};

#ifdef __linux__
inline constexpr std::string_view hip_label = "Vship 5.1.2 HIP";
#else
inline constexpr std::string_view hip_label = "Vship 5.1.1 HIP";
#endif

// Bundled Vship builds:
// - tools/vship/vulkan: Vship-fast Vulkan (default; matches libjxl/pycvvdp and fastest:
//   45 pairs/s for all 3 metrics at 4K 10-bit on RTX 5090 vs 36 CUDA / 35 Vulkan for 5.1.2).
// - tools/vship/vship51: stock Vship 5.1.2 Vulkan (fallback when Vship-fast fails a metric).
// - tools/vship/hip & cuda: stock HIP and CUDA for broken Vulkan drivers.
inline constexpr std::array<VshipBuildFacts, vship_builds.size()> vship_build_table{{
    {VshipBuild::fast, "vship-fast", "Vship-fast", "vulkan", "Vulkan", "vulkan", "Vship-fast ", "", GpuVendor::none, ""},
    {VshipBuild::stock, "vship", "Vship 5.1.2", "vship51", "Vulkan", "vulkan", "Vship ", "", GpuVendor::none, ""},
    {VshipBuild::hip, "vship-hip", hip_label, "hip", "HIP", "hip", "Vship ", " HIP", GpuVendor::amd,
     " (it needs an AMD GPU and its driver)"},
    {VshipBuild::cuda, "vship-cuda", "Vship 5.1.2 CUDA", "cuda", "CUDA", "cuda", "Vship ", " CUDA", GpuVendor::nvidia,
     " (it needs an NVIDIA GPU and its driver)"},
}};

// Returns metadata for `build` (indexed directly by enum order).
constexpr const VshipBuildFacts& vship_build_facts(VshipBuild build) {
    return vship_build_table[static_cast<std::size_t>(build)];
}
static_assert([] {
    for (const VshipBuild build : vship_builds) {
        if (vship_build_facts(build).build != build) {
            return false;
        }
    }
    return true;
}());

}  // namespace vml
