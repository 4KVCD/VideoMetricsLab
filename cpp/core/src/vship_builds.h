// What the app knows of each Vship build (VshipBuild), a row a build. The
// window's names for them are vship_names.h's.
#pragma once

#include <array>
#include <cstddef>
#include <string_view>

#include "vml/options.h"

namespace vml {

struct VshipBuildFacts {
    VshipBuild build;
    std::string_view value;    // vship_build_value's
    std::string_view label;    // vship_build_label's
    std::string_view folder;   // in tools/vship
    std::string_view api;      // vship_build_api's
    std::string_view backend;  // the API as scores record it (VshipDevice::backend)
    // vship_build_name's, around the version its library says
    std::string_view name;
    std::string_view name_end;
    // Whose GPU alone it runs on: GpuVendor::none for any whose Vulkan driver does.
    GpuVendor vendor;
    std::string_view needs;  // that, for the reason it will not load elsewhere
};

// The build the metrics run on, in tools/vship/vulkan: Vship-fast's Vulkan
// build (scripts/build_vship_vulkan.ps1), whose metrics compute as libjxl's
// and pycvvdp's do, and the fastest: on an RTX 5090, over 600 pairs of 4K
// 10-bit frames, it scored SSIMULACRA2, Butteraugli and CVVDP together at
// 45 pairs a second, where Vship 5.1.2 scored 36 with CUDA and 35 with
// Vulkan. In tools/vship/vship51, stock Vship 5.1.2's Vulkan build (v2.1's),
// which a metric Vship-fast failed is calculated with again. In tools/vship/hip
// and cuda, Vship's own releases for a GPU whose Vulkan driver has problems:
// 5.1.1's HIP, as 5.1.2 has none, and 5.1.2's CUDA (v2.0's).
inline constexpr std::array<VshipBuildFacts, vship_builds.size()> vship_build_table{{
    {VshipBuild::fast, "vship-fast", "Vship-fast", "vulkan", "Vulkan", "vulkan", "Vship-fast ", "", GpuVendor::none, ""},
    {VshipBuild::stock, "vship", "Vship 5.1.2", "vship51", "Vulkan", "vulkan", "Vship ", "", GpuVendor::none, ""},
    {VshipBuild::hip, "vship-hip", "Vship 5.1.1 HIP", "hip", "HIP", "hip", "Vship ", " HIP", GpuVendor::amd,
     " (it needs an AMD GPU and its driver)"},
    {VshipBuild::cuda, "vship-cuda", "Vship 5.1.2 CUDA", "cuda", "CUDA", "cuda", "Vship ", " CUDA", GpuVendor::nvidia,
     " (it needs an NVIDIA GPU and its driver)"},
}};

// `build`'s row: the table is in VshipBuild's order.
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
