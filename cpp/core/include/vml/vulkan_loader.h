// Vulkan loader queries (using bundled loader + MoltenVK on macOS) to inspect
// available GPUs, vendors, and driver versions before loading GPU libraries.
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "vml/video.h"
#include "vml/platform/library.h"
#include "vml/platform/gpus.h"

namespace vml {
struct VulkanLibrary {
    platform::DynamicLibrary library;
    bool portability;
};
VulkanLibrary open_vulkan_library();

// Path to the bundled Vulkan loader on macOS (tools/vulkan).
std::filesystem::path vulkan_library_path();

// Configures VK_DRIVER_FILES and MVK_CONFIG_LOG_LEVEL for bundled MoltenVK on
// macOS (no-op elsewhere). Must run via prepare_process_environment() before
// spawning threads or loading Vulkan.
void point_vulkan_at_bundled_moltenvk();

// Vulkan GPU and driver metadata recorded in run/results files.
struct VulkanGpu {
    std::string name;
    std::string vendor;                       // "NVIDIA", "AMD", "Intel", "Apple", or hex PCI vendor ID
    std::uint32_t driver_version_number = 0;  // raw VkPhysicalDeviceProperties::driverVersion
    std::string driver_version;               // display version in the driver's numbering scheme
    // Vulkan 1.2 driver properties (empty if unavailable).
    std::string driver_name{};
    std::string driver_info{};
};

// Returns an explanation if no usable Vulkan GPU is available, or nullopt if one is.
std::optional<std::string> vulkan_unavailable();

// Maps a VkPhysicalDeviceProperties::deviceName to its GpuVendor (none for other
// vendors, nullopt if no matching GPU is found).
std::optional<GpuVendor> vulkan_vendor_of(const std::string& name);

std::vector<platform::GpuAdapter> vulkan_adapters();
#ifdef __linux__
// VA-API accepts a DRM render node, not a Vulkan enumeration index.
std::optional<std::string> vulkan_render_node(std::string_view chosen);
#endif

// Enumerates all Vulkan GPUs and their driver versions.
std::vector<VulkanGpu> vulkan_gpus();

}  // namespace vml
