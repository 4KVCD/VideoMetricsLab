// The system's Vulkan loader (on macOS, the one the app bundles with MoltenVK), asked
// before a GPU library that uses it is loaded: whether a GPU is usable through it, and
// which GPUs it lists, with their makers and drivers.
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "vml/video.h"

namespace vml {

// The Vulkan the app bundles on macOS (tools/vulkan): Khronos' loader, with
// MoltenVK as its driver, which Vship's and the Vulkan VMAF's builds there are
// linked to, its loader pointed at MoltenVK by point_vulkan_at_bundled_moltenvk.
std::filesystem::path vulkan_library_path();

// Points the bundled Vulkan loader at MoltenVK (VK_DRIVER_FILES) and quiets
// MoltenVK (MVK_CONFIG_LOG_LEVEL), on macOS; nothing elsewhere. Before Vulkan
// is first loaded here, by the app's probe or by Vship's library, which loads
// it itself; the programs this one starts (its GPU processes) inherit it. Only
// through prepare_process_environment (process_start.h), before any thread.
void point_vulkan_at_bundled_moltenvk();

// A GPU as the Vulkan loader lists it, with its driver: for a results file's
// record of the machine that scored.
struct VulkanGpu {
    std::string name;
    std::string vendor;                       // "NVIDIA", "AMD", "Intel", "Apple", or the PCI vendor ID in hex
    std::uint32_t driver_version_number = 0;  // Vulkan's driverVersion, as the driver reports it
    std::string driver_version;               // the same as its maker numbers drivers (driver_version_text)
    // The driver's own name and version text (Vulkan 1.2's driver
    // properties: "NVIDIA", "616.92"); empty where the driver gives none.
    std::string driver_name{};
    std::string driver_info{};
};

// Vulkan's driverVersion as the GPU's maker numbers its drivers: NVIDIA's in
// 10.8.8.6 bits ("616.92"), Intel's in 18.14 bits on Windows ("101.6130"),
// and elsewhere Vulkan's own major.minor.patch ("2.0.302").
std::string driver_version_text(std::uint32_t vendor_id, std::uint32_t version, bool windows);

// Why no GPU is usable through Vulkan here, or nothing if one is.
std::optional<std::string> vulkan_unavailable();

// Who made the GPU called `name` (Vship names a GPU by its
// VkPhysicalDeviceProperties.deviceName): GpuVendor::none for another
// maker, nothing if no GPU has the name.
std::optional<GpuVendor> vulkan_vendor_of(const std::string& name);

// Each GPU the loader lists, with its driver.
std::vector<VulkanGpu> vulkan_gpus();

}  // namespace vml
