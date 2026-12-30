// Shared Vulkan instance lifetime and device enumeration for short-lived
// driver queries and the structural scorer's process-wide instance.
#pragma once

#include <cstdint>
#include <vector>

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan_core.h>

#include "vml/vulkan_loader.h"

namespace vml {

// Old loaders do not identify the driver. Only there do the GPU maker
// and host OS stand in for the actual driver implementation.
std::string driver_version_text(std::uint32_t vendor_id, std::uint32_t version, bool windows,
                                VkDriverId driver = {});

// A display change can make the second call outgrow the first call's
// capacity. Never publish a partial list as stable device ordinals.
template <class Enumerate>
VkResult enumerate_vulkan_devices(Enumerate enumerate, std::vector<VkPhysicalDevice>& devices) {
    devices.clear();
    for (int attempt = 0; attempt < 3; ++attempt) {
        std::uint32_t count = 0;
        const auto query = enumerate(&count, nullptr);
        if (query != VK_SUCCESS || count == 0) {
            return query;
        }
        devices.resize(count);
        const auto read = enumerate(&count, devices.data());
        if (read == VK_SUCCESS) {
            devices.resize(count);
            return VK_SUCCESS;
        }
        devices.clear();
        if (read != VK_INCOMPLETE) {
            return read;
        }
    }
    return VK_INCOMPLETE;
}

class VulkanInstance {
public:
    explicit VulkanInstance(const VkApplicationInfo& application);
    ~VulkanInstance();
    VulkanInstance(const VulkanInstance&) = delete;
    VulkanInstance& operator=(const VulkanInstance&) = delete;

    VkResult status() const { return status_; }
    const VulkanLibrary& runtime() const { return runtime_; }
    VkResult devices(std::vector<VkPhysicalDevice>& found) const;
    VkPhysicalDeviceProperties properties(VkPhysicalDevice device) const;
    std::uint64_t adapter_luid(VkPhysicalDevice device) const;
    bool properties2(VkPhysicalDevice device, VkPhysicalDeviceProperties2& details) const;

private:
    VulkanLibrary runtime_ = open_vulkan_library();
    VkInstance instance_ = VK_NULL_HANDLE;
    VkResult status_;
    PFN_vkDestroyInstance destroy_;
    PFN_vkEnumeratePhysicalDevices enumerate_ = nullptr;
    PFN_vkGetPhysicalDeviceProperties properties_ = nullptr;
    PFN_vkGetPhysicalDeviceProperties2 properties2_ = nullptr;
};

}  // namespace vml
