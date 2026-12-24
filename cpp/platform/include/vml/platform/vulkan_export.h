#pragma once
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <vulkan/vulkan_core.h>
#ifdef _WIN32
#include <vulkan/vulkan_win32.h>
#endif

namespace vml::platform {
// Caller closes the exported handle after import.
inline void* export_vulkan_buffer(PFN_vkGetDeviceProcAddr proc, VkDevice device, VkDeviceMemory memory) {
#ifdef _WIN32
    auto get = reinterpret_cast<PFN_vkGetMemoryWin32HandleKHR>(proc(device, "vkGetMemoryWin32HandleKHR"));
    VkMemoryGetWin32HandleInfoKHR info{VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR, nullptr, memory,
                                       VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT};
    HANDLE out = nullptr;
    if (get && get(device, &info, &out) == VK_SUCCESS)
        return out;
#else
    (void)proc;
    (void)device;
    (void)memory;
#endif
    return nullptr;
}
}  // namespace vml::platform
