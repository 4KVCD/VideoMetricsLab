// Memory of others that the decoders' pictures are copied into on the GPU: buffers other Vulkan devices export
// (nvf_import_vulkan) and system memory made known to the GPU (nvf_pin). Both belong to the process: every decoder in
// it can copy into them.

#pragma once

#include <cstddef>

#include "amd/vulkan_device.h"

// Vulkan's structures are made as {sType}, the rest zero.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"

namespace handover {

// Memory another API exported (nvf_import_vulkan), known by the address handed back:
// imports are told apart by bits 40 and up, so that offsets into one can be
// added to it, as to a CUDA device pointer.
struct Import {
    unsigned long long base;
    VkDeviceSize size;
    VkBuffer buffer;
    VkDeviceMemory memory;
};

// System memory the GPU writes into (nvf_pin): pages around what was asked for.
struct Pin {
    uintptr_t start;
    size_t size;
    const void *asked;
    VkBuffer buffer;
    VkDeviceMemory memory;
};

inline std::mutex g_registry;  // imports and pins: every decoder of the process uses them
inline std::vector<Import> g_imports;
inline std::vector<Pin> g_pins;
inline unsigned long long g_next_import = 1;

// Imports another Vulkan device's export, Vulkan VMAF's (vv_export), as a
// buffer the decoders copy into. The export is an opaque Win32 handle of a
// dedicated allocation of `bytes`, from memory type `memory_type` of a device
// whose deviceUUID and driverUUID are these (vv_shared_device). *address is
// what nvf_copy_luma is given. Returns 0, or a negative error: -4 when the
// exporter is another GPU or driver, which Vulkan does not import from.
inline int import_memory(void *handle, unsigned long long bytes, uint32_t memory_type, const uint8_t *device_uuid,
                         const uint8_t *driver_uuid, unsigned long long *address, void **memory) {
    Device &g = g_device;
    if (!g.device) return -1;
    if (memcmp(device_uuid, g.device_uuid, VK_UUID_SIZE) || memcmp(driver_uuid, g.driver_uuid, VK_UUID_SIZE)) return -4;
    Import imported{};
    VkExternalMemoryBufferCreateInfo external{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    external.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.pNext = &external;
    info.size = bytes;
    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (g.vkCreateBuffer(g.device, &info, nullptr, &imported.buffer) != VK_SUCCESS) return -2;
    VkMemoryRequirements requirements;
    g.vkGetBufferMemoryRequirements(g.device, imported.buffer, &requirements);
    VkMemoryDedicatedAllocateInfo exclusive{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
    exclusive.buffer = imported.buffer;
    VkImportMemoryWin32HandleInfoKHR import{VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR};
    import.pNext = &exclusive;
    import.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
    import.handle = handle;
    VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocate.pNext = &import;
    allocate.allocationSize = bytes;
    allocate.memoryTypeIndex = memory_type;
    if (memory_type >= g.memory.memoryTypeCount || !(requirements.memoryTypeBits & (1u << memory_type))
        || g.vkAllocateMemory(g.device, &allocate, nullptr, &imported.memory) != VK_SUCCESS
        || g.vkBindBufferMemory(g.device, imported.buffer, imported.memory, 0) != VK_SUCCESS) {
        if (imported.memory) g.vkFreeMemory(g.device, imported.memory, nullptr);
        g.vkDestroyBuffer(g.device, imported.buffer, nullptr);
        return -3;
    }
    imported.size = bytes;
    std::lock_guard<std::mutex> lock(g_registry);
    imported.base = (g_next_import++) << 40;
    g_imports.push_back(imported);
    *address = imported.base;
    *memory = reinterpret_cast<void *>(static_cast<uintptr_t>(imported.base));
    return 0;
}

inline void unimport(void *memory) {
    const unsigned long long base = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(memory));
    std::lock_guard<std::mutex> lock(g_registry);
    for (size_t i = 0; i < g_imports.size(); ++i) {
        if (g_imports[i].base != base) continue;
        g_device.vkDestroyBuffer(g_device.device, g_imports[i].buffer, nullptr);
        g_device.vkFreeMemory(g_device.device, g_imports[i].memory, nullptr);
        g_imports.erase(g_imports.begin() + static_cast<std::ptrdiff_t>(i));
        return;
    }
}

// The import holding [address, address + bytes): its buffer and the offset.
inline bool find_import(unsigned long long address, unsigned long long bytes, VkBuffer &buffer, VkDeviceSize &offset) {
    std::lock_guard<std::mutex> lock(g_registry);
    for (const Import &imported : g_imports) {
        if (address >= imported.base && address + bytes <= imported.base + imported.size) {
            buffer = imported.buffer;
            offset = address - imported.base;
            return true;
        }
    }
    return false;
}

// System memory at `host` made known to the GPU, which then writes into it
// itself (VK_EXT_external_memory_host): the whole pages around it, which must
// be committed. 0, or a negative error (it is then copied into by the CPU).
inline int pin(const void *host, unsigned long long bytes) {
    Device &g = g_device;
    if (!g.device || !host || !bytes) return -1;
    const uintptr_t align = static_cast<uintptr_t>(g.host_alignment);
    const uintptr_t start = reinterpret_cast<uintptr_t>(host) & ~(align - 1);
    const uintptr_t end = (reinterpret_cast<uintptr_t>(host) + bytes + align - 1) & ~(align - 1);
    for (uintptr_t at = start; at < end;) {  // every page of it committed and writable
        MEMORY_BASIC_INFORMATION region;
        if (!VirtualQuery(reinterpret_cast<const void *>(at), &region, sizeof region) || region.State != MEM_COMMIT
            || !(region.Protect & (PAGE_READWRITE | PAGE_EXECUTE_READWRITE)))
            return -2;
        at = reinterpret_cast<uintptr_t>(region.BaseAddress) + region.RegionSize;
    }
    Pin pinned{start, end - start, host, VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkMemoryHostPointerPropertiesEXT properties{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
    if (g.vkGetMemoryHostPointerPropertiesEXT(g.device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
                                              reinterpret_cast<void *>(start), &properties) != VK_SUCCESS)
        return -3;
    VkExternalMemoryBufferCreateInfo external{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    external.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.pNext = &external;
    info.size = pinned.size;
    info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;  // (direct_copy's output too)
    if (g.vkCreateBuffer(g.device, &info, nullptr, &pinned.buffer) != VK_SUCCESS) return -4;
    VkMemoryRequirements requirements;
    g.vkGetBufferMemoryRequirements(g.device, pinned.buffer, &requirements);
    int type = memory_type(requirements.memoryTypeBits & properties.memoryTypeBits, 0);
    VkImportMemoryHostPointerInfoEXT import{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
    import.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    import.pHostPointer = reinterpret_cast<void *>(start);
    VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocate.pNext = &import;
    allocate.allocationSize = pinned.size;
    allocate.memoryTypeIndex = static_cast<uint32_t>(type);
    if (type < 0 || g.vkAllocateMemory(g.device, &allocate, nullptr, &pinned.memory) != VK_SUCCESS
        || g.vkBindBufferMemory(g.device, pinned.buffer, pinned.memory, 0) != VK_SUCCESS) {
        if (pinned.memory) g.vkFreeMemory(g.device, pinned.memory, nullptr);
        g.vkDestroyBuffer(g.device, pinned.buffer, nullptr);
        return -5;
    }
    std::lock_guard<std::mutex> lock(g_registry);
    g_pins.push_back(pinned);
    return 0;
}

inline int unpin(const void *host) {
    std::lock_guard<std::mutex> lock(g_registry);
    for (size_t i = 0; i < g_pins.size(); ++i) {
        if (g_pins[i].asked != host) continue;
        g_device.vkDestroyBuffer(g_device.device, g_pins[i].buffer, nullptr);
        g_device.vkFreeMemory(g_device.device, g_pins[i].memory, nullptr);
        g_pins.erase(g_pins.begin() + static_cast<std::ptrdiff_t>(i));
        return 0;
    }
    return -1;
}

// The pin holding [host, host + bytes): its buffer and the offset.
inline bool find_pin(const void *host, size_t bytes, VkBuffer &buffer, VkDeviceSize &offset) {
    const uintptr_t at = reinterpret_cast<uintptr_t>(host);
    std::lock_guard<std::mutex> lock(g_registry);
    for (const Pin &pinned : g_pins) {
        if (at >= pinned.start && at + bytes <= pinned.start + pinned.size) {
            buffer = pinned.buffer;
            offset = at - pinned.start;
            return true;
        }
    }
    return false;
}

}  // namespace handover

#pragma GCC diagnostic pop
