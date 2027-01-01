// Library-wide external memory registry for GPU hand-over (`nvf_import_vulkan` for external Vulkan buffers
// and `nvf_pin` for host memory). Shared by all decoders within the same DLL (`amf_frames.dll` or `mf_frames.dll`).

#pragma once

#include <cstddef>

#include "amd/vulkan_objects.h"

// Vulkan structs are zero-initialized using `{VK_STRUCTURE_TYPE_...}`.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"

namespace handover {

// An imported external Vulkan buffer (`nvf_import_vulkan`). Each import gets a unique synthetic base in bits 40+
// so callers can pass `base + offset` addresses just like CUDA device pointers.
struct Import {
    unsigned long long base;
    VkDeviceSize size;
    OwnedMemory memory;
    OwnedBuffer buffer;
};

// Page-aligned host memory region mapped into Vulkan for direct GPU writes (`nvf_pin`).
struct Pin {
    uintptr_t start;
    size_t size;
    const void *asked;
    OwnedMemory memory;
    OwnedBuffer buffer;
};

// Library-wide import and pin registries, intentionally leaked at process exit so static destructors
// never call into an already-unloaded graphics driver during DLL teardown.
inline std::mutex g_registry;
inline std::vector<Import> &g_imports = *new std::vector<Import>;
inline std::vector<Pin> &g_pins = *new std::vector<Pin>;
inline unsigned long long g_next_import = 1;

// Imports a dedicated external Vulkan allocation (e.g. from Vulkan VMAF's `vv_export`) as a GPU copy destination.
// Returns 0 on success (writing a synthetic `*address` for `nvf_copy_luma` and handle `*memory` for `nvf_unimport`),
// or a negative error (-4 if the exporter's device/driver UUID does not match this Vulkan device).
inline int import_memory(void *handle, unsigned long long bytes, uint32_t memory_type, const uint8_t *device_uuid,
                         const uint8_t *driver_uuid, unsigned long long *address, void **memory) {
    Device &g = g_device;
    if (!g.device) return -1;
    if (memcmp(device_uuid, g.device_uuid, VK_UUID_SIZE) || memcmp(driver_uuid, g.driver_uuid, VK_UUID_SIZE)) return -4;
    Import imported{};
    VkExternalMemoryBufferCreateInfo external{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
#ifdef _WIN32
    external.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
#else
    if (!g.external_fd) return -1;
    external.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
#endif
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.pNext = &external;
    info.size = bytes;
    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
#ifndef _WIN32
    info.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
#endif
    if (g.vkCreateBuffer(g.device, &info, nullptr, imported.buffer.put()) != VK_SUCCESS) return -2;
    VkMemoryRequirements requirements;
    g.vkGetBufferMemoryRequirements(g.device, imported.buffer.get(), &requirements);
    VkMemoryDedicatedAllocateInfo exclusive{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
    exclusive.buffer = imported.buffer.get();
#ifndef _WIN32
    if (bytes != requirements.size) return -3;
    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    flags.pNext = &exclusive;
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkImportMemoryFdInfoKHR import{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR};
    import.pNext = &flags;
    import.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    import.fd = dup(static_cast<int>(reinterpret_cast<intptr_t>(handle)));
    if (import.fd < 0) return -3;
#else
    VkImportMemoryWin32HandleInfoKHR import{VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR};
    import.pNext = &exclusive;
    import.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
    import.handle = handle;
#endif
    VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocate.pNext = &import;
    allocate.allocationSize = bytes;
    allocate.memoryTypeIndex = memory_type;
    if (memory_type >= g.memory.memoryTypeCount || !(requirements.memoryTypeBits & (1u << memory_type))
        || g.vkAllocateMemory(g.device, &allocate, nullptr, imported.memory.put()) != VK_SUCCESS) {
#ifndef _WIN32
        close(import.fd);
#endif
        return -3;
    }
    if (g.vkBindBufferMemory(g.device, imported.buffer.get(), imported.memory.get(), 0) != VK_SUCCESS) return -3;
    imported.size = bytes;
    std::lock_guard<std::mutex> lock(g_registry);
    imported.base = (g_next_import++) << 40;
    *address = imported.base;
    *memory = reinterpret_cast<void *>(static_cast<uintptr_t>(imported.base));
    g_imports.push_back(std::move(imported));
    return 0;
}

// Releases an import after waiting for in-flight async copies (`nvf_copy_luma_async`).
// If copies are stuck (`!copies_ended()`), leaks the import rather than freeing memory the GPU may still write.
inline void unimport(void *memory) {
    if (!copies_ended()) return;
    const unsigned long long base = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(memory));
    std::lock_guard<std::mutex> lock(g_registry);
    for (size_t i = 0; i < g_imports.size(); ++i) {
        if (g_imports[i].base != base) continue;
        g_imports.erase(g_imports.begin() + static_cast<std::ptrdiff_t>(i));
        return;
    }
}

// Looks up the imported buffer and byte offset covering `[address, address + bytes)`.
inline bool find_import(unsigned long long address, unsigned long long bytes, VkBuffer &buffer, VkDeviceSize &offset) {
    std::lock_guard<std::mutex> lock(g_registry);
    for (const Import &imported : g_imports) {
        if (address >= imported.base && address + bytes <= imported.base + imported.size) {
            buffer = imported.buffer.get();
            offset = address - imported.base;
            return true;
        }
    }
    return false;
}

// Maps committed, writable host memory pages around `[host, host + bytes)` into Vulkan via
// `VK_EXT_external_memory_host` for direct GPU writes. Returns 0 on success or a negative error (CPU copy fallback).
inline int pin(const void *host, unsigned long long bytes) {
    Device &g = g_device;
    if (!g.device || !host || !bytes) return -1;
    const uintptr_t align = static_cast<uintptr_t>(g.host_alignment);
    const uintptr_t start = reinterpret_cast<uintptr_t>(host) & ~(align - 1);
    const uintptr_t end = (reinterpret_cast<uintptr_t>(host) + bytes + align - 1) & ~(align - 1);
#ifndef _WIN32
    // Only import complete, caller-owned pages. Other inputs use readback.
    if (!g.vkGetMemoryHostPointerPropertiesEXT || start != reinterpret_cast<uintptr_t>(host) || end - start != bytes)
        return -2;
#else
    for (uintptr_t at = start; at < end;) {  // Verify every page in the aligned range is committed and writable.
        MEMORY_BASIC_INFORMATION region;
        if (!VirtualQuery(reinterpret_cast<const void *>(at), &region, sizeof region) || region.State != MEM_COMMIT
            || !(region.Protect & (PAGE_READWRITE | PAGE_EXECUTE_READWRITE)))
            return -2;
        at = reinterpret_cast<uintptr_t>(region.BaseAddress) + region.RegionSize;
    }
#endif
    Pin pinned{start, end - start, host, {}, {}};
    VkMemoryHostPointerPropertiesEXT properties{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
    if (g.vkGetMemoryHostPointerPropertiesEXT(g.device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
                                              reinterpret_cast<void *>(start), &properties) != VK_SUCCESS)
        return -3;
    VkExternalMemoryBufferCreateInfo external{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    external.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.pNext = &external;
    info.size = pinned.size;
    info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;  // Also written by `direct_copy`.
    if (g.vkCreateBuffer(g.device, &info, nullptr, pinned.buffer.put()) != VK_SUCCESS) return -4;
    VkMemoryRequirements requirements;
    g.vkGetBufferMemoryRequirements(g.device, pinned.buffer.get(), &requirements);
    int type = memory_type(requirements.memoryTypeBits & properties.memoryTypeBits, 0);
    VkImportMemoryHostPointerInfoEXT import{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
    import.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    import.pHostPointer = reinterpret_cast<void *>(start);
    VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocate.pNext = &import;
    allocate.allocationSize = pinned.size;
    allocate.memoryTypeIndex = static_cast<uint32_t>(type);
    if (type < 0 || g.vkAllocateMemory(g.device, &allocate, nullptr, pinned.memory.put()) != VK_SUCCESS
        || g.vkBindBufferMemory(g.device, pinned.buffer.get(), pinned.memory.get(), 0) != VK_SUCCESS)
        return -5;
    std::lock_guard<std::mutex> lock(g_registry);
    g_pins.push_back(std::move(pinned));
    return 0;
}

// Unpins host memory. If the GPU previously hung (`Device::stuck`), keeps the Vulkan mapping alive until
// process exit while clearing its lookup fields so future allocations at the same address won't alias it.
inline int unpin(const void *host) {
    std::lock_guard<std::mutex> lock(g_registry);
    for (size_t i = 0; i < g_pins.size(); ++i) {
        if (g_pins[i].asked != host) continue;
        if (g_device.stuck) {
            g_pins[i].asked = nullptr;
            g_pins[i].size = 0;
        } else {
            g_pins.erase(g_pins.begin() + static_cast<std::ptrdiff_t>(i));
        }
        return 0;
    }
    return -1;
}

// Looks up the pinned buffer and byte offset covering `[host, host + bytes)`.
inline bool find_pin(const void *host, size_t bytes, VkBuffer &buffer, VkDeviceSize &offset) {
    const uintptr_t at = reinterpret_cast<uintptr_t>(host);
    std::lock_guard<std::mutex> lock(g_registry);
    for (const Pin &pinned : g_pins) {
        if (at >= pinned.start && at + bytes <= pinned.start + pinned.size) {
            buffer = pinned.buffer.get();
            offset = at - pinned.start;
            return true;
        }
    }
    return false;
}

}  // namespace handover

#pragma GCC diagnostic pop
