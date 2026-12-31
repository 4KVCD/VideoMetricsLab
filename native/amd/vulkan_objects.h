// RAII Vulkan wrappers (buffers, imported textures, and reusable command batches) built on `vulkan_device.h`.

#pragma once

#include <algorithm>
#include <utility>

#include "amd/vulkan_device.h"

// Vulkan structs are zero-initialized using `{VK_STRUCTURE_TYPE_...}`.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"

namespace handover {

// Move-only RAII wrapper for a Vulkan handle destroyed via `Device::*Destroy`.
template <class Handle, auto Destroy>
class Owned {
public:
    Owned() = default;
    Owned(Owned &&other) noexcept : handle_(std::exchange(other.handle_, Handle{})) {}
    // Swap instead of destroying immediately: default member-wise move assignment runs in declaration order,
    // which would otherwise free `Buffer::memory` before destroying `Buffer::buffer`.
    Owned &operator=(Owned &&other) noexcept {
        std::swap(handle_, other.handle_);
        return *this;
    }
    ~Owned() {
        if (handle_) (g_device.*Destroy)(g_device.device, handle_, nullptr);
    }

    Handle get() const { return handle_; }
    explicit operator bool() const { return handle_ != Handle{}; }
    // Returns the raw handle pointer for Vulkan creation calls (must be empty).
    Handle *put() { return &handle_; }

private:
    Handle handle_{};
};

using OwnedMemory = Owned<VkDeviceMemory, &Device::vkFreeMemory>;  // Freeing memory implicitly unmaps it.
using OwnedBuffer = Owned<VkBuffer, &Device::vkDestroyBuffer>;
using OwnedImage = Owned<VkImage, &Device::vkDestroyImage>;
using OwnedImageView = Owned<VkImageView, &Device::vkDestroyImageView>;
using OwnedFence = Owned<VkFence, &Device::vkDestroyFence>;
using OwnedCommandPool = Owned<VkCommandPool, &Device::vkDestroyCommandPool>;
using OwnedDescriptorPool = Owned<VkDescriptorPool, &Device::vkDestroyDescriptorPool>;

// Members are destroyed in reverse order, so dependent objects (buffers, images, views) are declared after `memory`.

// Device-local or persistently mapped host-visible Vulkan buffer.
struct Buffer {
    OwnedMemory memory;
    OwnedBuffer buffer;
    void *mapped = nullptr;
    VkDeviceSize size = 0;
};

// Imported D3D11 texture with optional UINT plane views for compute shader reads.
struct Image {
    OwnedMemory memory;
    OwnedImage image;
    OwnedImageView views[2];  // Luma and chroma UINT views (raw sample bits).
};

// Configures concurrent queue-family sharing when compute and copy queues belong to different families.
inline void both_families(VkBufferCreateInfo &info, uint32_t families[2]) {
    Device &g = g_device;
    families[0] = g.family;
    families[1] = g.copy_family;
    if (g.family == g.copy_family) return;
    info.sharingMode = VK_SHARING_MODE_CONCURRENT;
    info.queueFamilyIndexCount = 2;
    info.pQueueFamilyIndices = families;
}

// Allocates a `size`-byte buffer into `out` (device-local or mapped host-visible); leaves `out` unchanged on failure.
inline bool make_buffer(Buffer &out, VkDeviceSize size, bool host_visible) {
    Device &g = g_device;
    Buffer made;
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = std::max<VkDeviceSize>(4, (size + 3) & ~VkDeviceSize(3));
    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    uint32_t families[2];
    both_families(info, families);
    if (g.vkCreateBuffer(g.device, &info, nullptr, made.buffer.put()) != VK_SUCCESS) return false;
    VkMemoryRequirements requirements;
    g.vkGetBufferMemoryRequirements(g.device, made.buffer.get(), &requirements);
    int type = host_visible
        ? memory_type(requirements.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                                                       | VK_MEMORY_PROPERTY_HOST_CACHED_BIT)
        : memory_type(requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (type < 0 && host_visible)
        type = memory_type(requirements.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (type < 0) return false;
    VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocate.allocationSize = requirements.size;
    allocate.memoryTypeIndex = static_cast<uint32_t>(type);
    if (g.vkAllocateMemory(g.device, &allocate, nullptr, made.memory.put()) != VK_SUCCESS
        || g.vkBindBufferMemory(g.device, made.buffer.get(), made.memory.get(), 0) != VK_SUCCESS)
        return false;
    if (host_visible
        && g.vkMapMemory(g.device, made.memory.get(), 0, VK_WHOLE_SIZE, 0, &made.mapped) != VK_SUCCESS)
        return false;
    made.size = size;
    out = std::move(made);
    return true;
}

#ifdef _WIN32
// Imports a D3D11 shared texture `handle` (`type`, `width` x `height`, `format`) into `out` for `usage`.
inline bool import_texture(Image &out, HANDLE handle, VkExternalMemoryHandleTypeFlagBits type, uint32_t width,
                           uint32_t height, VkFormat format, VkImageCreateFlags flags, VkImageUsageFlags usage) {
    Device &g = g_device;
    VkExternalMemoryImageCreateInfo external{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO};
    external.handleTypes = type;
    VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    info.pNext = &external;
    info.flags = flags;
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = format;
    info.extent = {width, height, 1};
    info.mipLevels = info.arrayLayers = 1;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = usage;
    info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (g.vkCreateImage(g.device, &info, nullptr, out.image.put()) != VK_SUCCESS) return false;
    VkMemoryWin32HandlePropertiesKHR properties{VK_STRUCTURE_TYPE_MEMORY_WIN32_HANDLE_PROPERTIES_KHR};
    g.vkGetMemoryWin32HandlePropertiesKHR(g.device, type, handle, &properties);
    VkMemoryRequirements requirements;
    g.vkGetImageMemoryRequirements(g.device, out.image.get(), &requirements);
    const int memory = memory_type(requirements.memoryTypeBits & properties.memoryTypeBits, 0);
    VkMemoryDedicatedAllocateInfo exclusive{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
    exclusive.image = out.image.get();
    VkImportMemoryWin32HandleInfoKHR import{VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR};
    import.pNext = &exclusive;
    import.handleType = type;
    import.handle = handle;
    VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocate.pNext = &import;
    allocate.allocationSize = requirements.size;
    allocate.memoryTypeIndex = static_cast<uint32_t>(memory);
    return memory >= 0 && g.vkAllocateMemory(g.device, &allocate, nullptr, out.memory.put()) == VK_SUCCESS
           && g.vkBindImageMemory(g.device, out.image.get(), out.memory.get(), 0) == VK_SUCCESS;
}

#endif

// Single-command-buffer batch with a fence. Does not wait in its destructor: call `Slots::finish_copies()`
// before teardown if async submissions may be in flight.
struct Commands {
    OwnedCommandPool pool;
    OwnedFence fence;
    VkCommandBuffer buffer = VK_NULL_HANDLE;  // Owned by `pool`.
    // Set if a submit or fence wait failed; GPU may still own the buffer/fence, so further calls fail fast.
    bool broken = false;
    bool pending = false;  // Submitted and not yet waited on.
    bool copies_only = false;  // Uses `copy_queue` (which may lack compute support).

    // Creates the command pool, primary command buffer, and fence (`copies` selects `copy_queue`).
    bool make(bool copies = false) {
        Device &g = g_device;
        copies_only = copies;
        VkCommandPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pool_info.queueFamilyIndex = copies ? g.copy_family : g.family;
        VkCommandBufferAllocateInfo allocate{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocate.commandBufferCount = 1;
        VkFenceCreateInfo fence_info{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        if (g.vkCreateCommandPool(g.device, &pool_info, nullptr, pool.put()) != VK_SUCCESS) return false;
        allocate.commandPool = pool.get();
        return g.vkAllocateCommandBuffers(g.device, &allocate, &buffer) == VK_SUCCESS
               && g.vkCreateFence(g.device, &fence_info, nullptr, fence.put()) == VK_SUCCESS;
    }

    // Waits for any prior submission, resets the command buffer, begins recording, and inserts an entry memory barrier.
    void begin() {
        Device &g = g_device;
        if (!finish()) return;
        g.vkResetCommandBuffer(buffer, 0);
        VkCommandBufferBeginInfo info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        g.vkBeginCommandBuffer(buffer, &info);
        barrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, stages());
    }

    // Returns the pipeline stages supported by this batch's queue (omitting compute on transfer-only queues).
    VkPipelineStageFlags stages() const {
        return copies_only && !g_device.copy_compute ? VK_PIPELINE_STAGE_TRANSFER_BIT
                                                      : VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    }

    void barrier(VkPipelineStageFlags from, VkPipelineStageFlags to) {
        if (broken) return;
        VkMemoryBarrier memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        memory.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        memory.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        g_device.vkCmdPipelineBarrier(buffer, from, to, 0, 1, &memory, 0, nullptr, 0, nullptr);
    }

    // Ends recording and submits the batch; if `signal` is non-null, signals `g_device.timeline` and writes the value.
    bool submit(uint64_t *signal = nullptr) {
        Device &g = g_device;
        if (broken) return false;
        barrier(stages(), VK_PIPELINE_STAGE_HOST_BIT);
        g.vkEndCommandBuffer(buffer);
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &buffer;
        VkTimelineSemaphoreSubmitInfo timeline{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
        uint64_t value = 0;
        if (signal) {
            timeline.signalSemaphoreValueCount = 1;
            timeline.pSignalSemaphoreValues = &value;
            submit.pNext = &timeline;
            submit.signalSemaphoreCount = 1;
            submit.pSignalSemaphores = &g.timeline;
        }
        VkResult result;
        {
            std::lock_guard<std::mutex> lock(g.mutex);  // Keep timeline values strictly ordered with queue submissions.
            if (signal) value = ++g.timeline_value;
            result = g.vkQueueSubmit(copies_only ? g.copy_queue : g.queue, 1, &submit, fence.get());
            if (signal && result != VK_SUCCESS) --g.timeline_value;
        }
        if (signal) *signal = value;
        if (result != VK_SUCCESS) {
            broken = true;
            return false;
        }
        pending = true;
        return true;
    }

    // Waits for the last submitted batch (up to 60 s) so host reads see its writes.
    bool finish() {
        Device &g = g_device;
        if (broken) return false;
        if (!pending) return true;
        const VkFence done = fence.get();
        const VkResult result = g.vkWaitForFences(g.device, 1, &done, VK_TRUE, 60ull * 1000 * 1000 * 1000);
        if (result != VK_SUCCESS) {
            broken = true;
            if (result == VK_TIMEOUT) g.stuck = true;
            return false;
        }
        g.vkResetFences(g.device, 1, &done);
        pending = false;
        return true;
    }

    // Submits the batch and waits synchronously for completion.
    bool run() { return submit() && finish(); }
};

}  // namespace handover

#pragma GCC diagnostic pop
