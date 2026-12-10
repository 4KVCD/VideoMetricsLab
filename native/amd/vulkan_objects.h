// What a decoder's hand-over is made of on the process's Vulkan device (vulkan_device.h): buffers, and commands
// recorded and run one batch at a time.

#pragma once

#include <algorithm>

#include "amd/vulkan_device.h"

// Vulkan's structures are made as {sType}, the rest zero.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"

namespace handover {

// A buffer of `size` bytes: device-local, or host-visible and mapped.
struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void *mapped = nullptr;
    VkDeviceSize size = 0;
};

// A buffer both queues use (written by one, read by the other): shared by
// their families, where they are two.
inline void both_families(VkBufferCreateInfo &info, uint32_t families[2]) {
    Device &g = g_device;
    families[0] = g.family;
    families[1] = g.copy_family;
    if (g.family == g.copy_family) return;
    info.sharingMode = VK_SHARING_MODE_CONCURRENT;
    info.queueFamilyIndexCount = 2;
    info.pQueueFamilyIndices = families;
}

inline bool make_buffer(Buffer &out, VkDeviceSize size, bool host_visible) {
    Device &g = g_device;
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = std::max<VkDeviceSize>(4, (size + 3) & ~VkDeviceSize(3));
    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    uint32_t families[2];
    both_families(info, families);
    if (g.vkCreateBuffer(g.device, &info, nullptr, &out.buffer) != VK_SUCCESS) return false;
    VkMemoryRequirements requirements;
    g.vkGetBufferMemoryRequirements(g.device, out.buffer, &requirements);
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
    if (g.vkAllocateMemory(g.device, &allocate, nullptr, &out.memory) != VK_SUCCESS
        || g.vkBindBufferMemory(g.device, out.buffer, out.memory, 0) != VK_SUCCESS)
        return false;
    if (host_visible && g.vkMapMemory(g.device, out.memory, 0, VK_WHOLE_SIZE, 0, &out.mapped) != VK_SUCCESS) return false;
    out.size = size;
    return true;
}

inline void free_buffer(Buffer &buffer) {
    Device &g = g_device;
    if (buffer.buffer) g.vkDestroyBuffer(g.device, buffer.buffer, nullptr);
    if (buffer.memory) g.vkFreeMemory(g.device, buffer.memory, nullptr);  // unmaps
    buffer = Buffer{};
}

// Commands recorded and run one batch at a time, waited for.
struct Commands {
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer buffer = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    // A batch that failed or never finished: its buffer and fence may still be
    // the GPU's, and are never used again (each later run fails).
    bool broken = false;
    bool pending = false;  // submitted, not yet waited for
    bool copies_only = false;  // on the copy queue (copy_queue), which may not compute

    // `copies`: for the copy queue.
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
        if (g.vkCreateCommandPool(g.device, &pool_info, nullptr, &pool) != VK_SUCCESS) return false;
        allocate.commandPool = pool;
        return g.vkAllocateCommandBuffers(g.device, &allocate, &buffer) == VK_SUCCESS
               && g.vkCreateFence(g.device, &fence_info, nullptr, &fence) == VK_SUCCESS;
    }

    // Begins a batch (once the last one is done), after everything the queue
    // ran before has been written.
    void begin() {
        Device &g = g_device;
        if (!finish()) return;
        g.vkResetCommandBuffer(buffer, 0);
        VkCommandBufferBeginInfo info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        g.vkBeginCommandBuffer(buffer, &info);
        barrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, stages());
    }

    // The stages its commands run in: a transfer-only queue has no compute stage.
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

    // Ends the batch and submits it; `signal`: also signalling the device's
    // timeline semaphore, with the value given back.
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
            std::lock_guard<std::mutex> lock(g.mutex);  // (the values in the order of the submissions)
            if (signal) value = ++g.timeline_value;
            result = g.vkQueueSubmit(copies_only ? g.copy_queue : g.queue, 1, &submit, fence);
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

    // Waits for the batch submitted last, if any; the host then sees what it wrote.
    bool finish() {
        Device &g = g_device;
        if (broken) return false;
        if (!pending) return true;
        if (g.vkWaitForFences(g.device, 1, &fence, VK_TRUE, 60ull * 1000 * 1000 * 1000) != VK_SUCCESS) {
            broken = true;
            return false;
        }
        g.vkResetFences(g.device, 1, &fence);
        pending = false;
        return true;
    }

    // Runs the batch and waits for it.
    bool run() { return submit() && finish(); }

    void free() {
        Device &g = g_device;
        if (pending && !broken) g.vkWaitForFences(g.device, 1, &fence, VK_TRUE, 60ull * 1000 * 1000 * 1000);
        if (fence) g.vkDestroyFence(g.device, fence, nullptr);
        if (pool) g.vkDestroyCommandPool(g.device, pool, nullptr);  // and its buffer
        *this = Commands{};
    }
};

}  // namespace handover

#pragma GCC diagnostic pop
