// Per-decoder GPU hand-over slots for AMD (`Params.handover`): the AMD counterpart to `nvdec_frames`'s
// GPU-resident pool, feeding Vulkan VMAF (`vmaf_vulkan.dll`) and libvmaf's CPU features without extra CPU copies.
//
// Two paths are supported:
// 1. Direct texture hold (`Slots::hold`, `direct_copy`, `amf_direct.slang`): when Vulkan can import the decoder's
//    shared D3D11 textures directly, each slot holds its decoded texture in place and shaders read from it directly.
//    Used by `mf_frames.cpp` for all frames and by `amf_frames.cpp` when supported (113 vs 99 fps 4K decode and
//    75 vs 60 fps VMAF v1 on Radeon 780M, with identical scores).
// 2. Fallback slot buffers: D3D11 copies each cropped frame into a shared texture, and Vulkan unpacks it into a
//    planar slot buffer (via `amf_handover.slang`). The decode thread waits for both copies; on Radeon 780M,
//    async submission here increased CPU usage up to 20% on VMAF v1 without speeding it up.
//
// In both paths, outputs go directly to imported Vulkan VMAF buffers (`nvf_import_vulkan`) or pinned host memory
// (`nvf_pin` via `VK_EXT_external_memory_host`), falling back to a host-visible staging buffer + memcpy only for
// unpinned destinations.
//
// Note: AMF's native Vulkan decoder is intentionally avoided — on Radeon 780M (driver 32.0.31041.1004) it
// misdecodes the last HEVC B-frames before a closed-GOP IDR, whereas D3D11 AMF and FFmpeg D3D11VA/Vulkan are correct.

#pragma once

#include <array>
#include <atomic>
#include <utility>

#include "amd/shared_memory.h"
#include "amd/vulkan_objects.h"
#include "gpu_frames.h"

// Vulkan structs are zero-initialized using `{VK_STRUCTURE_TYPE_...}`.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"

namespace handover {

// Layout of one planar component within a slot buffer.
struct Plane {
    VkDeviceSize offset;
    size_t row_bytes, rows;
};

// A decoder pool D3D11 texture (identified by KMT handle) imported into Vulkan with Y and UV image views.
struct Source {
    HANDLE handle = nullptr;  // Shared KMT handle identifying the D3D11 texture.
    uint32_t width = 0, height = 0;
    Image texture;
    VkDescriptorSet set = VK_NULL_HANDLE;  // Plane views descriptor set from `Slots::direct_descriptors`.
};

// Command buffer and output descriptor sets for `Slots::direct_copy`. Descriptor sets are updated per copy
// rather than cached by buffer handle, because imports/pins are dynamic and Vulkan may reuse destroyed handles.
struct DirectBatch {
    Commands commands;
    VkDescriptorSet outputs[3] = {};  // Y, U, V destination sets from `Slots::direct_descriptors`.
};

// Per-decoder GPU hand-over slots and command buffers. Callers must call `finish_copies()` before
// destroying `Slots` or releasing held decoder textures.
struct Slots {
    Params params{};
    size_t sample = 1;
    std::string error;
    std::mutex copy_lock;  // Serializes caller-side copy/download operations out of slots.

    // Destroyed in reverse declaration order: command buffers first, then buffers/images and their descriptor pools.

    // Fallback copy path (`amf_frames.cpp`): double-buffered shared D3D11 textures, planar slot buffers
    // (`frame_bytes` each), and an interleaved chroma scratch buffer (used on the decode thread).
    OwnedDescriptorPool descriptors;
    std::vector<VkDescriptorSet> sets;  // Per-slot descriptor set binding the slot buffer and `chroma`.
    Image pictures[2];
    Buffer staging;  // Lazily allocated host-visible buffer for unpinned downloads.
    Buffer chroma;
    std::vector<Buffer> slots;

    // Direct texture-hold path: a slot references an imported decoder texture (`held[slot]`) and
    // `direct_plane` (`amf_direct.slang`) copies straight to Vulkan VMAF, pinned host memory, or staging.
    // The decoder surface remains pinned to the slot until released.
    struct Held {
        int source = -1;  // Index into `sources`, or -1 if stored in the fallback slot buffer.
        int x = 0, y = 0;  // Crop origin in luma samples within the texture.
        uint64_t copied = 0;  // Timeline semaphore value for the last async copy (0 if none).
    };
    std::vector<Held> held;  // One entry per slot.
    static constexpr uint32_t kMaxSources = 64;
    // Descriptor pool for `sources` and `DirectBatch` outputs; allocated only on the decode thread
    // (`can_hold`, `source_of`) to avoid concurrent pool mutations.
    OwnedDescriptorPool direct_descriptors;
    // Fixed-size array so `source_of` on the decode thread can append without reallocating while
    // `direct_copy` concurrently reads earlier entries.
    std::array<Source, kMaxSources> sources{};
    std::atomic<size_t> source_count{0};

    // Ring of async copy batches (`Device::timeline`); `active` points to the batch being recorded.
    static constexpr int kRing = 8;
    DirectBatch ring[kRing];
    int next_ring = 0;
    DirectBatch direct;  // Synchronous compute-queue batch (serialized by `copy_lock`).
    DirectBatch *active = &direct;
    Commands copying;  // Fallback copy-queue commands for `nvf_copy_luma` / `nvf_download*` (under `copy_lock`).
    Commands converting[2];  // Decode-thread commands moving `pictures[i]` into a slot buffer.

    // Returns the Vulkan 2-plane format matching D3D11's NV12 or P010 surfaces.
    VkFormat picture_format() const {
        return sample == 2 ? VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16 : VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
    }

    Plane plane(int index) const {
        const size_t w = static_cast<size_t>(params.crop_w), h = static_cast<size_t>(params.crop_h);
        const size_t cw = (w + 1) / 2, ch = (h + 1) / 2;
        if (index == 0) return {0, w * sample, h};
        return {static_cast<VkDeviceSize>(w * h * sample + (index - 1) * cw * ch * sample), cw * sample, ch};
    }

    // Imports a crop-sized shared D3D11 NT texture into `pictures[index]` and transitions it to GENERAL layout.
    bool import_picture(int index, HANDLE texture, std::string &why) {
        Commands &c = converting[index];
        if (!c.make()) {
            why = "making the hand-over's commands failed";
            return false;
        }
        why = "Vulkan cannot take Direct3D 11's pictures";
        if (!import_texture(pictures[index], texture, VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_BIT,
                            static_cast<uint32_t>(params.crop_w), static_cast<uint32_t>(params.crop_h),
                            picture_format(), 0, VK_IMAGE_USAGE_TRANSFER_SRC_BIT))
            return false;
        // Transition once to GENERAL layout before D3D11 writes to it.
        c.begin();
        image_barrier(index, VK_IMAGE_LAYOUT_UNDEFINED, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED);
        if (!c.run()) return false;
        why.clear();
        return true;
    }

    // Records a layout/queue-family ownership barrier for `pictures[index]` (D3D11 uses `VK_QUEUE_FAMILY_EXTERNAL`).
    void image_barrier(int index, VkImageLayout layout, uint32_t from, uint32_t to) {
        VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        barrier.srcAccessMask = 0;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        barrier.oldLayout = layout;
        barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        barrier.srcQueueFamilyIndex = from;
        barrier.dstQueueFamilyIndex = to;
        barrier.image = pictures[index].image.get();
        barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        g_device.vkCmdPipelineBarrier(converting[index].buffer,
                                      VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                      VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);
    }

    // Initializes slots and command buffers. When `textures` is non-null (`amf_frames.cpp`), imports the
    // two shared fallback textures and allocates planar slot buffers. When null (`mf_frames.cpp`), all
    // frames use direct texture holds, saving ~6 x 25 MB of VRAM per 4K decoder.
    bool make(const Params &p, const HANDLE textures[2], std::string &why) {
        Device &g = g_device;
        params = p;
        sample = p.bit_depth > 8 ? 2 : 1;
        slots.resize(static_cast<size_t>(p.pool));
        if (!copying.make(true)) {
            why = "making the hand-over's buffers failed";
            return false;
        }
        if (!textures) return true;
        for (Buffer &slot : slots) {
            if (!make_buffer(slot, frame_bytes(p), false)) {
                why = "out of GPU memory for the hand-over's pictures";
                return false;
            }
        }
        const size_t cw = static_cast<size_t>((p.crop_w + 1) / 2), ch = static_cast<size_t>((p.crop_h + 1) / 2);
        if (!make_buffer(chroma, cw * ch * 2 * sample, false)) {
            why = "making the hand-over's buffers failed";
            return false;
        }
        if (!import_picture(0, textures[0], why) || !import_picture(1, textures[1], why)) return false;
        VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, static_cast<uint32_t>(2 * p.pool)};
        VkDescriptorPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pool_info.maxSets = static_cast<uint32_t>(p.pool);
        pool_info.poolSizeCount = 1;
        pool_info.pPoolSizes = &size;
        if (g.vkCreateDescriptorPool(g.device, &pool_info, nullptr, descriptors.put()) != VK_SUCCESS) {
            why = "making the hand-over's descriptors failed";
            return false;
        }
        sets.resize(slots.size());
        std::vector<VkDescriptorSetLayout> layouts(slots.size(), g.set_layout);
        VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        allocate.descriptorPool = descriptors.get();
        allocate.descriptorSetCount = static_cast<uint32_t>(sets.size());
        allocate.pSetLayouts = layouts.data();
        if (g.vkAllocateDescriptorSets(g.device, &allocate, sets.data()) != VK_SUCCESS) {
            why = "making the hand-over's descriptors failed";
            return false;
        }
        for (size_t i = 0; i < slots.size(); ++i) {
            VkDescriptorBufferInfo infos[2] = {{slots[i].buffer.get(), 0, VK_WHOLE_SIZE},
                                               {chroma.buffer.get(), 0, VK_WHOLE_SIZE}};
            VkWriteDescriptorSet writes[2] = {};
            for (uint32_t b = 0; b < 2; ++b) {
                writes[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[b].dstSet = sets[i];
                writes[b].dstBinding = b;
                writes[b].descriptorCount = 1;
                writes[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writes[b].pBufferInfo = &infos[b];
            }
            g.vkUpdateDescriptorSets(g.device, 2, writes, 0, nullptr);
        }
        return true;
    }

    // Unpacks the frame D3D11 copied into `pictures[index]` into planar slot buffer `slot`.
    bool convert(int slot, int index) {
        Device &g = g_device;
        const VkImage picture = pictures[index].image.get();
        Commands &c = converting[index];
        c.begin();
        if (c.broken) return false;
        image_barrier(index, VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_EXTERNAL, g.family);  // Acquire from D3D11.
        VkBufferImageCopy luma{};
        luma.bufferRowLength = static_cast<uint32_t>(params.crop_w);
        luma.imageSubresource = {VK_IMAGE_ASPECT_PLANE_0_BIT, 0, 0, 1};
        luma.imageExtent = {static_cast<uint32_t>(params.crop_w), static_cast<uint32_t>(params.crop_h), 1};
        g.vkCmdCopyImageToBuffer(c.buffer, picture, VK_IMAGE_LAYOUT_GENERAL, slots[slot].buffer.get(), 1, &luma);
        const uint32_t cw = static_cast<uint32_t>((params.crop_w + 1) / 2), ch = static_cast<uint32_t>((params.crop_h + 1) / 2);
        if (!params.luma_only) {
            VkBufferImageCopy uv{};
            uv.bufferRowLength = cw;
            uv.imageSubresource = {VK_IMAGE_ASPECT_PLANE_1_BIT, 0, 0, 1};
            uv.imageExtent = {cw, ch, 1};
            g.vkCmdCopyImageToBuffer(c.buffer, picture, VK_IMAGE_LAYOUT_GENERAL, chroma.buffer.get(), 1, &uv);
        }
        const uint32_t luma_count = static_cast<uint32_t>(params.crop_w) * static_cast<uint32_t>(params.crop_h);
        const uint32_t first = params.shift ? 0 : luma_count;
        const uint32_t end = luma_count + (params.luma_only ? 0 : cw * ch);
        if (first < end) {  // Shift 10-bit samples and deinterleave chroma into planar layout.
            c.barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            const uint32_t groups = std::min<uint32_t>((end - first + 255) / 256, 65535);
            const uint32_t constants[6] = {first, luma_count, cw * ch, static_cast<uint32_t>(params.luma_only),
                                           static_cast<uint32_t>(params.shift), groups * 256};
            g.vkCmdBindPipeline(c.buffer, VK_PIPELINE_BIND_POINT_COMPUTE, g.pipelines[sample == 2 ? 1 : 0]);
            g.vkCmdBindDescriptorSets(c.buffer, VK_PIPELINE_BIND_POINT_COMPUTE, g.pipeline_layout, 0, 1, &sets[slot], 0,
                                      nullptr);
            g.vkCmdPushConstants(c.buffer, g.pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof constants, constants);
            g.vkCmdDispatch(c.buffer, groups, 1, 1);
        }
        image_barrier(index, VK_IMAGE_LAYOUT_GENERAL, g.family, VK_QUEUE_FAMILY_EXTERNAL);  // Release back to D3D11.
        return c.run();
    }

    // Returns true if direct texture holds are available (`amf_direct.slang` pipelines exist),
    // lazily allocating the descriptor pool and command batches on first call.
    bool can_hold() {
        Device &g = g_device;
        if (!g.direct_pipelines[0] || !g.direct_pipelines[1]) return false;
        if (direct_descriptors) return true;
        held.assign(slots.size(), Held{});
        if (!direct.commands.make()) return false;
        for (DirectBatch &batch : ring)
            if (!batch.commands.make()) return false;
        constexpr uint32_t outputs = 3 * (kRing + 1);  // 3 planes per batch across `direct` and `ring`.
        VkDescriptorPoolSize sizes[2] = {{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 2 * kMaxSources},
                                         {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 * outputs}};
        VkDescriptorPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pool_info.maxSets = kMaxSources + outputs;
        pool_info.poolSizeCount = 2;
        pool_info.pPoolSizes = sizes;
        OwnedDescriptorPool pool;
        if (g.vkCreateDescriptorPool(g.device, &pool_info, nullptr, pool.put()) != VK_SUCCESS) return false;
        const VkDescriptorSetLayout layouts[3] = {g.direct_layouts[1], g.direct_layouts[1], g.direct_layouts[1]};
        VkDescriptorSetAllocateInfo set_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        set_info.descriptorPool = pool.get();
        set_info.descriptorSetCount = 3;
        set_info.pSetLayouts = layouts;
        if (g.vkAllocateDescriptorSets(g.device, &set_info, direct.outputs) != VK_SUCCESS) return false;
        for (DirectBatch &batch : ring)
            if (g.vkAllocateDescriptorSets(g.device, &set_info, batch.outputs) != VK_SUCCESS) return false;
        direct_descriptors = std::move(pool);
        return true;
    }

    // Returns the index in `sources` for D3D11 KMT texture `handle` (`width` x `height`), importing it
    // on first sight, or -1 with an error message in `why`.
    int source_of(HANDLE handle, uint32_t width, uint32_t height, std::string &why) {
        const size_t count = source_count.load(std::memory_order_relaxed);  // Only this thread writes `source_count`.
        for (size_t i = 0; i < count; ++i)
            if (sources[i].handle == handle) return static_cast<int>(i);
        if (count >= kMaxSources) {
            why = "AMD's decoder has more pictures than the hand-over takes";
            return -1;
        }
        Device &g = g_device;
        Source source;
        source.handle = handle;
        source.width = width;
        source.height = height;
        if (!import_texture(source.texture, handle, VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_KMT_BIT, width, height,
                            picture_format(), VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT,  // Needed to create UINT plane views.
                            VK_IMAGE_USAGE_SAMPLED_BIT)) {
            why = "Vulkan cannot take AMD's decoded pictures";
            return -1;
        }
        const bool wide = sample == 2;
        for (int plane = 0; plane < 2; ++plane) {
            VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            view.image = source.texture.image.get();
            view.viewType = VK_IMAGE_VIEW_TYPE_2D;
            view.format = plane == 0 ? (wide ? VK_FORMAT_R16_UINT : VK_FORMAT_R8_UINT)
                                     : (wide ? VK_FORMAT_R16G16_UINT : VK_FORMAT_R8G8_UINT);
            view.subresourceRange = {static_cast<VkImageAspectFlags>(plane == 0 ? VK_IMAGE_ASPECT_PLANE_0_BIT
                                                                                : VK_IMAGE_ASPECT_PLANE_1_BIT),
                                     0, 1, 0, 1};
            if (g.vkCreateImageView(g.device, &view, nullptr, source.texture.views[plane].put()) != VK_SUCCESS) {
                why = "Vulkan cannot view AMD's decoded pictures' planes";
                return -1;
            }
        }
        VkDescriptorSetAllocateInfo set_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        set_info.descriptorPool = direct_descriptors.get();
        set_info.descriptorSetCount = 1;
        set_info.pSetLayouts = &g.direct_layouts[0];
        if (g.vkAllocateDescriptorSets(g.device, &set_info, &source.set) != VK_SUCCESS) {
            why = "making the hand-over's descriptors failed";
            return -1;
        }
        VkDescriptorImageInfo images[2] = {{VK_NULL_HANDLE, source.texture.views[0].get(), VK_IMAGE_LAYOUT_GENERAL},
                                           {VK_NULL_HANDLE, source.texture.views[1].get(), VK_IMAGE_LAYOUT_GENERAL}};
        VkWriteDescriptorSet writes[2] = {};
        for (uint32_t b = 0; b < 2; ++b) {
            writes[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[b].dstSet = source.set;
            writes[b].dstBinding = b;
            writes[b].descriptorCount = 1;
            writes[b].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            writes[b].pImageInfo = &images[b];
        }
        g.vkUpdateDescriptorSets(g.device, 2, writes, 0, nullptr);
        sources[count] = std::move(source);
        source_count.store(count + 1, std::memory_order_release);
        return static_cast<int>(count);
    }

    // Binds `slot` to `sources[source]` with crop origin `(x, y)` (called on decode thread before queueing).
    void hold(int slot, int source, int x, int y) { held[static_cast<size_t>(slot)] = {source, x, y}; }

    // Clears `slot`'s direct texture hold when the slot is returned to the decoder.
    void unhold(int slot) {
        if (static_cast<size_t>(slot) < held.size()) held[static_cast<size_t>(slot)] = Held{};
    }

    // Returns the timeline value for `slot`'s last in-flight async copy (0 if none).
    uint64_t copy_pending(int slot) const {
        return static_cast<size_t>(slot) < held.size() ? held[static_cast<size_t>(slot)].copied : 0;
    }

    // Returns true if async timeline-signalled copies are supported on this device.
    bool can_signal() const { return g_device.timeline != VK_NULL_HANDLE && direct_descriptors; }

    // Waits for every in-flight async copy batch in `ring` to complete.
    void finish_copies() {
        std::lock_guard<std::mutex> lock(copy_lock);
        for (DirectBatch &batch : ring) batch.commands.finish();
    }

    // Verifies that `slot` has an allocated fallback buffer (absent when `make()` was called with null `textures`).
    bool slot_buffer_ready(int slot) {
        if (static_cast<size_t>(slot) < slots.size() && slots[static_cast<size_t>(slot)].buffer) return true;
        error = "the picture is neither held nor in a slot buffer";
        return false;
    }

    bool holds(int slot) const {
        return static_cast<size_t>(slot) < held.size() && held[static_cast<size_t>(slot)].source >= 0;
    }

    // Binds `buffer` to `set` as `amf_direct.slang`'s output (binding 0: scalar samples, binding 1: 16-byte vectors).
    static void write_output(VkDescriptorSet set, VkBuffer buffer) {
        VkDescriptorBufferInfo info{buffer, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet writes[2] = {};
        for (uint32_t b = 0; b < 2; ++b) {  // Scalar and 16-byte vectorized views of the same buffer.
            writes[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[b].dstSet = set;
            writes[b].dstBinding = b;
            writes[b].descriptorCount = 1;
            writes[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[b].pBufferInfo = &info;
        }
        g_device.vkUpdateDescriptorSets(g_device.device, 2, writes, 0, nullptr);
    }

    // Acquires `source`'s texture from D3D11 (`VK_QUEUE_FAMILY_EXTERNAL`) before compute reads, or releases it after.
    void source_barrier(const Source &source, bool acquire) {
        Device &g = g_device;
        VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        barrier.srcAccessMask = acquire ? 0 : VK_ACCESS_SHADER_READ_BIT;
        barrier.dstAccessMask = acquire ? VK_ACCESS_SHADER_READ_BIT : 0;
        barrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        barrier.srcQueueFamilyIndex = acquire ? VK_QUEUE_FAMILY_EXTERNAL : g.family;
        barrier.dstQueueFamilyIndex = acquire ? g.family : VK_QUEUE_FAMILY_EXTERNAL;
        barrier.image = source.texture.image.get();
        barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        g.vkCmdPipelineBarrier(active->commands.buffer,
                               acquire ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               acquire ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0,
                               nullptr, 0, nullptr, 1, &barrier);
    }

    // Records a compute dispatch copying plane `index` (0=Y, 1=U, 2=V) of held `slot` into `buffer`
    // at `offset` with row stride `pitch`. Requires `active` to be begun and the texture acquired.
    // Returns false if `offset` or `pitch` is not sample-aligned.
    bool direct_plane(int slot, int index, VkBuffer buffer, VkDeviceSize offset, VkDeviceSize pitch) {
        Device &g = g_device;
        const Held &h = held[static_cast<size_t>(slot)];
        if (offset % sample || pitch % sample) return false;
        const VkCommandBuffer commands = active->commands.buffer;
        const VkDescriptorSet output = active->outputs[index];
        write_output(output, buffer);
        const Plane p = plane(index);
        const uint32_t width = static_cast<uint32_t>(p.row_bytes / sample), height = static_cast<uint32_t>(p.rows);
        const bool wide = offset % 16 == 0 && pitch % 16 == 0;  // Use 16-byte vector stores when rows are 16-byte aligned.
        const uint32_t constants[9] = {static_cast<uint32_t>(index == 0 ? h.x : h.x / 2),
                                       static_cast<uint32_t>(index == 0 ? h.y : h.y / 2),
                                       width, height,
                                       static_cast<uint32_t>(offset / sample), static_cast<uint32_t>(pitch / sample),
                                       static_cast<uint32_t>(params.shift), static_cast<uint32_t>(index),
                                       wide ? 1u : 0u};
        const uint32_t across = wide ? (width + static_cast<uint32_t>(16 / sample) - 1) / static_cast<uint32_t>(16 / sample)
                                     : width;  // Dispatch width in shader threads.
        const VkDescriptorSet sets_[2] = {sources[static_cast<size_t>(h.source)].set, output};
        g.vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE, g.direct_pipelines[sample == 2 ? 1 : 0]);
        g.vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_COMPUTE, g.direct_layout, 0, 2, sets_, 0, nullptr);
        g.vkCmdPushConstants(commands, g.direct_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof constants, constants);
        g.vkCmdDispatch(commands, (across + 15) / 16, (height + 15) / 16, 1);
        return true;
    }

    // Copies all non-null planes of held `slot` on the compute queue. If `signal` is non-null, submits
    // asynchronously via `ring` and writes the signalled timeline value to `*signal`; otherwise waits synchronously.
    bool direct_copy(int slot, const VkBuffer *buffers, const VkDeviceSize *offsets, const VkDeviceSize *pitches,
                     uint64_t *signal = nullptr) {
        active = signal ? &ring[next_ring++ % kRing] : &direct;
        Commands &c = active->commands;
        if (c.broken) {
            error = "copying a picture on the GPU failed";
            return false;
        }
        const Source &source = sources[static_cast<size_t>(held[static_cast<size_t>(slot)].source)];
        c.begin();  // Waits for any previous submission on this ring batch.
        if (c.broken) {  // Previous batch never finished; GPU may still own the command buffer.
            error = "copying a picture on the GPU failed";
            return false;
        }
        source_barrier(source, true);
        for (int i = 0; i < (params.luma_only ? 1 : 3); ++i) {
            if (!buffers[i]) continue;
            if (!direct_plane(slot, i, buffers[i], offsets[i], pitches[i])) {
                error = "a plane's destination cannot be written by the hand-over's shader";
                source_barrier(source, false);
                c.run();
                return false;
            }
        }
        source_barrier(source, false);
        if (signal) {
            if (!c.submit(signal)) {
                error = "copying a picture on the GPU failed";
                return false;
            }
            held[static_cast<size_t>(slot)].copied = *signal;
            return true;
        }
        if (!c.run()) {
            error = "copying a picture on the GPU failed";
            return false;
        }
        return true;
    }

    // Copies all planes of held `slot` tightly packed (`frame_bytes`) into `staging`.
    bool held_to_staging(int slot) {
        if (!ensure_staging()) {
            error = "making the hand-over's staging buffer failed";
            return false;
        }
        VkBuffer buffers[3] = {staging.buffer.get(), staging.buffer.get(), staging.buffer.get()};
        VkDeviceSize offsets[3], pitches[3];
        for (int i = 0; i < 3; ++i) {
            offsets[i] = plane(i).offset;
            pitches[i] = plane(i).row_bytes;
        }
        return direct_copy(slot, buffers, offsets, pitches);
    }

    // Copies rows of `plane` of `slot` to `buffer` at `offset`, `pitch` bytes apart.
    void copy_rows(Commands &c, int slot, const Plane &p, VkBuffer buffer, VkDeviceSize offset, VkDeviceSize pitch) {
        if (pitch == p.row_bytes) {
            VkBufferCopy whole{p.offset, offset, p.row_bytes * p.rows};
            g_device.vkCmdCopyBuffer(c.buffer, slots[slot].buffer.get(), buffer, 1, &whole);
            return;
        }
        std::vector<VkBufferCopy> rows(p.rows);
        for (size_t r = 0; r < p.rows; ++r) rows[r] = {p.offset + r * p.row_bytes, offset + r * pitch, p.row_bytes};
        g_device.vkCmdCopyBuffer(c.buffer, slots[slot].buffer.get(), buffer, static_cast<uint32_t>(rows.size()),
                                 rows.data());
    }

    bool ensure_staging() {
        return staging.buffer || make_buffer(staging, frame_bytes(params), true);
    }

    // Copies `slot`'s luma plane into imported Vulkan memory at `address` with row stride `pitch`.
    bool copy_luma(int slot, unsigned long long address, long long pitch, uint64_t *signal = nullptr) {
        const Plane p = plane(0);
        VkBuffer buffer;
        VkDeviceSize offset;
        if (pitch < static_cast<long long>(p.row_bytes)
            || !find_import(address, static_cast<unsigned long long>(pitch) * (p.rows - 1) + p.row_bytes, buffer, offset)) {
            error = "the luma's destination is not memory the decoder imported";
            return false;
        }
        std::lock_guard<std::mutex> lock(copy_lock);
        if (holds(slot)) {  // Copy directly from the held decoder texture.
            const VkBuffer buffers[3] = {buffer, VK_NULL_HANDLE, VK_NULL_HANDLE};
            const VkDeviceSize offsets[3] = {offset, 0, 0}, pitches[3] = {static_cast<VkDeviceSize>(pitch), 0, 0};
            return direct_copy(slot, buffers, offsets, pitches, signal && can_signal() ? signal : nullptr);
        }
        if (signal) *signal = 0;  // Fallback path runs synchronously.
        if (!slot_buffer_ready(slot)) return false;
        if (copying.broken) {
            error = "copying a picture on the GPU failed";
            return false;
        }
        copying.begin();
        copy_rows(copying, slot, p, buffer, offset, static_cast<VkDeviceSize>(pitch));
        if (!copying.run()) {
            error = "copying a picture on the GPU failed";
            return false;
        }
        return true;
    }

    // Copies `slot`'s non-zero planes into imported Vulkan memory (`nvf_import_vulkan`) with row strides `pitches`.
    bool copy_planes(int slot, const unsigned long long *addresses, const long long *pitches,
                     uint64_t *signal = nullptr) {
        std::lock_guard<std::mutex> lock(copy_lock);
        VkBuffer buffers[3] = {};
        VkDeviceSize offsets[3] = {}, steps[3] = {};
        for (int i = 0; i < (params.luma_only ? 1 : 3); ++i) {
            if (!addresses[i]) continue;
            const Plane p = plane(i);
            if (pitches[i] < static_cast<long long>(p.row_bytes)
                || !find_import(addresses[i], static_cast<unsigned long long>(pitches[i]) * (p.rows - 1) + p.row_bytes,
                                buffers[i], offsets[i])) {
                error = "a plane's destination is not memory the decoder imported";
                return false;
            }
            steps[i] = static_cast<VkDeviceSize>(pitches[i]);
        }
        if (holds(slot))  // Copy directly from the held decoder texture.
            return direct_copy(slot, buffers, offsets, steps, signal && can_signal() ? signal : nullptr);
        if (signal) *signal = 0;  // Fallback path runs synchronously.
        if (!slot_buffer_ready(slot)) return false;
        if (copying.broken) {
            error = "copying a picture on the GPU failed";
            return false;
        }
        copying.begin();
        for (int i = 0; i < (params.luma_only ? 1 : 3); ++i) {
            if (buffers[i]) copy_rows(copying, slot, plane(i), buffers[i], offsets[i], steps[i]);
        }
        if (!copying.run()) {
            error = "copying a picture on the GPU failed";
            return false;
        }
        return true;
    }

    // Downloads `slot`'s non-null planes to host memory: directly by GPU when pinned, or via staging + memcpy otherwise.
    bool download_planes(int slot, void *const *planes, const long long *pitches) {
        std::lock_guard<std::mutex> lock(copy_lock);
        if (holds(slot)) {  // Copy straight from the held texture into pinned memory or staging.
            VkBuffer buffers[3] = {};
            VkDeviceSize offsets[3] = {}, steps[3] = {};
            bool staged[3] = {};
            for (int i = 0; i < (params.luma_only ? 1 : 3); ++i) {
                if (!planes[i]) continue;
                const Plane p = plane(i);
                if (pitches[i] < static_cast<long long>(p.row_bytes)) {
                    error = "a plane's rows are shorter than the picture's";
                    return false;
                }
                const size_t span = static_cast<size_t>(pitches[i]) * (p.rows - 1) + p.row_bytes;
                VkBuffer buffer;
                VkDeviceSize offset;
                if (find_pin(planes[i], span, buffer, offset) && offset % sample == 0 && pitches[i] % sample == 0) {
                    buffers[i] = buffer;
                    offsets[i] = offset;
                    steps[i] = static_cast<VkDeviceSize>(pitches[i]);
                } else {
                    if (!ensure_staging()) {
                        error = "making the hand-over's staging buffer failed";
                        return false;
                    }
                    buffers[i] = staging.buffer.get();
                    offsets[i] = p.offset;
                    steps[i] = p.row_bytes;
                    staged[i] = true;
                }
            }
            if (!direct_copy(slot, buffers, offsets, steps)) return false;
            for (int i = 0; i < 3; ++i) {
                if (!staged[i]) continue;
                const Plane p = plane(i);
                const uint8_t *from = static_cast<const uint8_t *>(staging.mapped) + p.offset;
                uint8_t *to = static_cast<uint8_t *>(planes[i]);
                for (size_t r = 0; r < p.rows; ++r)
                    memcpy(to + r * static_cast<size_t>(pitches[i]), from + r * p.row_bytes, p.row_bytes);
            }
            return true;
        }
        if (!slot_buffer_ready(slot)) return false;
        if (copying.broken) {
            error = "copying a picture from the GPU failed";
            return false;
        }
        copying.begin();
        bool staged[3] = {};
        for (int i = 0; i < (params.luma_only ? 1 : 3); ++i) {
            if (!planes[i]) continue;
            const Plane p = plane(i);
            const size_t span = static_cast<size_t>(pitches[i]) * (p.rows - 1) + p.row_bytes;
            VkBuffer buffer;
            VkDeviceSize offset;
            if (pitches[i] < static_cast<long long>(p.row_bytes)) {
                error = "a plane's rows are shorter than the picture's";
                return false;
            }
            if (find_pin(planes[i], span, buffer, offset)) {
                copy_rows(copying, slot, p, buffer, offset, static_cast<VkDeviceSize>(pitches[i]));
            } else {
                if (!ensure_staging()) {
                    error = "making the hand-over's staging buffer failed";
                    return false;
                }
                VkBufferCopy whole{p.offset, p.offset, p.row_bytes * p.rows};
                g_device.vkCmdCopyBuffer(copying.buffer, slots[slot].buffer.get(), staging.buffer.get(), 1, &whole);
                staged[i] = true;
            }
        }
        if (!copying.run()) {
            error = "copying a picture from the GPU failed";
            return false;
        }
        for (int i = 0; i < 3; ++i) {
            if (!staged[i]) continue;
            const Plane p = plane(i);
            const uint8_t *from = static_cast<const uint8_t *>(staging.mapped) + p.offset;
            uint8_t *to = static_cast<uint8_t *>(planes[i]);
            for (size_t r = 0; r < p.rows; ++r)
                memcpy(to + r * static_cast<size_t>(pitches[i]), from + r * p.row_bytes, p.row_bytes);
        }
        return true;
    }

    // Downloads `slot`'s tightly packed planes (`frame_bytes`) into `host`.
    bool download(int slot, void *host) {
        std::lock_guard<std::mutex> lock(copy_lock);
        if (holds(slot)) {  // Copy straight from the held texture.
            if (!held_to_staging(slot)) return false;
            memcpy(host, staging.mapped, frame_bytes(params));
            return true;
        }
        if (!slot_buffer_ready(slot)) return false;
        if (!ensure_staging() || copying.broken) {
            error = copying.broken ? "copying a picture from the GPU failed" : "making the hand-over's staging buffer failed";
            return false;
        }
        copying.begin();
        VkBufferCopy whole{0, 0, frame_bytes(params)};
        g_device.vkCmdCopyBuffer(copying.buffer, slots[slot].buffer.get(), staging.buffer.get(), 1, &whole);
        if (!copying.run()) {
            error = "copying a picture from the GPU failed";
            return false;
        }
        memcpy(host, staging.mapped, frame_bytes(params));
        return true;
    }
};

}  // namespace handover

#pragma GCC diagnostic pop
