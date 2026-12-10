// AMD's picture hand-over (Params.handover), a decoder's part of it: the counterpart of
// nvdec_frames' pictures that never leave the GPU, for the GPU metrics'
// Vulkan VMAF (vmaf_vulkan.dll) and libvmaf's CPU features.
//
// AMF decodes on Direct3D 11 as without it. Where Vulkan can import AMF's
// own textures (which Direct3D 11 shares), a slot holds its picture's texture
// and every copy out of it reads the texture where it is (Slots::hold,
// direct_copy, amf_direct.slang). On a Radeon 780M that decoded a 4K pair at
// 113 pictures a second instead of 99 (AMF's own speed), and scored VMAF v1
// at 75 frames a second instead of 60, every frame's score the same. Windows'
// decoder (mf_frames.cpp) holds all its pictures so.
//
// Otherwise each picture's crop is copied by Direct3D 11 into a texture
// shared with the process's Vulkan device (vulkan_device.h), and by Vulkan
// out of it into a slot buffer (the luma, then the chroma through a scratch
// buffer and amf_handover.slang, planar as nvdec_frames' pool holds it).
//
// Either way the GPU copies a picture into the buffers Vulkan VMAF exports
// (nvf_import_vulkan: an opaque Win32 handle from the same GPU and driver)
// and into libvmaf's pictures in system memory, made known to the GPU
// (nvf_pin, VK_EXT_external_memory_host): nvf_copy_luma, nvf_download_planes.
// The CPU copies nothing; a destination that is not pinned is reached through
// a host-visible buffer and one memcpy (nvf_download, and
// nvf_download_planes' fallback).
//
// Where pictures are copied into slot buffers, the decoding thread waits for
// both copies of each. On a Radeon 780M, which shares its memory with the
// CPU, that scored VMAF v1 (whose pace is libvmaf's CPU features') 4-11%
// faster than through system memory with 9-31% less CPU time, a 4K or a
// 1080p pair. Not waiting (Vulkan
// waiting for Direct3D 11's fence on the GPU, the copies in the queue's
// order; or only while the caller waited for pictures) let a 4K pair decode
// at 89 pictures a second instead of 62, but VMAF v1 then took up to 20%
// more CPU time and was no faster. VMAF v0.6.1, which the GPU scores alone,
// was 3-9% slower than through system memory either way there: the copies
// are the GPU's work, which the system memory way leaves to the CPU.
//
// Don't use AMF's own decoder on Vulkan, though it would need no Direct3D 11
// copy. On a Radeon 780M (driver 32.0.31041.1004) it decodes HEVC's last
// B-pictures before a closed GOP's IDR wrong (a UHD Blu-ray's, and x265's
// with keyint=12:no-open-gop=1). It does so on a Vulkan device AMF makes
// itself too, the pictures it reads back itself included. Its Direct3D 11
// decoder, and FFmpeg's Vulkan and D3D11VA decoding on the same driver, are
// right.

#pragma once

#include <array>
#include <atomic>
#include <utility>

#include "amd/shared_memory.h"
#include "amd/vulkan_objects.h"
#include "gpu_frames.h"

// Vulkan's structures are made as {sType}, the rest zero.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"

namespace handover {

// A plane of a slot's picture: where it starts in the slot, and its size.
struct Plane {
    VkDeviceSize offset;
    size_t row_bytes, rows;
};

// One of the decoder's own pictures (a texture of its pool, shared by
// Direct3D 11 as a KMT handle), imported by Vulkan, with views of its two planes.
struct Source {
    HANDLE handle = nullptr;  // its KMT handle: which texture it is
    uint32_t width = 0, height = 0;
    Image texture;
    VkDescriptorSet set = VK_NULL_HANDLE;  // the views', of Slots::direct_descriptors
};

// The commands that copy a held picture (Slots::direct_copy), with a
// descriptor set for each plane's destination, written anew for every copy.
// Don't keep a set for a buffer: imports and pins come and go while the
// decoder lives, and Vulkan may give a new buffer a destroyed one's handle.
struct DirectBatch {
    Commands commands;
    VkDescriptorSet outputs[3] = {};  // Y, U, V; of Slots::direct_descriptors
};

// One decoder's slots and commands. Before they are destroyed, the copies still under way are waited for
// (finish_copies), and the textures they read are still there.
struct Slots {
    Params params{};
    size_t sample = 1;
    std::string error;
    std::mutex copy_lock;  // the copies out of the slots: one caller at a time

    // What follows is destroyed last to first: the commands, which use
    // everything else, then the pictures and buffers, each with the
    // descriptor sets that name it.

    // The pictures not held (amf_frames.cpp's copies): the two textures
    // Direct3D 11 copies them into, so that it copies a picture into one
    // while the other's goes on into its slot; the slots' buffers, planar
    // (frame_bytes each); and the crop's U and V, interleaved, on their way
    // into a slot. The decoding thread's.
    OwnedDescriptorPool descriptors;
    std::vector<VkDescriptorSet> sets;  // per slot: the slot and `chroma`
    Image pictures[2];
    Buffer staging;  // host-visible, for destinations that are not pinned (made when first needed)
    Buffer chroma;
    std::vector<Buffer> slots;

    // Straight from AMF's pictures (Params.handover where Vulkan imports
    // them): a slot holds its picture's texture (held[slot]), and each copy
    // out of it reads the texture itself (direct_plane, amf_direct.slang) --
    // into Vulkan VMAF's memory, pinned memory or the staging buffer at once.
    // AMF's surface stays the slot's until the slot is given back.
    struct Held {
        int source = -1;  // in `sources`; -1: the slot buffer holds the picture (as without)
        int x = 0, y = 0;  // the crop's first luma sample in the texture
        uint64_t copied = 0;  // the timeline's value once its last copy not waited for is done (0: none)
    };
    std::vector<Held> held;  // per slot
    static constexpr uint32_t kMaxSources = 64;
    // The sets of `sources` and of the DirectBatches. Only the decoding thread
    // makes sets in it (can_hold, source_of): Vulkan requires a pool's
    // allocations to be made one at a time.
    OwnedDescriptorPool direct_descriptors;
    // Added to by the decoding thread (source_of) while the copies read the
    // ones before (direct_copy), so they stay in place, never moved. Don't
    // use a vector: growing moves them under a copy reading one, which then
    // reads freed memory.
    std::array<Source, kMaxSources> sources{};
    std::atomic<size_t> source_count{0};

    // The copies not waited for (Device::timeline), taken in turn; `active`:
    // the batch direct_plane records into.
    static constexpr int kRing = 8;
    DirectBatch ring[kRing];
    int next_ring = 0;
    DirectBatch direct;  // the copies waited for (on the queue that computes; one caller at a time: `copy_lock`)
    DirectBatch *active = &direct;
    Commands copying;  // nvf_copy_luma / nvf_download*'s (one caller at a time: `copy_lock`)
    Commands converting[2];  // a picture of `pictures` on into its slot (the decoding thread's)

    // The decoder's and Direct3D 11's pictures, as Vulkan names their format.
    VkFormat picture_format() const {
        return sample == 2 ? VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16 : VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
    }

    Plane plane(int index) const {
        const size_t w = static_cast<size_t>(params.crop_w), h = static_cast<size_t>(params.crop_h);
        const size_t cw = (w + 1) / 2, ch = (h + 1) / 2;
        if (index == 0) return {0, w * sample, h};
        return {static_cast<VkDeviceSize>(w * h * sample + (index - 1) * cw * ch * sample), cw * sample, ch};
    }

    // Direct3D 11's shared texture `texture` (an NT handle), of the crop's
    // size, as pictures[index]; in the general layout from then on.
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
        // Into the general layout once, before Direct3D 11 writes into it.
        c.begin();
        image_barrier(index, VK_IMAGE_LAYOUT_UNDEFINED, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED);
        if (!c.run()) return false;
        why.clear();
        return true;
    }

    // pictures[index] from `layout` and the queue family `from` to the general
    // layout on `to`: Direct3D 11 writes it as the external queue family.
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

    // The slots and commands. `textures`: the two shared textures of the crop
    // that Direct3D 11 copies a picture not held into (amf_frames.cpp's),
    // imported here, with a buffer for each slot such a picture goes on into.
    // When null, every picture is held (mf_frames.cpp's) and there are no slot
    // buffers, which saves 6 x 25 MB of GPU memory a decoder at 4K: a held
    // picture is copied from its texture straight where it goes (direct_copy).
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

    // The picture Direct3D 11 has copied into pictures[index] (and finished
    // copying) into `slot`, once it is there.
    bool convert(int slot, int index) {
        Device &g = g_device;
        const VkImage picture = pictures[index].image.get();
        Commands &c = converting[index];
        c.begin();
        if (c.broken) return false;
        image_barrier(index, VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_EXTERNAL, g.family);  // from Direct3D 11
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
        if (first < end) {  // the 10-bit samples shifted, the chroma made planar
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
        image_barrier(index, VK_IMAGE_LAYOUT_GENERAL, g.family, VK_QUEUE_FAMILY_EXTERNAL);  // back to Direct3D 11
        return c.run();
    }

    // Whether AMF's pictures can be read where they are (the device made
    // amf_direct.slang's pipelines); making what that takes the first time.
    bool can_hold() {
        Device &g = g_device;
        if (!g.direct_pipelines[0] || !g.direct_pipelines[1]) return false;
        if (direct_descriptors) return true;
        held.assign(slots.size(), Held{});
        if (!direct.commands.make()) return false;
        for (DirectBatch &batch : ring)
            if (!batch.commands.make()) return false;
        constexpr uint32_t outputs = 3 * (kRing + 1);  // every batch's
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

    // The decoder's texture `handle` (KMT), `width` x `height`, as one of
    // `sources`: its index (imported the first time), or -1 and why not.
    int source_of(HANDLE handle, uint32_t width, uint32_t height, std::string &why) {
        const size_t count = source_count.load(std::memory_order_relaxed);  // (this thread's own)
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
                            picture_format(), VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT,  // its planes viewed as UINT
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

    // `slot` holds the decoder's picture in sources[source], the crop's first luma
    // sample at (x, y) (the decoding thread, before the slot is queued).
    void hold(int slot, int source, int x, int y) { held[static_cast<size_t>(slot)] = {source, x, y}; }

    // The slot's picture is in its buffer again (the slot given back).
    void unhold(int slot) {
        if (static_cast<size_t>(slot) < held.size()) held[static_cast<size_t>(slot)] = Held{};
    }

    // The timeline's value once the slot's last copy not waited for is done (0: none).
    uint64_t copy_pending(int slot) const {
        return static_cast<size_t>(slot) < held.size() ? held[static_cast<size_t>(slot)].copied : 0;
    }

    // Whether copies need not be waited for: the device has a timeline semaphore.
    bool can_signal() const { return g_device.timeline != VK_NULL_HANDLE && direct_descriptors; }

    // Every copy not waited for, done.
    void finish_copies() {
        std::lock_guard<std::mutex> lock(copy_lock);
        for (DirectBatch &batch : ring) batch.commands.finish();
    }

    // Whether a picture not held is in its slot buffer, which a decoder that
    // holds every picture (make without textures) has none of; else why not.
    bool slot_buffer_ready(int slot) {
        if (static_cast<size_t>(slot) < slots.size() && slots[static_cast<size_t>(slot)].buffer) return true;
        error = "the picture is neither held nor in a slot buffer";
        return false;
    }

    bool holds(int slot) const {
        return static_cast<size_t>(slot) < held.size() && held[static_cast<size_t>(slot)].source >= 0;
    }

    // `buffer` as amf_direct.slang's output, in the descriptor set `set`.
    static void write_output(VkDescriptorSet set, VkBuffer buffer) {
        VkDescriptorBufferInfo info{buffer, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet writes[2] = {};
        for (uint32_t b = 0; b < 2; ++b) {  // as samples, and as 16 bytes at a time
            writes[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[b].dstSet = set;
            writes[b].dstBinding = b;
            writes[b].descriptorCount = 1;
            writes[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[b].pBufferInfo = &info;
        }
        g_device.vkUpdateDescriptorSets(g_device.device, 2, writes, 0, nullptr);
    }

    // The held picture's texture taken from Direct3D 11 (the external queue
    // family) before `active`'s reads, or given back after them.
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

    // Plane `index` (0 Y, 1 U, 2 V) of the held picture of `slot` into
    // `buffer` at `offset` bytes, rows `pitch` bytes apart, recorded into
    // `active` (begun, the texture acquired), whose last batch is done, so that
    // its set may be written. False if the shader cannot write there.
    bool direct_plane(int slot, int index, VkBuffer buffer, VkDeviceSize offset, VkDeviceSize pitch) {
        Device &g = g_device;
        const Held &h = held[static_cast<size_t>(slot)];
        if (offset % sample || pitch % sample) return false;
        const VkCommandBuffer commands = active->commands.buffer;
        const VkDescriptorSet output = active->outputs[index];
        write_output(output, buffer);
        const Plane p = plane(index);
        const uint32_t width = static_cast<uint32_t>(p.row_bytes / sample), height = static_cast<uint32_t>(p.rows);
        const bool wide = offset % 16 == 0 && pitch % 16 == 0;  // rows starting on 16 bytes: written 16 bytes at a time
        const uint32_t constants[9] = {static_cast<uint32_t>(index == 0 ? h.x : h.x / 2),
                                       static_cast<uint32_t>(index == 0 ? h.y : h.y / 2),
                                       width, height,
                                       static_cast<uint32_t>(offset / sample), static_cast<uint32_t>(pitch / sample),
                                       static_cast<uint32_t>(params.shift), static_cast<uint32_t>(index),
                                       wide ? 1u : 0u};
        const uint32_t across = wide ? (width + static_cast<uint32_t>(16 / sample) - 1) / static_cast<uint32_t>(16 / sample)
                                     : width;  // threads across a row
        const VkDescriptorSet sets_[2] = {sources[static_cast<size_t>(h.source)].set, output};
        g.vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE, g.direct_pipelines[sample == 2 ? 1 : 0]);
        g.vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_COMPUTE, g.direct_layout, 0, 2, sets_, 0, nullptr);
        g.vkCmdPushConstants(commands, g.direct_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof constants, constants);
        g.vkCmdDispatch(commands, (across + 15) / 16, (height + 15) / 16, 1);
        return true;
    }

    // The held picture of `slot`, each plane into its (buffer, offset, pitch)
    // (a null buffer: not that plane), on the queue that computes: waited
    // for, or (`signal`) not, the timeline's value once it is done given back.
    bool direct_copy(int slot, const VkBuffer *buffers, const VkDeviceSize *offsets, const VkDeviceSize *pitches,
                     uint64_t *signal = nullptr) {
        active = signal ? &ring[next_ring++ % kRing] : &direct;
        Commands &c = active->commands;
        if (c.broken) {
            error = "copying a picture on the GPU failed";
            return false;
        }
        const Source &source = sources[static_cast<size_t>(held[static_cast<size_t>(slot)].source)];
        c.begin();  // (a batch of the ring: once its last one is done)
        if (c.broken) {  // it never was: the GPU may still own the buffer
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

    // A held picture's planes into the staging buffer, packed (frame_bytes),
    // straight from its texture.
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

    // The slot's luma into imported memory at `address`, rows `pitch` apart.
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
        if (holds(slot)) {  // straight from AMF's picture
            const VkBuffer buffers[3] = {buffer, VK_NULL_HANDLE, VK_NULL_HANDLE};
            const VkDeviceSize offsets[3] = {offset, 0, 0}, pitches[3] = {static_cast<VkDeviceSize>(pitch), 0, 0};
            return direct_copy(slot, buffers, offsets, pitches, signal && can_signal() ? signal : nullptr);
        }
        if (signal) *signal = 0;  // (waited for)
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

    // The slot's planes each into imported memory (nvf_import_vulkan) at its
    // own address (0: not that plane), rows `pitches` apart, on the copy queue.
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
        if (holds(slot))  // straight from AMF's picture
            return direct_copy(slot, buffers, offsets, steps, signal && can_signal() ? signal : nullptr);
        if (signal) *signal = 0;  // (waited for)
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

    // The slot's planes each to its own address (null: not that plane), rows
    // `pitches` apart: by the GPU where the memory is pinned, else through
    // the staging buffer and memcpy.
    bool download_planes(int slot, void *const *planes, const long long *pitches) {
        std::lock_guard<std::mutex> lock(copy_lock);
        if (holds(slot)) {  // straight from its texture: into pinned memory, else the staging buffer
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

    // The slot's picture, planes packed (frame_bytes), into `host`.
    bool download(int slot, void *host) {
        std::lock_guard<std::mutex> lock(copy_lock);
        if (holds(slot)) {  // straight from its texture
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
