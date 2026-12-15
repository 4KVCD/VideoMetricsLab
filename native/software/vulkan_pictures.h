// The pictures FFmpeg's Vulkan decoder of ProRes 422 makes on the GPU (Engine::vulkan), and how they leave it: copied
// on the GPU into Vulkan VMAF's memory or into system memory made known to the GPU, or read back for the CPU.
//
// FFmpeg makes the Vulkan device, and this library's hand-over (handover::g_device, native/amd, which AMD's two decoder
// libraries use with a device of their own) works on that same one: the imports, the pins and the timeline semaphore
// are the code AMD's decoders have. Windows only: a Mac decodes ProRes with VideoToolbox.
//
// A picture is three images, one a plane, of 16-bit samples with the 10 bits at the bottom, as the metrics read them:
// a copy to a buffer is all it needs, no shader.
//
// Included by software_frames.cpp only, as the other headers of this folder.

#pragma once

#include "amd/shared_memory.h"
#include "amd/vulkan_objects.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "gpu_frames.h"
#include "software/ffmpeg_headers.h"
#include "software/libraries.h"
#include "software/planar_pictures.h"

extern "C" {
#include "libavutil/hwcontext_vulkan.h"
}

// Vulkan's structures are made as {sType}, the rest zero; and the queue lock is FFmpeg's still, though deprecated for
// a Vulkan extension that few drivers have.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"

namespace {

// FFmpeg's Vulkan device, one for the process: made on first use on the GPU asked for, never freed, as the hand-over's
// own is not (amd/vulkan_device.h). `queue_index`: which of its family's queues the copies go to.
struct FfmpegVulkan {
    std::mutex mutex;  // making it
    bool tried = false;
    int index = -1;       // Vulkan's number for the GPU
    std::string refusal;  // why there is none
    AVBufferRef *device = nullptr;
    uint32_t queue_index = 0;

    AVHWDeviceContext *context() const { return reinterpret_cast<AVHWDeviceContext *>(device->data); }
    AVVulkanDeviceContext *vulkan() const { return static_cast<AVVulkanDeviceContext *>(context()->hwctx); }
};
FfmpegVulkan g_ffmpeg_vulkan;

bool device_has(const AVVulkanDeviceContext &device, const char *extension) {
    return std::any_of(device.enabled_dev_extensions,
                       device.enabled_dev_extensions + device.nb_enabled_dev_extensions,
                       [extension](const char *enabled) { return strcmp(enabled, extension) == 0; });
}

// The queue family the copies go to: a transfer-only one (the GPU's copy engine, which works beside the decoding and
// the metrics) where FFmpeg made one, its pictures belong to every family, and it copies any rectangle; else the first
// that computes. -1 where there is neither.
int copy_family(const handover::Device &g, const AVVulkanDeviceContext &device) {
    uint32_t count = 0;
    g.vkGetPhysicalDeviceQueueFamilyProperties(g.physical, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    g.vkGetPhysicalDeviceQueueFamilyProperties(g.physical, &count, families.data());
    int computes = -1;
    for (int i = 0; i < device.nb_qf; i++) {
        const VkQueueFamilyProperties &family = families[static_cast<size_t>(device.qf[i].idx)];
        const bool draws_or_computes = family.queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT);
        const VkExtent3D step = family.minImageTransferGranularity;
        if ((family.queueFlags & VK_QUEUE_TRANSFER_BIT) && !draws_or_computes && step.width == 1 && step.height == 1) {
            return device.qf[i].idx;
        }
        if (computes < 0 && (family.queueFlags & VK_QUEUE_COMPUTE_BIT)) computes = device.qf[i].idx;
    }
    return computes;
}

// Puts FFmpeg's device in the place of the hand-over's own (handover::shared makes that one for AMD's decoders). False
// (why) where it lacks what the hand-over needs.
bool hand_over_on(FfmpegVulkan &ffmpeg, std::string &why) {
    const AVVulkanDeviceContext &device = *ffmpeg.vulkan();
    for (const char *needed : {VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME}) {
        if (!device_has(device, needed)) {
            why = std::string("the GPU's Vulkan driver has no ") + needed;
            return false;
        }
    }
    handover::Device &g = handover::g_device;
    std::lock_guard<std::mutex> lock(g.mutex);
    g.tried = true;
    g.getInstanceProc = device.get_proc_addr;
    g.instance = device.inst;
    g.physical = device.phys_dev;
#define X(name) g.name = reinterpret_cast<PFN_##name>(g.getInstanceProc(g.instance, #name));
    HANDOVER_INSTANCE_FUNCTIONS(X)
#undef X
#define X(name) g.name = reinterpret_cast<PFN_##name>(g.vkGetDeviceProcAddr(device.act_dev, #name));
    HANDOVER_DEVICE_FUNCTIONS(X)
#undef X
    g.vkGetPhysicalDeviceMemoryProperties(g.physical, &g.memory);
    VkPhysicalDeviceExternalMemoryHostPropertiesEXT host{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT};
    VkPhysicalDeviceIDProperties ids{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
    ids.pNext = &host;
    VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    properties.pNext = &ids;
    g.vkGetPhysicalDeviceProperties2(g.physical, &properties);
    if (host.minImportedHostPointerAlignment) g.host_alignment = host.minImportedHostPointerAlignment;
    memcpy(g.device_uuid, ids.deviceUUID, VK_UUID_SIZE);
    memcpy(g.driver_uuid, ids.driverUUID, VK_UUID_SIZE);

    const int family = copy_family(g, device);
    const auto get_queue = reinterpret_cast<PFN_vkGetDeviceQueue2>(
        g.vkGetDeviceProcAddr(device.act_dev, "vkGetDeviceQueue2"));
    if (family < 0 || !get_queue) {
        why = "the GPU's Vulkan has no queue for the copies";
        return false;
    }
    g.family = g.copy_family = static_cast<uint32_t>(family);
    for (int i = 0; i < device.nb_qf; i++) {
        if (device.qf[i].idx != family) continue;
        ffmpeg.queue_index = static_cast<uint32_t>(device.qf[i].num - 1);  // the last: FFmpeg starts with the first
        g.copy_compute = (device.qf[i].flags & VK_QUEUE_COMPUTE_BIT) != 0;
        break;
    }
    VkDeviceQueueInfo2 queue{VK_STRUCTURE_TYPE_DEVICE_QUEUE_INFO_2};
    queue.flags = device.queue_flags;
    queue.queueFamilyIndex = g.copy_family;
    queue.queueIndex = ffmpeg.queue_index;
    get_queue(device.act_dev, &queue, &g.copy_queue);
    g.queue = g.copy_queue;
    g.device = device.act_dev;
    // (without it every copy is waited for)
    if (device_has(device, VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME)) handover::make_timeline(g);
    g.ready = true;
    return true;
}

// The process's Vulkan device of FFmpeg's, made on Vulkan's GPU number `index`. Null (why) where there is none, or it
// is on another GPU.
AVBufferRef *ffmpeg_vulkan(int index, std::string &why) {
    FfmpegVulkan &ffmpeg = g_ffmpeg_vulkan;
    std::lock_guard<std::mutex> lock(ffmpeg.mutex);
    if (!ffmpeg.tried) {
        ffmpeg.tried = true;
        ffmpeg.index = index;
        char number[16];
        snprintf(number, sizeof number, "%d", index);
        const int made = g_av.av_hwdevice_ctx_create(&ffmpeg.device, AV_HWDEVICE_TYPE_VULKAN, number, nullptr, 0);
        if (made < 0) {
            ffmpeg.refusal = "FFmpeg could not start Vulkan: " + av_error(made);
        } else if (!hand_over_on(ffmpeg, ffmpeg.refusal)) {
            g_av.av_buffer_unref(&ffmpeg.device);
        }
    }
    if (!ffmpeg.device) {
        why = ffmpeg.refusal;
    } else if (ffmpeg.index != index) {
        why = "FFmpeg's Vulkan is on another GPU in this process";
    } else {
        return ffmpeg.device;
    }
    return nullptr;
}

// The zeroed bytes kept after a packet for Vulkan's decoder, which reads packets where they are: the GPU maps their
// pages, and its shader does not check where the data ends. It reads 512 bytes ahead (prores-vulkan-prefetch.patch),
// where libavcodec's own padding has 64; and it takes a slice's plane sizes as the file gives them, which in a damaged
// one point up to 197 KB on. A read past the mapped pages is a GPU fault: on an RTX 5090 the device was lost at the
// first packet that ended within 448 bytes of its last page's end.
constexpr int VULKAN_PACKET_SPARE = 256 << 10;

// Where a plane's samples go: rows `pitch` bytes apart from `offset` on in `buffer` (none: the plane is not wanted).
struct PlaneTarget {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0, pitch = 0;
};
using PictureTargets = std::array<PlaneTarget, 3>;

// Which planes of a picture are wanted.
struct WantedPlanes {
    bool luma = true, chroma = true;
    bool has(int plane) const { return plane == 0 ? luma : chroma; }
};

// A decoder's way to its pictures' planes. The decoding thread reads planes ahead (a 4:2:2 picture's chroma, a scaled
// picture) while the app's threads copy and download others: each of the two has its own commands and buffer.
class VulkanPictures {
public:
    explicit VulkanPictures(const Params &params) : params_(params) {}

    // Nothing of the GPU's may write or read what is freed here.
    ~VulkanPictures() {
        for (handover::Commands &commands : copies_) commands.finish();
        ahead_.commands.finish();
        download_.commands.finish();
    }

    bool make() {
        bool made = ahead_.commands.make(true) && download_.commands.make(true);
        for (handover::Commands &commands : copies_) made = made && commands.make(true);
        return made;
    }

    // The picture's crop copied by the GPU into memory it knows. `signal`: not waited for where the GPU has a timeline
    // semaphore, the value it reaches once the copy is done put there (0: it was waited for).
    bool copy(AVFrame *picture, const PictureTargets &targets, uint64_t *signal = nullptr) {
        std::lock_guard<std::mutex> lock(copies_lock_);
        handover::Commands &commands = copies_[next_copy_++ % copies_.size()];
        if (signal) *signal = 0;
        const bool waits = !signal || !handover::g_device.timeline;
        return record(commands, picture, targets) && submit(commands, picture, targets, waits ? nullptr : signal) &&
               (!waits || commands.finish());
    }

    // The crop's luma, rows `pitch` bytes apart, into memory imported at `address` (nvf_import_vulkan).
    bool copy_luma(AVFrame *picture, unsigned long long address, long long pitch, uint64_t *signal) {
        PictureTargets targets;
        const VkDeviceSize row = row_bytes(0), step = static_cast<VkDeviceSize>(pitch);
        if (pitch < static_cast<long long>(row) ||
            !handover::find_import(address, step * (rows(0) - 1) + row, targets[0].buffer, targets[0].offset)) {
            return false;
        }
        targets[0].pitch = step;
        return copy(picture, targets, signal);
    }

    // The crop's wanted planes, packed, straight into system memory at `host` where the GPU knows it (nvf_pin). False
    // where it does not, or the copy failed.
    bool copy_to_pinned(AVFrame *picture, WantedPlanes wanted, uint8_t *host) {
        PictureTargets targets;
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceSize offset = 0;
        if (!handover::find_pin(host, static_cast<size_t>(pack(wanted, targets)), buffer, offset)) return false;
        for (PlaneTarget &target : targets) {
            if (target.pitch == 0) continue;
            target.buffer = buffer;
            target.offset += offset;
        }
        return copy(picture, targets);
    }

    // Gives `use` the crop's wanted planes in system memory (the others null). `ahead`: on the decoding thread. False
    // where the GPU could not copy them there.
    template <typename Use>
    bool read(AVFrame *picture, WantedPlanes wanted, bool ahead, const Use &use) {
        Readback &side = ahead ? ahead_ : download_;
        std::lock_guard<std::mutex> lock(side.lock);
        PictureTargets targets;
        const VkDeviceSize bytes = pack(wanted, targets);
        if (side.buffer.size < bytes && !handover::make_buffer(side.buffer, bytes, true)) return false;
        for (PlaneTarget &target : targets) {
            if (target.pitch != 0) target.buffer = side.buffer.buffer.get();
        }
        if (!record(side.commands, picture, targets) || !submit(side.commands, picture, targets, nullptr) ||
            !side.commands.finish()) {
            return false;
        }
        CroppedPicture crop{{}, {}, CHROMA_422, {2, 2, 2}, {}};
        for (int plane = 0; plane < 3; plane++) {
            if (!wanted.has(plane)) continue;
            crop.plane[plane] = static_cast<const uint8_t *>(side.buffer.mapped) + targets[plane].offset;
            crop.pitch[plane] = static_cast<ptrdiff_t>(targets[plane].pitch);
        }
        use(crop);
        return true;
    }

private:
    // System memory the GPU copies planes into for the CPU to read, made when first needed.
    struct Readback {
        std::mutex lock;
        handover::Buffer buffer;
        handover::Commands commands;
    };

    uint32_t columns(int plane) const {
        return static_cast<uint32_t>(plane ? (params_.crop_w + 1) / 2 : params_.crop_w);
    }
    uint32_t rows(int) const { return static_cast<uint32_t>(params_.crop_h); }  // 4:2:2: as many for the chroma
    VkDeviceSize row_bytes(int plane) const { return VkDeviceSize(columns(plane)) * 2; }

    // The wanted planes one after another, their rows packed, as a picture is handed back; the bytes they take.
    VkDeviceSize pack(WantedPlanes wanted, PictureTargets &targets) const {
        VkDeviceSize end = 0;
        for (int plane = 0; plane < 3; plane++) {
            if (!wanted.has(plane)) continue;
            targets[plane] = {VK_NULL_HANDLE, end, row_bytes(plane)};
            end += row_bytes(plane) * rows(plane);
        }
        return end;
    }

    static AVVkFrame *images_of(AVFrame *picture) { return reinterpret_cast<AVVkFrame *>(picture->data[0]); }

    // Records the copies of the crop's planes to their targets.
    bool record(handover::Commands &commands, AVFrame *picture, const PictureTargets &targets) {
        const handover::Device &g = handover::g_device;
        for (const PlaneTarget &target : targets) {
            // (a transfer-only queue copies to whole 4 bytes only)
            if (target.buffer && (target.pitch % 2 != 0 || target.offset % 4 != 0)) return false;
        }
        commands.begin();
        if (commands.broken) return false;
        const AVVkFrame *images = images_of(picture);
        for (int plane = 0; plane < 3; plane++) {
            const PlaneTarget &target = targets[plane];
            if (!target.buffer) continue;
            VkBufferImageCopy region{};
            region.bufferOffset = target.offset;
            region.bufferRowLength = static_cast<uint32_t>(target.pitch / 2);  // in samples
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.imageOffset = {plane ? params_.crop_x / 2 : params_.crop_x, params_.crop_y, 0};
            region.imageExtent = {columns(plane), rows(plane), 1};
            g.vkCmdCopyImageToBuffer(commands.buffer, images->img[plane], images->layout[plane], target.buffer, 1,
                                     &region);
        }
        return true;
    }

    // Ends the batch and submits it, after FFmpeg's work on the planes it copies (their semaphores) and before any
    // FFmpeg does on them next (signalled, as AVVkFrame asks: the picture may go back to FFmpeg's pool before the copy
    // is done). `signal`: the hand-over's timeline signalled too, its value put there.
    bool submit(handover::Commands &commands, AVFrame *picture, const PictureTargets &targets, uint64_t *signal) {
        handover::Device &g = handover::g_device;
        commands.barrier(commands.stages(), VK_PIPELINE_STAGE_HOST_BIT);
        g.vkEndCommandBuffer(commands.buffer);
        AVHWFramesContext *frames = reinterpret_cast<AVHWFramesContext *>(picture->hw_frames_ctx->data);
        const AVVulkanFramesContext *vulkan = static_cast<const AVVulkanFramesContext *>(frames->hwctx);
        AVVkFrame *images = images_of(picture);

        std::lock_guard<std::mutex> lock(g.mutex);  // (the timeline's values in the order of the submissions)
        vulkan->lock_frame(frames, images);
        VkSemaphore semaphores[4];
        uint64_t reached[3], signalled[4];
        const VkPipelineStageFlags stages[3] = {VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                VK_PIPELINE_STAGE_TRANSFER_BIT};
        uint32_t waits = 0;
        for (int plane = 0; plane < 3; plane++) {
            if (!targets[plane].buffer) continue;
            semaphores[waits] = images->sem[plane];
            reached[waits] = images->sem_value[plane];
            signalled[waits] = images->sem_value[plane] + 1;
            waits++;
        }
        uint32_t signals = waits;
        if (signal) {
            semaphores[signals] = g.timeline;
            signalled[signals] = g.timeline_value + 1;
            signals++;
        }
        VkTimelineSemaphoreSubmitInfo values{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
        values.waitSemaphoreValueCount = waits;
        values.pWaitSemaphoreValues = reached;
        values.signalSemaphoreValueCount = signals;
        values.pSignalSemaphoreValues = signalled;
        VkSubmitInfo submission{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submission.pNext = &values;
        submission.waitSemaphoreCount = waits;
        submission.pWaitSemaphores = semaphores;
        submission.pWaitDstStageMask = stages;
        submission.commandBufferCount = 1;
        submission.pCommandBuffers = &commands.buffer;
        submission.signalSemaphoreCount = signals;
        submission.pSignalSemaphores = semaphores;

        AVHWDeviceContext *device = g_ffmpeg_vulkan.context();
        const AVVulkanDeviceContext *queues = g_ffmpeg_vulkan.vulkan();
        queues->lock_queue(device, g.copy_family, g_ffmpeg_vulkan.queue_index);
        const VkResult result = g.vkQueueSubmit(g.copy_queue, 1, &submission, commands.fence.get());
        queues->unlock_queue(device, g.copy_family, g_ffmpeg_vulkan.queue_index);
        if (result == VK_SUCCESS) {
            for (int plane = 0; plane < 3; plane++) {
                if (targets[plane].buffer) images->sem_value[plane]++;
            }
            if (signal) *signal = ++g.timeline_value;
        }
        vulkan->unlock_frame(frames, images);
        commands.pending = result == VK_SUCCESS;
        commands.broken = result != VK_SUCCESS;
        return commands.pending;
    }

    const Params params_;
    Readback ahead_, download_;
    std::mutex copies_lock_;
    std::array<handover::Commands, 4> copies_;  // in turn, so that a copy not waited for holds up only the fourth after
    size_t next_copy_ = 0;
};

}  // namespace

#pragma GCC diagnostic pop
