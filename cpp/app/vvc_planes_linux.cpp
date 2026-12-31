#include "vvc_planes_linux.h"

#include <unistd.h>
#include "native_codec.h"
#include <vector>
#include "vulkan_playback_linux.h"

namespace vml::app {
namespace {

using Address = unsigned long long;

struct Slot {
    OwnedFrame owner;
    void* imported = nullptr;
    Address addresses[3]{};
    long long pitches[3]{};
};

struct ImageOwner {
    AVBufferRef* context = nullptr;
    AVVkFrame* picture = nullptr;
    ~ImageOwner() {
        if (picture) av_vk_frame_free(reinterpret_cast<AVHWFramesContext*>(context->data), picture);
        av_buffer_unref(&context);
    }
};

// The decoder opens the allocation as a storage buffer. Dedicated-only
// handles cannot alias three images, even if ordinary exports work.
bool can_share(const AVVulkanDeviceContext& vk, VkFormat format, VkImageUsageFlags usage) {
    constexpr auto fd = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    VkPhysicalDeviceExternalImageFormatInfo external{};
    external.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO;
    external.handleType = fd;
    VkPhysicalDeviceImageFormatInfo2 image{};
    image.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2;
    image.pNext = &external;
    image.format = format;
    image.type = VK_IMAGE_TYPE_2D;
    image.tiling = VK_IMAGE_TILING_LINEAR;
    image.usage = usage;
    image.flags = VK_IMAGE_CREATE_ALIAS_BIT;
    VkExternalImageFormatProperties handles{};
    handles.sType = VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES;
    VkImageFormatProperties2 result{};
    result.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2;
    result.pNext = &handles;
    if (vkGetPhysicalDeviceImageFormatProperties2(vk.phys_dev, &image, &result) != VK_SUCCESS) return false;
    const auto out = handles.externalMemoryProperties.externalMemoryFeatures;
    if (!(out & VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT) || (out & VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT))
        return false;

    VkPhysicalDeviceExternalBufferInfo buffer{};
    buffer.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO;
    buffer.handleType = fd;
    buffer.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                   VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    VkExternalBufferProperties properties{};
    properties.sType = VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES;
    vkGetPhysicalDeviceExternalBufferProperties(vk.phys_dev, &buffer, &properties);
    const auto in = properties.externalMemoryProperties.externalMemoryFeatures;
    return (in & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) && !(in & VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT);
}

class Pool final : public VvcPlanes {
    AVBufferRef* frames_ = nullptr;
    AVHWFramesContext* fc_ = nullptr;
    AVVulkanDeviceContext* vk_ = nullptr;
    VkPhysicalDeviceIDProperties ids_{};
    PFN_vkGetMemoryFdKHR export_ = nullptr;
    VkCommandPool commands_ = nullptr;
    uint32_t family_ = 0;
    void* decoder_;
    decltype(&nvf_import_vulkan) import_;
    decltype(&nvf_unimport) unimport_;
    decltype(&nvf_copy_planes) pack_;
    std::vector<Slot> slots_;

public:
    Pool(void* decoder, decltype(import_) receive, decltype(unimport_) unimport, decltype(pack_) pack)
        : decoder_(decoder), import_(receive), unimport_(unimport), pack_(pack) {}
    ~Pool() override {
        for (auto& slot : slots_) {
            if (slot.imported && unimport_) unimport_(decoder_, slot.imported);
        }
        slots_.clear();
        if (commands_) vkDestroyCommandPool(vk_->act_dev, commands_, nullptr);
        av_buffer_unref(&frames_);
    }

    bool init(AVBufferRef* device, const Params& params) {
        if (!device || !(frames_ = av_hwframe_ctx_alloc(device))) return false;
        fc_ = reinterpret_cast<AVHWFramesContext*>(frames_->data);
        vk_ = static_cast<AVVulkanDeviceContext*>(fc_->device_ctx->hwctx);
        if (!playback_instance(*fc_->device_ctx, false)) return false;
        export_ = reinterpret_cast<PFN_vkGetMemoryFdKHR>(vkGetDeviceProcAddr(vk_->act_dev, "vkGetMemoryFdKHR"));
        if (!export_) return false;

        fc_->format = AV_PIX_FMT_VULKAN;
        fc_->sw_format = params.bit_depth == 10 ? AV_PIX_FMT_YUV420P10LE : AV_PIX_FMT_YUV420P;
        fc_->width = params.width;
        fc_->height = params.height;
        auto& config = *static_cast<AVVulkanFramesContext*>(fc_->hwctx);
        config.tiling = VK_IMAGE_TILING_LINEAR;
        config.flags = AV_VK_FRAME_FLAG_DISABLE_MULTIPLANE;
        config.usage = VkImageUsageFlagBits(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        if (av_hwframe_ctx_init(frames_) < 0 || config.tiling != VK_IMAGE_TILING_LINEAR) return false;
        const auto format = params.bit_depth == 10 ? VK_FORMAT_R16_UNORM : VK_FORMAT_R8_UNORM;
        for (int i = 0; i < 3; ++i) if (config.format[i] != format) return false;
        if (!can_share(*vk_, format, config.usage)) return false;
        ids_.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
        VkPhysicalDeviceProperties2 props{};
        props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        props.pNext = &ids_;
        vkGetPhysicalDeviceProperties2(vk_->phys_dev, &props);
        VkCommandPoolCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        for (int i = 0; i < vk_->nb_qf; ++i) {
            const auto& q = vk_->qf[i];
            if (!(q.flags & VK_QUEUE_GRAPHICS_BIT) || !(q.flags & VK_QUEUE_COMPUTE_BIT)) continue;
            info.queueFamilyIndex = family_ = uint32_t(q.idx);
            return vkCreateCommandPool(vk_->act_dev, &info, nullptr, &commands_) == VK_SUCCESS && allocate();
        }
        return false;
    }

    bool pack(int index, AVFrame& frame) override {
        for (auto& slot : slots_) {
            if (av_buffer_get_ref_count(slot.owner->buf[0]) != 1) continue;
            auto& pic = *reinterpret_cast<AVVkFrame*>(slot.owner->data[0]);
            // A fallback download may have changed the image layout.
            if (pic.layout[0] != VK_IMAGE_LAYOUT_GENERAL || pic.queue_family[0] != VK_QUEUE_FAMILY_EXTERNAL) continue;
            return write(index, frame, slot);
        }
        return slots_.size() < size_t(held_frames) && allocate() && write(index, frame, slots_.back());
    }

private:
    bool write(int index, AVFrame& destination, Slot& slot) {
        auto& pic = *reinterpret_cast<AVVkFrame*>(slot.owner->data[0]);
        VkSemaphoreWaitInfo wait{};
        wait.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        wait.semaphoreCount = 3;
        wait.pSemaphores = pic.sem;
        wait.pValues = pic.sem_value;
        if (vkWaitSemaphores(vk_->act_dev, &wait, 5000000000ULL) != VK_SUCCESS ||
            pack_(decoder_, index, slot.addresses, slot.pitches) != 0) return false;
        return av_frame_ref(&destination, slot.owner.get()) == 0;
    }

    bool allocate() {
        Slot slot;
        slot.owner.reset(av_frame_alloc());
        auto owner = std::make_unique<ImageOwner>();
        owner->context = av_buffer_ref(frames_);
        if (!slot.owner || !owner->context || !(owner->picture = av_vk_frame_alloc())) return false;
        auto& pic = *owner->picture;
        auto& frame = *slot.owner;
        frame.hw_frames_ctx = av_buffer_ref(frames_);
        frame.format = AV_PIX_FMT_VULKAN;
        frame.width = fc_->width;
        frame.height = fc_->height;
        frame.data[0] = reinterpret_cast<uint8_t*>(&pic);
        frame.buf[0] = av_buffer_create(frame.data[0], sizeof(pic), [](void* p, uint8_t*) {
            delete static_cast<ImageOwner*>(p);
        }, owner.get(), 0);
        if (!frame.buf[0]) return false;
        owner.release();
        if (!frame.hw_frames_ctx) return false;
        const auto& config = *static_cast<AVVulkanFramesContext*>(fc_->hwctx);
        const auto dev = vk_->act_dev;
        VkExternalMemoryImageCreateInfo external{};
        external.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO;
        external.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
        VkImageCreateInfo image{};
        image.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        image.pNext = &external;
        image.flags = VK_IMAGE_CREATE_ALIAS_BIT;
        image.imageType = VK_IMAGE_TYPE_2D;
        image.format = config.format[0];
        image.mipLevels = image.arrayLayers = 1;
        image.samples = VK_SAMPLE_COUNT_1_BIT;
        image.tiling = pic.tiling = VK_IMAGE_TILING_LINEAR;
        image.usage = config.usage;
        VkDeviceSize size = 0;
        uint32_t types = ~0U;
        for (int i = 0; i < 3; ++i) {
            image.extent = {uint32_t(fc_->width) >> (i != 0), uint32_t(fc_->height) >> (i != 0), 1};
            if (vkCreateImage(dev, &image, nullptr, &pic.img[i]) != VK_SUCCESS) return false;
            VkMemoryDedicatedRequirements dedicated{};
            dedicated.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS;
            VkMemoryRequirements2 req{};
            req.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
            req.pNext = &dedicated;
            VkImageMemoryRequirementsInfo2 query{};
            query.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2;
            query.image = pic.img[i];
            vkGetImageMemoryRequirements2(dev, &query, &req);
            if (dedicated.requiresDedicatedAllocation) return false;
            auto r = req.memoryRequirements;
            types &= r.memoryTypeBits;
            size = (size + r.alignment - 1) & ~(r.alignment - 1);
            pic.offset[i] = ptrdiff_t(size);
            size += r.size;
            VkSemaphoreTypeCreateInfo type{};
            type.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
            type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
            VkSemaphoreCreateInfo sem{};
            sem.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
            sem.pNext = &type;
            if (vkCreateSemaphore(dev, &sem, nullptr, &pic.sem[i]) != VK_SUCCESS) return false;
        }
        VkPhysicalDeviceMemoryProperties props{};
        vkGetPhysicalDeviceMemoryProperties(vk_->phys_dev, &props);
        uint32_t type = 0;
        while (type < props.memoryTypeCount && (!(types & (1U << type)) ||
               !(props.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))) ++type;
        if (type == props.memoryTypeCount) return false;
        VkExportMemoryAllocateInfo share{};
        share.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO;
        share.handleTypes = external.handleTypes;
        VkMemoryAllocateFlagsInfo flags{};
        flags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
        flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        flags.pNext = &share;
        VkMemoryAllocateInfo allocation{};
        allocation.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        allocation.pNext = &flags;
        allocation.memoryTypeIndex = type;
        // Also align the storage buffer view imported by VVdeC.
        constexpr VkDeviceSize alignment = 64 * 1024;
        allocation.allocationSize = pic.size[0] = (size + alignment - 1) & ~(alignment - 1);
        if (vkAllocateMemory(dev, &allocation, nullptr, &pic.mem[0]) != VK_SUCCESS) return false;
        for (int i = 0; i < 3; ++i) {
            if (vkBindImageMemory(dev, pic.img[i], pic.mem[0], VkDeviceSize(pic.offset[i])) != VK_SUCCESS) return false;
            VkImageSubresource sub{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0};
            VkSubresourceLayout layout{};
            vkGetImageSubresourceLayout(dev, pic.img[i], &sub, &layout);
            slot.addresses[i] = Address(pic.offset[i]) + layout.offset;
            slot.pitches[i] = static_cast<long long>(layout.rowPitch);
        }
        if (!prepare(pic)) return false;
        VkMemoryGetFdInfoKHR fd_info{};
        fd_info.sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR;
        fd_info.memory = pic.mem[0];
        fd_info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
        int fd = -1;
        if (export_(dev, &fd_info, &fd) != VK_SUCCESS) return false;
        Address address = 0;
        void* imported = nullptr;
        const int result = import_(decoder_, reinterpret_cast<void*>(intptr_t(fd)), pic.size[0],
                                   type, ids_.deviceUUID, ids_.driverUUID, &address, &imported);
        close(fd);
        if (result != 0) return false;
        slot.imported = imported;
        for (auto& offset : slot.addresses) offset += address;
        slots_.push_back(std::move(slot));
        return true;
    }

    bool prepare(AVVkFrame& pic) {
        VkCommandBufferAllocateInfo alloc{};
        alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        alloc.commandPool = commands_;
        alloc.commandBufferCount = 1;
        VkCommandBuffer cmd{};
        if (vkAllocateCommandBuffers(vk_->act_dev, &alloc, &cmd) != VK_SUCCESS) return false;
        VkCommandBufferBeginInfo begin{};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        if (vkBeginCommandBuffer(cmd, &begin) != VK_SUCCESS) return false;
        VkImageMemoryBarrier barriers[3]{};
        for (int i = 0; i < 3; ++i) {
            auto& b = barriers[i];
            b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b.image = pic.img[i];
            b.newLayout = pic.layout[i] = VK_IMAGE_LAYOUT_GENERAL;
            b.srcQueueFamilyIndex = family_;
            b.dstQueueFamilyIndex = pic.queue_family[i] = VK_QUEUE_FAMILY_EXTERNAL;
            b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        }
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                             0, 0, nullptr, 0, nullptr, 3, barriers);
        if (vkEndCommandBuffer(cmd) != VK_SUCCESS) return false;
        VkQueue queue{};
        vkGetDeviceQueue(vk_->act_dev, family_, 0, &queue);
        VkSubmitInfo submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cmd;
        VkFenceCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        VkFence fence{};
        if (vkCreateFence(vk_->act_dev, &info, nullptr, &fence) != VK_SUCCESS) return false;
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
        vk_->lock_queue(fc_->device_ctx, family_, 0);
        const auto result = vkQueueSubmit(queue, 1, &submit, fence);
        vk_->unlock_queue(fc_->device_ctx, family_, 0);
#pragma GCC diagnostic pop
        const bool ok = result == VK_SUCCESS && vkWaitForFences(vk_->act_dev, 1, &fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS;
        vkDestroyFence(vk_->act_dev, fence, nullptr);
        vkFreeCommandBuffers(vk_->act_dev, commands_, 1, &cmd);
        return ok;
    }
};
}  // namespace

std::unique_ptr<VvcPlanes> VvcPlanes::open(AVBufferRef* device, const Params& params, void* decoder,
                                          decltype(&nvf_import_vulkan) receive, decltype(&nvf_unimport) unimport,
                                          decltype(&nvf_copy_planes) pack) {
    auto pool = std::make_unique<Pool>(decoder, receive, unimport, pack);
    if (!pool->init(device, params)) return {};
    return pool;
}
}  // namespace vml::app
