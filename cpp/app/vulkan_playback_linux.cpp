#include "vulkan_playback_linux.h"

#include <string_view>
#include "yuv_upload.h"

namespace vml::app {
namespace {

AVVulkanDeviceContext& device(AVHWDeviceContext& ctx) {
    return *static_cast<AVVulkanDeviceContext*>(ctx.hwctx);
}

bool has(const char* const* list, int count, std::string_view name) {
    for (int i = 0; i < count; ++i)
        if (list[i] == name) return true;
    return false;
}

}  // namespace

AVHWDeviceContext* picture_device(const AVFrame& frame) {
    if (frame.format != AV_PIX_FMT_VULKAN || !frame.hw_frames_ctx) return nullptr;
    return reinterpret_cast<AVHWFramesContext*>(frame.hw_frames_ctx->data)->device_ctx;
}

AVBufferRef* picture_device_ref(const AVFrame& frame) {
    if (frame.format != AV_PIX_FMT_VULKAN || !frame.hw_frames_ctx) return nullptr;
    return reinterpret_cast<AVHWFramesContext*>(frame.hw_frames_ctx->data)->device_ref;
}

VkInstance playback_instance(AVHWDeviceContext& ctx, bool hdr) {
    const auto& v = device(ctx);
    if (v.queue_flags || !has(v.enabled_dev_extensions, v.nb_enabled_dev_extensions, "VK_KHR_swapchain") ||
        !has(v.enabled_inst_extensions, v.nb_enabled_inst_extensions, "VK_KHR_surface") ||
        (hdr && !has(v.enabled_inst_extensions, v.nb_enabled_inst_extensions, "VK_EXT_swapchain_colorspace")))
        return nullptr;
    return v.inst;
}

pl_vulkan share_vulkan(AVHWDeviceContext& ctx, VkSurfaceKHR surface) {
    const auto& v = device(ctx);
    pl_vulkan_import_params p{};
    p.instance = v.inst;
    p.phys_device = v.phys_dev;
    p.device = v.act_dev;
    p.extensions = v.enabled_dev_extensions;
    p.num_extensions = v.nb_enabled_dev_extensions;
    p.features = &v.device_features;
    p.get_proc_addr = v.get_proc_addr;
    for (int i = 0; i < v.nb_qf; ++i) {
        const auto& q = v.qf[i];
        if (!(q.flags & VK_QUEUE_GRAPHICS_BIT) || !(q.flags & VK_QUEUE_COMPUTE_BIT)) continue;
        VkBool32 present = VK_FALSE;
        if (surface && (vkGetPhysicalDeviceSurfaceSupportKHR(v.phys_dev, uint32_t(q.idx), surface, &present) != VK_SUCCESS ||
                        !present)) continue;
        p.queue_graphics = {uint32_t(q.idx), uint32_t(q.num)};
        break;
    }
    if (!p.queue_graphics.count || v.queue_flags) return nullptr;
    // FFmpeg 9 creates ordinary queues. Both submission paths must take its lock.
#if FF_API_VULKAN_SYNC_QUEUES
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    p.queue_ctx = &ctx;
    p.lock_queue = [](void* ptr, uint32_t family, uint32_t index) {
        auto* c = static_cast<AVHWDeviceContext*>(ptr);
        device(*c).lock_queue(c, family, index);
    };
    p.unlock_queue = [](void* ptr, uint32_t family, uint32_t index) {
        auto* c = static_cast<AVHWDeviceContext*>(ptr);
        device(*c).unlock_queue(c, family, index);
    };
#pragma GCC diagnostic pop
    return pl_vulkan_import(nullptr, &p);
#else
    return nullptr;
#endif
}

bool planar_vulkan(const AVFrame& frame) {
    if (!picture_device(frame)) return false;
    const auto& fc = *reinterpret_cast<AVHWFramesContext*>(frame.hw_frames_ctx->data);
    const auto& vk = *static_cast<AVVulkanFramesContext*>(fc.hwctx);
    if (!(vk.usage & VK_IMAGE_USAGE_SAMPLED_BIT) ||
        (fc.sw_format != AV_PIX_FMT_YUV422P10LE && fc.sw_format != AV_PIX_FMT_YUV420P10LE &&
         fc.sw_format != AV_PIX_FMT_YUV420P)) return false;
    const auto fmt = fc.sw_format == AV_PIX_FMT_YUV420P ? VK_FORMAT_R8_UNORM : VK_FORMAT_R16_UNORM;
    for (int i = 0; i < 3; ++i)
        if (vk.format[i] != fmt) return false;
    return true;
}

VulkanPlanes::~VulkanPlanes() {
    finish();
    for (auto& tex : planes) if (tex) pl_tex_destroy(gpu_, &tex);
}

bool VulkanPlanes::acquire(pl_vulkan vk, const AVFrame& frame) {
    if (!planar_vulkan(frame) || device(*picture_device(frame)).act_dev != vk->device) return false;
    auto* fc = reinterpret_cast<AVHWFramesContext*>(frame.hw_frames_ctx->data);
    auto& context = *static_cast<AVVulkanFramesContext*>(fc->hwctx);
    auto* pic = reinterpret_cast<AVVkFrame*>(frame.data[0]);
    gpu_ = vk->gpu;
    for (int i = 0; i < 3; ++i) {
        pl_vulkan_wrap_params p{};
        p.image = pic->img[i];
        p.width = i ? (fc->width + 1) / 2 : fc->width;
        p.height = i && fc->sw_format != AV_PIX_FMT_YUV422P10LE ? (fc->height + 1) / 2 : fc->height;
        p.format = context.format[i];
        p.usage = context.usage;
        if (!p.image || !pic->sem[i] || !(planes[i] = pl_vulkan_wrap(gpu_, &p))) return false;
    }
    context.lock_frame(fc, pic);
    frames_ = fc;
    picture_ = pic;
    for (int i = 0; i < 3; ++i) {
        pl_vulkan_release_params p{};
        p.tex = planes[i];
        p.layout = pic->layout[i];
        p.qf = pic->queue_family[i];
        p.semaphore = {pic->sem[i], pic->sem_value[i]};
        pl_vulkan_release_ex(gpu_, &p);
    }
    return true;
}

bool VulkanPlanes::finish() {
    if (!frames_) return true;
    bool ok = true;
    for (int i = 0; i < 3; ++i) {
        pl_vulkan_hold_params p{};
        p.tex = planes[i];
        p.layout = VK_IMAGE_LAYOUT_GENERAL;
        p.qf = picture_->queue_family[i];
        p.semaphore = {picture_->sem[i], picture_->sem_value[i] + 1};
        if (pl_vulkan_hold_ex(gpu_, &p)) {
            picture_->layout[i] = p.layout;
            picture_->access[i] = 0;
            ++picture_->sem_value[i];
        } else {
            ok = false;
        }
    }
    if (!ok) pl_gpu_finish(gpu_);
    static_cast<AVVulkanFramesContext*>(frames_->hwctx)->unlock_frame(frames_, picture_);
    frames_ = nullptr;
    return ok;
}

OwnedFrame download_picture(const AVFrame& source, bool ten_bit) {
    OwnedFrame frame(av_frame_alloc());
    if (!frame || av_hwframe_transfer_data(frame.get(), &source, 0) < 0 || frame->hw_frames_ctx ||
        av_frame_copy_props(frame.get(), &source) < 0) return {};
    frame->width = source.width;
    frame->height = source.height;
    if (is_420(static_cast<AVPixelFormat>(frame->format))) return frame;
    OwnedScaler converter;
    return converted_to_420(converter, *frame, ten_bit, upload_colour(*frame));
}
}  // namespace vml::app
