#include "native_device.h"

#include <cstdlib>

#include "native_codec.h"
#include "vml/gpu_choice.h"
#include "vml/vulkan_loader.h"

namespace vml::app {
namespace {

template<AVPixelFormat wanted>
AVPixelFormat choose(AVCodecContext*, const AVPixelFormat* formats) {
    for (; *formats != AV_PIX_FMT_NONE; ++formats) {
        if (*formats == wanted) return wanted;
    }
    return AV_PIX_FMT_NONE;
}

}  // namespace

const NativeCodec& native_codec(const AVBufferRef& hardware) {
    static constexpr NativeCodec cuda{AV_HWDEVICE_TYPE_CUDA, AV_PIX_FMT_CUDA, "cuda", "NVDEC",
                                      "FFmpeg", choose<AV_PIX_FMT_CUDA>};
    static constexpr NativeCodec vaapi{AV_HWDEVICE_TYPE_VAAPI, AV_PIX_FMT_VAAPI, "vaapi", "VA-API",
                                       "FFmpeg", choose<AV_PIX_FMT_VAAPI>};
    static constexpr NativeCodec vulkan{AV_HWDEVICE_TYPE_VULKAN, AV_PIX_FMT_VULKAN, "vulkan", "Vulkan",
                                        "FFmpeg", choose<AV_PIX_FMT_VULKAN>};
    const auto type = reinterpret_cast<const AVHWDeviceContext*>(hardware.data)->type;
    if (type == AV_HWDEVICE_TYPE_VULKAN) return vulkan;
    return type == AV_HWDEVICE_TYPE_CUDA ? cuda : vaapi;
}

NativeDevice::NativeDevice() {
    if (const auto device = chosen_cuda_device()) {
        const auto ordinal = std::to_string(*device);
        if (av_hwdevice_ctx_create(&hardware_, AV_HWDEVICE_TYPE_CUDA, ordinal.c_str(), nullptr, 0) >= 0) return;
    }
    // Avoid FFmpeg's implicit VA display on WSLg as well as named nodes.
    if (std::getenv("WSL_DISTRO_NAME")) return;
    std::optional<std::string> node;
    if (const auto chosen = chosen_gpu()) {
        node = vulkan_render_node(*chosen);
        if (!node) return;  // Never substitute another board for a named adapter.
    }
    av_hwdevice_ctx_create(&hardware_, AV_HWDEVICE_TYPE_VAAPI, node ? node->c_str() : nullptr, nullptr, 0);
}

AVBufferRef* NativeDevice::playback_vulkan() {
    std::call_once(tried_vulkan_, [this] {
        if (std::getenv("WSL_DISTRO_NAME")) return;
        const auto adapters = adapter_names(vulkan_adapters());
        if (adapters.empty()) return;
        const auto chosen = chosen_gpu();
        std::vector<std::string> names;
        for (const auto& gpu : vulkan_gpus()) names.push_back(gpu.name);
        const auto index = chosen_among(names, chosen.value_or(adapters.front()));
        if (!index) return;
        const auto ordinal = std::to_string(*index);
        AVDictionary* options = nullptr;
        av_dict_set(&options, "instance_extensions",
                    "VK_KHR_surface+VK_KHR_wayland_surface+VK_KHR_xcb_surface+VK_EXT_swapchain_colorspace", 0);
        av_dict_set(&options, "external_queue_lock", "1", 0);
        av_dict_set(&options, "device_extensions", "VK_KHR_swapchain", 0);
        if (av_hwdevice_ctx_create(&vulkan_, AV_HWDEVICE_TYPE_VULKAN, ordinal.c_str(), options, 0) < 0)
            av_hwdevice_ctx_create(&vulkan_, AV_HWDEVICE_TYPE_VULKAN, ordinal.c_str(), nullptr, 0);
        av_dict_free(&options);
    });
    return vulkan_;
}

NativeDevice::~NativeDevice() {
    av_buffer_unref(&vulkan_);
    av_buffer_unref(&hardware_);
}

std::shared_ptr<NativeDevice> NativeDevice::create() { return std::make_shared<NativeDevice>(); }

bool NativeDevice::lost() const { return lost_.load(std::memory_order_relaxed); }

void NativeDevice::mark_lost() { lost_.store(true, std::memory_order_relaxed); }

std::vector<std::string> NativeDevice::gpu_decoders() const {
    std::vector<std::string> names;
    if (hardware_) {
        for (auto id : {AV_CODEC_ID_H264, AV_CODEC_ID_HEVC, AV_CODEC_ID_AV1, AV_CODEC_ID_VP9, AV_CODEC_ID_MPEG2VIDEO}) {
            const auto* decoder = id == AV_CODEC_ID_AV1 ? avcodec_find_decoder_by_name("av1") : avcodec_find_decoder(id);
            if (decoder && native_codec(*hardware_).supports(decoder)) names.emplace_back(decoder->name);
        }
    }
    return names;
}

}  // namespace vml::app
