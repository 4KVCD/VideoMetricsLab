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
    return reinterpret_cast<const AVHWDeviceContext*>(hardware.data)->type == AV_HWDEVICE_TYPE_CUDA ? cuda : vaapi;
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

NativeDevice::~NativeDevice() { av_buffer_unref(&hardware_); }

std::shared_ptr<NativeDevice> NativeDevice::create() { return std::make_shared<NativeDevice>(); }

bool NativeDevice::lost() const { return false; }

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
