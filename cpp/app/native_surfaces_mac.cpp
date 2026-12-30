#include "native_surfaces.h"

#include <CoreVideo/CoreVideo.h>

#include <array>
#include <cstdint>
#include <utility>

#include "native_codec.h"
#include "native_device.h"
#include "yuv_upload.h"

namespace vml::app {
namespace {

// FFmpeg get_format callback on macOS: select VideoToolbox for supported YUV
// formats the Metal presenter supports, or return AV_PIX_FMT_NONE for software fallback.
AVPixelFormat videotoolbox_format(AVCodecContext* context, const AVPixelFormat* formats) {
    const AVPixelFormat software = context->sw_pix_fmt;
    const bool drawn = software == AV_PIX_FMT_YUV420P || software == AV_PIX_FMT_YUVJ420P ||
                       software == AV_PIX_FMT_YUV420P10LE || software == AV_PIX_FMT_NV12 ||
                       software == AV_PIX_FMT_P010LE ||
                       (context->codec_id == AV_CODEC_ID_PRORES && supported_prores(software));
    for (const AVPixelFormat* format = formats; *format != AV_PIX_FMT_NONE; ++format) {
        if (*format == AV_PIX_FMT_VIDEOTOOLBOX && drawn) {
            return *format;
        }
    }
    return AV_PIX_FMT_NONE;
}

bool ready_prores(const AVFrame* frame) {
    if (frame->format != AV_PIX_FMT_VIDEOTOOLBOX || !frame->data[3]) {
        return false;
    }
    const auto picture = reinterpret_cast<CVPixelBufferRef>(frame->data[3]);
    return NativeDevice::picture_depth(picture) > 8;
}

}  // namespace

const NativeCodec& native_codec(const AVBufferRef&) {
    static constexpr NativeCodec decoder{.type = AV_HWDEVICE_TYPE_VIDEOTOOLBOX,
                                          .format = AV_PIX_FMT_VIDEOTOOLBOX,
                                          .name = "videotoolbox",
                                          .label = "VideoToolbox",
                                          .player = "FFmpeg VideoToolbox",
                                          .choose = videotoolbox_format,
                                          .keeps_h264_references = true,
                                          .ready_prores = ready_prores};
    return decoder;
}

bool NativeSurfaces::attach(std::shared_ptr<AVFrame> owner, NativeFrame& made) {
    if (owner->format != AV_PIX_FMT_VIDEOTOOLBOX) {
        return false;
    }
    auto* picture = reinterpret_cast<CVPixelBufferRef>(owner->data[3]);
    const int depth = NativeDevice::picture_depth(picture);
    if (!depth) {
        return false;
    }
    made.ten_bit = depth > 8;
    made.surface = std::shared_ptr<NativeSurface>(std::move(owner), picture);
    return true;
}

bool NativeSurfaces::upload(NativeDevice& device, const AVFrame* picture, NativeFrame& made) {
    // Only the backing allocation is padded. The visible size stays exact.
    const int width = (made.width + 1) & ~1;
    const int height = (made.height + 1) & ~1;
    // Write into an IOSurface-backed CVPixelBuffer for zero-copy Metal sampling.
    HeldPixelBuffer buffer = device.take_buffer(width, height, made.ten_bit);
    if (!buffer || CVPixelBufferLockBaseAddress(buffer.get(), 0) != kCVReturnSuccess) {
        return false;
    }
    const bool written =
        write_planes(picture, static_cast<std::uint8_t*>(CVPixelBufferGetBaseAddressOfPlane(buffer.get(), 0)),
                     static_cast<std::uint8_t*>(CVPixelBufferGetBaseAddressOfPlane(buffer.get(), 1)),
                     CVPixelBufferGetBytesPerRowOfPlane(buffer.get(), 0),
                     CVPixelBufferGetBytesPerRowOfPlane(buffer.get(), 1));
    CVPixelBufferUnlockBaseAddress(buffer.get(), 0);
    if (!written) {
        return false;
    }
    made.surface = std::move(buffer);
    return true;
}

bool NativeSurfaces::scale(NativeDevice& device, NativeFrame& made, const std::optional<CropBox>& crop, Size target) {
    const std::array<int, 4> area = crop ? std::array<int, 4>{crop->x, crop->y, crop->w, crop->h}
                                         : std::array<int, 4>{0, 0, made.width, made.height};
    HeldPixelBuffer scaled = device.scale(made.surface.get(), area, target);
    if (!scaled) {
        return false;
    }
    made.surface = std::move(scaled);
    return true;
}

SurfaceFormat surface_format(const NativeFrame& made) {
    QString pixel_format = made.ten_bit ? QStringLiteral("P010_10LE") : QStringLiteral("NV12");
    // Report the surface after optional scaling, which can produce P010.
    switch (CVPixelBufferGetPixelFormatType(made.surface.get())) {
        case kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange:
        case kCVPixelFormatType_422YpCbCr10BiPlanarFullRange: pixel_format = QStringLiteral("P210_10LE"); break;
        case kCVPixelFormatType_444YpCbCr10BiPlanarVideoRange:
        case kCVPixelFormatType_444YpCbCr10BiPlanarFullRange: pixel_format = QStringLiteral("P410_10LE"); break;
        case kCVPixelFormatType_4444AYpCbCr16: pixel_format = QStringLiteral("AYUV64LE"); break;
        case kCVPixelFormatType_444YpCbCr16BiPlanarVideoRange: pixel_format = QStringLiteral("P416_16LE"); break;
        default: break;
    }
    return {pixel_format, QStringLiteral("IOSurface")};
}

}  // namespace vml::app
