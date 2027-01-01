#include "native_surfaces.h"

#include "native_linux.h"

namespace vml::app {

bool NativeSurfaces::upload(NativeDevice&, const AVFrame* picture, NativeFrame& frame) {
    auto surface = std::make_shared<NativeSurface>();
    surface->planes.reset(av_frame_clone(picture));
    if (!surface->planes) return false;
    frame.surface = std::move(surface);
    return true;
}

SurfaceFormat surface_format(const NativeFrame& frame) {
    if (frame.surface && frame.surface->planes && frame.surface->planes->format == AV_PIX_FMT_VAAPI)
        return {frame.ten_bit ? QStringLiteral("P010_10LE") : QStringLiteral("NV12"), QStringLiteral("VA-API")};
    if (frame.surface && frame.surface->planes && frame.surface->planes->format == AV_PIX_FMT_VULKAN) {
        const auto* fc = reinterpret_cast<const AVHWFramesContext*>(frame.surface->planes->hw_frames_ctx->data);
        return {QString::fromLatin1(av_get_pix_fmt_name(fc->sw_format)), QStringLiteral("Vulkan")};
    }
    const bool cuda = frame.surface && frame.surface->planes && frame.surface->planes->format == AV_PIX_FMT_CUDA;
    return {frame.ten_bit ? QStringLiteral("P010_10LE") : QStringLiteral("NV12"),
            cuda ? QStringLiteral("CUDA / OpenGL") : QStringLiteral("OpenGL upload")};
}

}  // namespace vml::app
