#include "dma_linux.h"

extern "C" {
#include <libavutil/hwcontext_drm.h>
}
#include <libdrm/drm_fourcc.h>
#include <limits>

namespace vml::app {

std::optional<DmaPicture> map_va_picture(const AVFrame& source, bool deep) {
    if (source.format != AV_PIX_FMT_VAAPI || !source.hw_frames_ctx || source.width <= 0 ||
        source.height <= 0 || ((source.width | source.height) & 1)) return {};
    DmaPicture out;
    out.mapping.reset(av_frame_alloc());
    if (!out.mapping) return {};
    out.mapping->format = AV_PIX_FMT_DRM_PRIME;
    // The VA-API read mapping synchronizes decode before exporting the surface.
    if (av_hwframe_map(out.mapping.get(), &source, AV_HWFRAME_MAP_READ | AV_HWFRAME_MAP_DIRECT) < 0) return {};
    const auto* drm = reinterpret_cast<const AVDRMFrameDescriptor*>(out.mapping->data[0]);
    if (!drm || drm->nb_layers != 2 || drm->nb_objects < 1 || drm->nb_objects > AV_DRM_MAX_PLANES) return {};
    const uint32_t y = deep ? DRM_FORMAT_R16 : DRM_FORMAT_R8;
    // NV12/P010 stores U before V. Some VA implementations describe this
    // as RG, others as GR. The low component must be R when sampled.
    const uint32_t uv = deep ? DRM_FORMAT_GR1616 : DRM_FORMAT_GR88;
    const uint32_t reverse = deep ? DRM_FORMAT_RG1616 : DRM_FORMAT_RG88;
    if (drm->layers[0].format != y ||
        (drm->layers[1].format != uv && drm->layers[1].format != reverse)) return {};
    for (int i = 0; i < 2; ++i) {
        const auto& layer = drm->layers[i];
        const auto& p = layer.planes[0];
        if (layer.nb_planes != 1 || p.object_index < 0 || p.object_index >= drm->nb_objects ||
            p.pitch < ptrdiff_t(source.width) * (deep ? 2 : 1) || p.pitch > std::numeric_limits<int>::max() ||
            p.offset < 0 || p.offset > std::numeric_limits<int>::max()) return {};
        const auto& obj = drm->objects[p.object_index];
        if (obj.fd < 0 || size_t(p.offset) >= obj.size) return {};
        if (obj.format_modifier == DRM_FORMAT_MOD_LINEAR) {
            const size_t last = size_t((source.height >> i) - 1) * size_t(p.pitch);
            const size_t row = size_t(source.width) * (deep ? 2U : 1U);
            if (last + row > obj.size - size_t(p.offset)) return {};
        }
        out.planes[i] = {obj.fd, source.width >> i, source.height >> i, int(p.pitch), int(p.offset),
                         i ? uv : y, obj.format_modifier, obj.size};
    }
    return out;
}

}  // namespace vml::app
