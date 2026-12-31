#pragma once

#include <libplacebo/renderer.h>
#include <libplacebo/swapchain.h>
#include <libplacebo/utils/upload.h>

#include "native_playback_parts.h"

namespace vml::app {

inline bool hdr_target(const pl_swapchain_frame& frame) {
    if (!frame.fbo || frame.color_space.transfer != PL_COLOR_TRC_PQ ||
        frame.color_space.primaries != PL_COLOR_PRIM_BT_2020) return false;
    const auto* fmt = frame.fbo->params.format;
    return fmt && fmt->num_components >= 3 && fmt->component_depth[0] >= 10 &&
           fmt->component_depth[1] >= 10 && fmt->component_depth[2] >= 10;
}

// Does not link against the distribution's FFmpeg ABI. Picture data is
// consumed synchronously by pl_upload_plane and textures are reused.
class HdrRenderer {
public:
    explicit HdrRenderer(pl_gpu gpu) : gpu_(gpu), renderer_(pl_renderer_create(nullptr, gpu)) {}
    HdrRenderer(const HdrRenderer&) = delete;
    HdrRenderer& operator=(const HdrRenderer&) = delete;
    ~HdrRenderer() {
        for (auto& texture : textures_) pl_tex_destroy(gpu_, &texture);
        pl_renderer_destroy(&renderer_);
    }

    bool draw(const NativeFrame& frame, const NativeOutput::Placement& placement, bool hlg,
              const uint8_t* y, const uint8_t* uv, size_t y_stride, size_t uv_stride, pl_frame& target) {
        if (!renderer_) return false;
        pl_frame image{};
        image.num_planes = 2;
        image.color = pl_color_space_hdr10;
        if (hlg) image.color.transfer = PL_COLOR_TRC_HLG;
        if (frame.primaries == NativeFrame::Primaries::p3) image.color.primaries = PL_COLOR_PRIM_DISPLAY_P3;
        if (frame.primaries == NativeFrame::Primaries::bt709) image.color.primaries = PL_COLOR_PRIM_BT_709;
        switch (frame.matrix) {
            case YuvMatrix::bt2020: image.repr.sys = PL_COLOR_SYSTEM_BT_2020_NC; break;
            case YuvMatrix::bt709: image.repr.sys = PL_COLOR_SYSTEM_BT_709; break;
            case YuvMatrix::bt601: image.repr.sys = PL_COLOR_SYSTEM_BT_601; break;
            default: return false;
        }
        image.repr.levels = frame.full_range ? PL_COLOR_LEVELS_FULL : PL_COLOR_LEVELS_LIMITED;
        const int depth = frame.ten_bit ? 16 : 8;
        image.repr.bits.sample_depth = depth;
        image.repr.bits.color_depth = frame.ten_bit ? 10 : 8;
        image.repr.bits.bit_shift = frame.ten_bit ? 6 : 0;
        for (int i = 0; i < 2; ++i) {
            pl_plane_data plane{};
            plane.type = PL_FMT_UNORM;
            plane.width = ((frame.width + 1) & ~1) >> i;
            plane.height = ((frame.height + 1) & ~1) >> i;
            plane.component_size[0] = depth;
            plane.component_map[0] = i;
            if (i) {
                plane.component_size[1] = depth;
                plane.component_map[1] = 2;
            }
            plane.pixel_stride = static_cast<size_t>((depth / 8) << i);
            plane.row_stride = i ? uv_stride : y_stride;
            plane.pixels = i ? uv : y;
            if (!pl_upload_plane(gpu_, &image.planes[i], &textures_[i], &plane)) return false;
        }
        const auto rect = [](const std::array<int, 4>& a) -> pl_rect2df {
            return {float(a[0]), float(a[1]), float(a[0] + a[2]), float(a[1] + a[3])};
        };
        image.crop = rect(placement.source);
        target.crop = rect(placement.target);
        return pl_render_image(renderer_, &image, &target, &pl_render_fast_params);
    }

private:
    pl_gpu gpu_;
    pl_renderer renderer_;
    pl_tex textures_[2]{};
};

}  // namespace vml::app
