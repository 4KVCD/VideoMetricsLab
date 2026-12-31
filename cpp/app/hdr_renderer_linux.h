#pragma once

#include <libplacebo/renderer.h>
#include <libplacebo/swapchain.h>
#include <libplacebo/utils/upload.h>

#include <deque>

#include "dma_linux.h"
#include "native_playback_parts.h"

namespace vml::app {

inline bool hdr_target(const pl_swapchain_frame& frame) {
    if (!frame.fbo || frame.color_space.transfer != PL_COLOR_TRC_PQ ||
        frame.color_space.primaries != PL_COLOR_PRIM_BT_2020) return false;
    const auto* fmt = frame.fbo->params.format;
    return fmt && fmt->num_components >= 3 && fmt->component_depth[0] >= 10 &&
           fmt->component_depth[1] >= 10 && fmt->component_depth[2] >= 10;
}

// Imported planes remain leased through rendering. Only host uploads and
// CUDA buffers need the two reusable upload textures.
class HdrRenderer {
public:
    explicit HdrRenderer(pl_gpu gpu) : gpu_(gpu), renderer_(pl_renderer_create(nullptr, gpu)) {}
    HdrRenderer(const HdrRenderer&) = delete;
    HdrRenderer& operator=(const HdrRenderer&) = delete;
    ~HdrRenderer() {
        retire(true);
        for (auto& texture : textures_) pl_tex_destroy(gpu_, &texture);
        pl_renderer_destroy(&renderer_);
    }

    bool draw_import(const NativeFrame& frame, const NativeOutput::Placement& placement, bool hlg,
                     const AVFrame& source, pl_frame& target) {
        if (!(gpu_->import_caps.tex & PL_HANDLE_DMA_BUF)) return false;
        retire(false);
        auto mapping = map_va_picture(source, frame.ten_bit);
        if (!mapping) return false;
        auto& current = imports_.emplace_back();
        current.picture = std::move(*mapping);
        for (int i = 0; i < 2; ++i) {
            const auto& plane = current.picture.planes[i];
            pl_tex_params params{};
            params.w = plane.width;
            params.h = plane.height;
            params.format = pl_find_fourcc(gpu_, plane.format);
            if (!params.format || !pl_fmt_has_modifier(params.format, plane.modifier)) break;
            params.sampleable = true;
            params.import_handle = PL_HANDLE_DMA_BUF;
            params.shared_mem.handle.fd = plane.fd;
            params.shared_mem.size = plane.size;
            params.shared_mem.offset = size_t(plane.offset);
            params.shared_mem.drm_format_mod = plane.modifier;
            params.shared_mem.stride_w = size_t(plane.pitch);
            current.textures[i] = pl_tex_create(gpu_, &params);
            if (!current.textures[i]) break;
        }
        if (!current.textures[1]) {
            for (auto& texture : current.textures) pl_tex_destroy(gpu_, &texture);
            imports_.pop_back();
            return false;
        }
        return draw(frame, placement, hlg, nullptr, nullptr, 0, 0, target, current.textures);
    }

    bool draw(const NativeFrame& frame, const NativeOutput::Placement& placement, bool hlg,
              const uint8_t* y, const uint8_t* uv, size_t y_stride, size_t uv_stride, pl_frame& target,
              const pl_tex* imported = nullptr, pl_buf buffer = nullptr, bool planar = false, bool sdr = false) {
        if (!renderer_) return false;
        pl_frame image{};
        image.num_planes = planar ? 3 : 2;
        image.color = sdr ? pl_color_space_srgb : pl_color_space_hdr10;
        if (hlg) image.color.transfer = PL_COLOR_TRC_HLG;
        if (!sdr && frame.primaries == NativeFrame::Primaries::p3) image.color.primaries = PL_COLOR_PRIM_DISPLAY_P3;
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
        image.repr.bits.bit_shift = frame.ten_bit && !planar ? 6 : 0;
        for (int i = 0; i < image.num_planes; ++i) {
            if (imported) {
                auto& plane = image.planes[i];
                plane.texture = imported[i];
                plane.components = planar ? 1 : i + 1;
                plane.component_mapping[0] = i;
                if (i && !planar) plane.component_mapping[1] = 2;
                continue;
            }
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
            if (buffer) {
                plane.buf = buffer;
                plane.buf_offset = i ? y_stride * size_t(frame.height) : 0;
            } else {
                plane.pixels = i ? uv : y;
            }
            if (!pl_upload_plane(gpu_, &image.planes[i], &textures_[i], &plane)) return false;
        }
        const auto rect = [](const std::array<int, 4>& a) -> pl_rect2df {
            return {float(a[0]), float(a[1]), float(a[0] + a[2]), float(a[1] + a[3])};
        };
        image.crop = rect(placement.source);
        target.crop = rect(placement.target);
        auto params = pl_render_fast_params;
        auto mapping = pl_color_map_default_params;
        if (!sdr && !pl_color_space_is_hdr(&target.color)) {
            // Match the fixed input peak and SDR white reported by Video Compare.
            image.color.hdr.max_luma = 1000.f;
            target.color.hdr.max_luma = 100.f;
            mapping.tone_mapping_function = &pl_tone_map_reinhard;
            params.color_map_params = &mapping;
        }
        return pl_render_image(renderer_, &image, &target, &params);
    }

private:
    struct Imported {
        DmaPicture picture;
        pl_tex textures[2]{};
    };
    std::deque<Imported> imports_;

    void retire(bool all) {
        while (!imports_.empty()) {
            auto& pair = imports_.front();
            if (pl_tex_poll(gpu_, pair.textures[0], 0) || pl_tex_poll(gpu_, pair.textures[1], 0)) {
                if (!all && imports_.size() < 2) break;
                pl_gpu_finish(gpu_);
            }
            for (auto& texture : pair.textures) pl_tex_destroy(gpu_, &texture);
            imports_.pop_front();
        }
    }

    pl_gpu gpu_;
    pl_renderer renderer_;
    pl_tex textures_[2]{};
};

}  // namespace vml::app
