#include "native_surfaces.h"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <map>
#include <mutex>
#include <utility>

#include "native_codec.h"
#include "native_device.h"
#include "yuv_upload.h"

namespace vml::app {
namespace {

// Compute HEVC MaxDpbSize from level and coded picture size (H.265 Annex A.4.2),
// defaulting to the standard maximum (16) if level is unknown or exceeded.
int hevc_buffered_pictures(const AVCodecContext& context) {
    // MaxLumaPs (Table A.8) keyed by general_level_idc (30 * level).
    static const std::map<int, long long> max_luma_samples{
        {30, 36864},     {60, 122880},    {63, 245760},    {90, 552960},    {93, 983040},
        {120, 2228224},  {123, 2228224},  {150, 8912896},  {153, 8912896},  {156, 8912896},
        {180, 35651584}, {183, 35651584}, {186, 35651584},
    };
    const auto level = max_luma_samples.find(context.level);
    const long long picture = static_cast<long long>(context.coded_width) * context.coded_height;
    if (level == max_luma_samples.end() || picture > level->second) {
        return 16;
    }
    const long long most = level->second;
    const int buffers = context.profile == AV_PROFILE_HEVC_SCC ? 7 : 6;  // maxDpbPicBuf
    if (picture <= most / 4) {
        return std::min(4 * buffers, 16);
    }
    if (picture <= most / 2) {
        return std::min(2 * buffers, 16);
    }
    if (picture <= 3 * most / 4) {
        return std::min(4 * buffers / 3, 16);
    }
    return buffers;
}

// Tight surface count (DPB + 1 active decode surface) for HEVC and AV1;
// returns nullopt for other codecs so FFmpeg uses its own conservative pool.
std::optional<int> decoder_surfaces(const AVCodecContext& context) {
    switch (context.codec_id) {
    case AV_CODEC_ID_HEVC:
        return 1 + hevc_buffered_pictures(context);
    case AV_CODEC_ID_AV1:
        return 1 + 8;
    default:
        return std::nullopt;
    }
}

// Pre-allocate a D3D11 surface pool of `surfaces` frames on `context`.
void make_pool(AVCodecContext* context, int surfaces) {
    AVBufferRef* frames = nullptr;
    if (avcodec_get_hw_frames_parameters(context, context->hw_device_ctx, AV_PIX_FMT_D3D11, &frames) < 0) {
        return;
    }
    reinterpret_cast<AVHWFramesContext*>(frames->data)->initial_pool_size = surfaces;
    if (av_hwframe_ctx_init(frames) < 0) {
        av_buffer_unref(&frames);
        return;
    }
    av_buffer_unref(&context->hw_frames_ctx);
    context->hw_frames_ctx = frames;
}

// FFmpeg get_format callback: select D3D11VA (sizing the surface pool tightly
// for HEVC/AV1), or return AV_PIX_FMT_NONE to trigger software fallback.
AVPixelFormat direct3d_format(AVCodecContext* context, const AVPixelFormat* formats) {
    for (const AVPixelFormat* format = formats; *format != AV_PIX_FMT_NONE; ++format) {
        if (*format == AV_PIX_FMT_D3D11) {
            if (const std::optional<int> used = decoder_surfaces(*context)) {
                make_pool(context, *used + held_frames);
            }
            return *format;
        }
    }
    return AV_PIX_FMT_NONE;
}

}  // namespace

const NativeCodec& native_codec(const AVBufferRef&) {
    static constexpr NativeCodec decoder{AV_HWDEVICE_TYPE_D3D11VA, AV_PIX_FMT_D3D11, "d3d11va", "Direct3D 11",
                                          "FFmpeg D3D11", direct3d_format};
    return decoder;
}

bool NativeSurfaces::attach(std::shared_ptr<AVFrame> owner, NativeFrame& made) {
    if (owner->format != AV_PIX_FMT_D3D11 || !owner->hw_frames_ctx || !owner->data[0]) {
        return false;
    }
    const auto* frames = reinterpret_cast<const AVHWFramesContext*>(owner->hw_frames_ctx->data);
    made.ten_bit = frames->sw_format == AV_PIX_FMT_P010LE;
    made.subresource = static_cast<unsigned>(reinterpret_cast<std::intptr_t>(owner->data[1]));
    auto* texture = reinterpret_cast<ID3D11Texture2D*>(owner->data[0]);
    made.surface = std::shared_ptr<NativeSurface>(std::move(owner), texture);
    return true;
}

bool NativeSurfaces::upload(NativeDevice& device, const AVFrame* picture, NativeFrame& made) {
    // Only the backing allocation is padded. The visible size stays exact.
    const int width = (made.width + 1) & ~1;
    const int height = (made.height + 1) & ~1;
    const DXGI_FORMAT format = made.ten_bit ? DXGI_FORMAT_P010 : DXGI_FORMAT_NV12;
    ID3D11Device* gpu = device.device();
    if (!uploads_) {
        uploads_ = std::make_shared<UploadTextures>(gpu);
    }
    if (!ensure_texture(gpu, staging_, static_cast<UINT>(width), static_cast<UINT>(height), format,
                        D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_WRITE)) {
        return false;
    }
    std::shared_ptr<ID3D11Texture2D> texture = uploads_->take(width, height, format);
    if (!texture) {
        return false;
    }
    {
        const std::lock_guard lock(device.lock());
        ID3D11DeviceContext* context = device.context();
        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (FAILED(context->Map(staging_.Get(), 0, D3D11_MAP_WRITE, 0, &mapped))) {
            return false;
        }
        auto* luma = static_cast<std::uint8_t*>(mapped.pData);
        // Chroma plane immediately follows luma with the same RowPitch.
        const bool written = write_planes(
            picture, luma, luma + static_cast<std::size_t>(mapped.RowPitch) * static_cast<std::size_t>(height),
            mapped.RowPitch, mapped.RowPitch);
        context->Unmap(staging_.Get(), 0);
        if (!written) {
            return false;
        }
        context->CopyResource(texture.get(), staging_.Get());
    }
    made.surface = std::move(texture);
    return true;
}

bool NativeSurfaces::scale(NativeDevice& device, NativeFrame& made, const std::optional<CropBox>& crop, Size target) {
    const std::lock_guard lock(device.lock());
    try {
        D3D11_TEXTURE2D_DESC description{};
        made.surface->GetDesc(&description);
        const RECT area = crop ? RECT{crop->x, crop->y, crop->x + crop->w, crop->y + crop->h}
                               : RECT{0, 0, made.width, made.height};
        // Round visible dimensions up to even NV12/P010 size (padded via fill_odd_edges).
        const Size picture{std::min(static_cast<int>(description.Width), (made.width + 1) & ~1),
                           std::min(static_cast<int>(description.Height), (made.height + 1) & ~1)};
        if (downscaler_ && !downscaler_->fits(picture, area, description.Format)) {
            downscaler_.reset();  // Stream resolution or bit depth changed.
        }
        if (!downscaler_) {
            downscaler_ =
                std::make_unique<Downscaler>(device.device(), device.context(), picture, area,
                                             target, description.Format);
        }
        auto scaled = downscaler_->scale(made.surface.get(), made.subresource);
        if (!scaled) {
            return false;
        }
        made.surface = std::move(scaled);
        made.subresource = 0;
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

SurfaceFormat surface_format(const NativeFrame& frame) {
    return {frame.ten_bit ? QStringLiteral("P010_10LE") : QStringLiteral("NV12"), QStringLiteral("D3D11Memory")};
}

}  // namespace vml::app
