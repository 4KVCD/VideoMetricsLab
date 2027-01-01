#include "native_surfaces.h"

#include <utility>

#include "native_codec.h"
#include "native_device.h"
#include "vml/native_playback.h"
#include "vml/pixel_layout.h"
#include "yuv_upload.h"

namespace vml::app {

bool NativeCodec::supports(const AVCodec* codec) const {
    for (int index = 0;; ++index) {
        const AVCodecHWConfig* config = avcodec_get_hw_config(codec, index);
        if (config == nullptr) {
            return false;
        }
        if (config->device_type == type && config->pix_fmt == format &&
            (config->methods & AV_CODEC_HW_CONFIG_METHOD_HW_DEVICE_CTX) != 0) {
            return true;
        }
    }
}

bool supported_prores(AVPixelFormat format) {
    // Playback checks the decoded layout. Stream and device eligibility are checked separately.
    const char* pixel = av_get_pix_fmt_name(format);
    const auto* layout = pixel ? planar_layout(pixel) : nullptr;
    return layout && layout->prores_surface();
}

bool NativeSurfaces::prepare(NativeDevice& device, const AVFrame& source, NativeFrame& frame,
                             const std::optional<CropBox>& crop, const std::optional<Size>& target) {
#ifdef __linux__
    // A cloned AVVkFrame holds the image pool lease through pause and redraw.
    if (source.format == AV_PIX_FMT_VULKAN && source.hw_frames_ctx &&
        !source.crop_top && !source.crop_bottom && !source.crop_left && !source.crop_right) {
        const auto* fc = reinterpret_cast<const AVHWFramesContext*>(source.hw_frames_ctx->data);
        frame.width = source.width;
        frame.height = source.height;
        frame.ten_bit = fc->sw_format != AV_PIX_FMT_YUV420P;
        const auto colour = upload_colour(source);
        frame.matrix = colour.matrix;
        frame.full_range = colour.full_range;
        return upload(device, &source, frame);
    }
    // Transfer on the decoder thread. Preserve metadata that transfer_data
    // does not copy, then use the same range, depth and conversion as CPU video.
    const bool direct = (source.format == AV_PIX_FMT_VAAPI && device.va_presenters.load() > 0) ||
                        (source.format == AV_PIX_FMT_CUDA && device.cuda_presenters.load() > 0);
    if (source.hw_frames_ctx && direct &&
        source.width % 2 == 0 && source.height % 2 == 0 && !source.crop_top && !source.crop_bottom &&
        !source.crop_left && !source.crop_right) {
        const auto* frames = reinterpret_cast<const AVHWFramesContext*>(source.hw_frames_ctx->data);
        if (frames->sw_format == AV_PIX_FMT_NV12 || frames->sw_format == AV_PIX_FMT_P010LE) {
            frame.width = source.width;
            frame.height = source.height;
            frame.ten_bit = frames->sw_format == AV_PIX_FMT_P010LE;
            const auto colour = upload_colour(source);
            frame.matrix = colour.matrix;
            frame.full_range = colour.full_range;
            return upload(device, &source, frame);
        }
    }
    if (source.hw_frames_ctx) {
        OwnedFrame picture(av_frame_alloc());
        if (!picture || av_hwframe_transfer_data(picture.get(), &source, 0) < 0 ||
            av_frame_copy_props(picture.get(), &source) < 0 || picture->hw_frames_ctx) return false;
        return prepare(device, *picture, frame, crop, target);
    }
#endif
    frame.width = source.width;
    frame.height = source.height;
    const auto colour = upload_colour(source);
    frame.matrix = colour.matrix;
    frame.full_range = colour.full_range;

    const auto format = static_cast<AVPixelFormat>(source.format);
    const AVPixFmtDescriptor* description = av_pix_fmt_desc_get(format);
    if (!description) {
        return false;
    }
    if (description->flags & AV_PIX_FMT_FLAG_HWACCEL) {
#ifdef __linux__
        return false;
#else
        // The clone leases the decoder slot. A texture reference alone cannot
        // stop FFmpeg from recycling the same slice for a newer frame.
        OwnedFrame owner(av_frame_clone(&source));
        if (!owner || !attach(std::move(owner), frame)) {
            return false;
        }
#endif
    } else {
        frame.ten_bit = description->comp[0].depth > 8;
        OwnedFrame converted;
        if (!is_420(format)) {
            converted = converted_to_420(converter_, source, frame.ten_bit, colour);
            if (!converted) {
                return false;
            }
        }
        if (!upload(device, converted ? converted.get() : &source, frame)) {
            return false;
        }
    }
    // Failed import requires a decoder retry. Failed scaling still leaves a
    // usable native-size picture, so stop trying for this stream.
#ifndef __linux__
    if (target && !scaling_failed_) {
        if (scale(device, frame, crop, *target)) {
            frame.width = target->first;
            frame.height = target->second;
            frame.prepared = true;
        } else {
            scaling_failed_ = true;
        }
    }
#endif
    return true;
}

}  // namespace vml::app
