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

NativeSurfaces::~NativeSurfaces() { sws_freeContext(converter_); }

bool NativeSurfaces::prepare(NativeDevice& device, const AVFrame& source, NativeFrame& frame,
                             const std::optional<CropBox>& crop, const std::optional<Size>& target) {
    frame.width = source.width;
    frame.height = source.height;
    const char* space = av_color_space_name(source.colorspace);
    frame.matrix = yuv_matrix_name(space != nullptr ? space : "", source.height);
    frame.full_range = source.color_range == AVCOL_RANGE_JPEG;

    const auto format = static_cast<AVPixelFormat>(source.format);
    const AVPixFmtDescriptor* description = av_pix_fmt_desc_get(format);
    if (!description) {
        return false;
    }
    if (description->flags & AV_PIX_FMT_FLAG_HWACCEL) {
        // The clone leases the decoder slot. A texture reference alone cannot
        // stop FFmpeg from recycling the same slice for a newer frame.
        OwnedFrame owner(av_frame_clone(&source));
        if (!owner || !attach(std::move(owner), frame)) {
            return false;
        }
    } else {
        frame.ten_bit = description->comp[0].depth > 8;
        OwnedFrame converted;
        if (!is_420(format)) {
            converted = converted_to_420(converter_, &source, frame.ten_bit);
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
    if (target && !scaling_failed_) {
        if (scale(device, frame, crop, *target)) {
            frame.width = target->first;
            frame.height = target->second;
            frame.prepared = true;
        } else {
            scaling_failed_ = true;
        }
    }
    return true;
}

}  // namespace vml::app
