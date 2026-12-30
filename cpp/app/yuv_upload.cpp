#include "yuv_upload.h"

#include <cstring>

#include "vml/native_playback.h"

namespace vml::app {

namespace {

void copy_rows(std::uint8_t* target, std::size_t target_pitch, const std::uint8_t* source, std::ptrdiff_t source_pitch,
               std::size_t bytes, int rows) {
    for (int row = 0; row < rows; ++row) {
        std::memcpy(target + target_pitch * static_cast<std::size_t>(row), source + source_pitch * row, bytes);
    }
}

bool copy_planes(const AVFrame* frame, std::uint8_t* luma, std::uint8_t* chroma, std::size_t pitch,
                 std::size_t chroma_pitch) {
    const int width = frame->width;
    const int height = frame->height;
    const int chroma_width = (width + 1) / 2;
    const int chroma_height = (height + 1) / 2;
    const auto format = static_cast<AVPixelFormat>(frame->format);
    if (format == AV_PIX_FMT_NV12 || format == AV_PIX_FMT_P010LE) {
        const std::size_t sample = format == AV_PIX_FMT_NV12 ? 1 : 2;
        copy_rows(luma, pitch, frame->data[0], frame->linesize[0], sample * width, height);
        copy_rows(chroma, chroma_pitch, frame->data[1], frame->linesize[1], sample * 2 * chroma_width, chroma_height);
        return true;
    }
    if (format == AV_PIX_FMT_YUV420P || format == AV_PIX_FMT_YUVJ420P) {
        copy_rows(luma, pitch, frame->data[0], frame->linesize[0], width, height);
        for (int row = 0; row < chroma_height; ++row) {
            std::uint8_t* out = chroma + chroma_pitch * static_cast<std::size_t>(row);
            const std::uint8_t* u = frame->data[1] + static_cast<std::ptrdiff_t>(frame->linesize[1]) * row;
            const std::uint8_t* v = frame->data[2] + static_cast<std::ptrdiff_t>(frame->linesize[2]) * row;
            for (int x = 0; x < chroma_width; ++x) {
                out[2 * x] = u[x];
                out[2 * x + 1] = v[x];
            }
        }
        return true;
    }
    if (format == AV_PIX_FMT_YUV420P10LE) {
        // P010 stores 10-bit samples in the upper 10 bits of each 16-bit word.
        for (int row = 0; row < height; ++row) {
            auto* out = reinterpret_cast<std::uint16_t*>(luma + pitch * static_cast<std::size_t>(row));
            const auto* in = reinterpret_cast<const std::uint16_t*>(
                frame->data[0] + static_cast<std::ptrdiff_t>(frame->linesize[0]) * row);
            for (int x = 0; x < width; ++x) {
                out[x] = static_cast<std::uint16_t>(in[x] << 6);
            }
        }
        for (int row = 0; row < chroma_height; ++row) {
            auto* out = reinterpret_cast<std::uint16_t*>(chroma + chroma_pitch * static_cast<std::size_t>(row));
            const auto* u = reinterpret_cast<const std::uint16_t*>(
                frame->data[1] + static_cast<std::ptrdiff_t>(frame->linesize[1]) * row);
            const auto* v = reinterpret_cast<const std::uint16_t*>(
                frame->data[2] + static_cast<std::ptrdiff_t>(frame->linesize[2]) * row);
            for (int x = 0; x < chroma_width; ++x) {
                out[2 * x] = static_cast<std::uint16_t>(u[x] << 6);
                out[2 * x + 1] = static_cast<std::uint16_t>(v[x] << 6);
            }
        }
        return true;
    }
    return false;
}

}  // namespace

bool write_planes(const AVFrame* frame, std::uint8_t* luma, std::uint8_t* chroma, std::size_t pitch,
                  std::size_t chroma_pitch) {
    if (!copy_planes(frame, luma, chroma, pitch, chroma_pitch)) {
        return false;
    }
    const auto format = static_cast<AVPixelFormat>(frame->format);
    const std::size_t sample = format == AV_PIX_FMT_P010LE || format == AV_PIX_FMT_YUV420P10LE ? 2 : 1;
    fill_odd_edges(luma, pitch, frame->width, frame->height, sample);
    return true;
}

bool is_420(AVPixelFormat format) {
    return format == AV_PIX_FMT_NV12 || format == AV_PIX_FMT_P010LE || format == AV_PIX_FMT_YUV420P ||
           format == AV_PIX_FMT_YUVJ420P || format == AV_PIX_FMT_YUV420P10LE;
}

UploadColour upload_colour(const AVFrame& source) {
    const char* space = av_color_space_name(source.colorspace);
    const auto matrix = yuv_matrix_name(space ? space : "", source.height);
    // Older decoders may indicate full range only through the pixel format.
    const auto format = static_cast<AVPixelFormat>(source.format);
    const bool jpeg = format == AV_PIX_FMT_YUVJ420P || format == AV_PIX_FMT_YUVJ422P ||
                      format == AV_PIX_FMT_YUVJ444P || format == AV_PIX_FMT_YUVJ440P || format == AV_PIX_FMT_YUVJ411P;
    return {matrix, source.color_range == AVCOL_RANGE_JPEG || jpeg};
}

static AVColorSpace output_matrix(std::string_view matrix) {
    if (matrix == "bt709") {
        return AVCOL_SPC_BT709;
    }
    if (matrix == "bt2020") {
        return AVCOL_SPC_BT2020_NCL;
    }
    if (matrix == "smpte240m") {
        return AVCOL_SPC_SMPTE240M;
    }
    if (matrix == "fcc") {
        return AVCOL_SPC_FCC;
    }
    return AVCOL_SPC_SMPTE170M;
}

OwnedFrame converted_to_420(OwnedScaler& converter, const AVFrame& source, bool ten_bit, UploadColour colour) {
    if (!converter) {
        converter.reset(sws_alloc_context());
    }
    OwnedFrame converted(av_frame_alloc());
    if (!converter || !converted) {
        return {};
    }
    converted->format = ten_bit ? AV_PIX_FMT_P010LE : AV_PIX_FMT_NV12;
    converted->width = source.width;
    converted->height = source.height;
    converted->color_range = colour.full_range ? AVCOL_RANGE_JPEG : AVCOL_RANGE_MPEG;
    converted->colorspace = output_matrix(colour.matrix);
    converted->color_primaries = source.color_primaries;
    converted->color_trc = source.color_trc;
    // The dynamic API reuses the scaler while respecting changes in frame
    // colour metadata even when the pixel format and dimensions stay fixed.
    if (sws_scale_frame(converter.get(), converted.get(), &source) < 0) {
        return {};
    }
    return converted;
}

void fill_odd_edges(std::uint8_t* luma, std::size_t pitch, int width, int height, std::size_t sample) {
    if (width <= 0 || height <= 0) {
        return;
    }
    if (width % 2 != 0) {
        const std::size_t last = sample * static_cast<std::size_t>(width - 1);
        for (int row = 0; row < height; ++row) {
            std::uint8_t* line = luma + pitch * static_cast<std::size_t>(row);
            std::memcpy(line + last + sample, line + last, sample);
        }
    }
    if (height % 2 != 0) {
        // Runs after column padding so the bottom-right corner is also duplicated.
        std::memcpy(luma + pitch * static_cast<std::size_t>(height),
                    luma + pitch * static_cast<std::size_t>(height - 1),
                    sample * static_cast<std::size_t>((width + 1) & ~1));
    }
}

}  // namespace vml::app
