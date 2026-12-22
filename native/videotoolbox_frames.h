// macOS VideoToolbox hardware decoding helpers for `software_frames` (`Engine::videotoolbox`):
// codec capability queries, pixel-format validation, and RAII `CVPixelBuffer` plane locking.
//
// Driven via FFmpeg's `videotoolbox` hwaccel in the same library as software decoding so both share
// libavcodec's process-wide log callback. VideoToolbox returns biplanar IOSurface `CVPixelBuffer`s
// (NV12/P010, NV16/P210, NV24/P410/P416) in unified memory, avoiding an extra GPU-to-CPU copy.

#pragma once

#include <CoreVideo/CoreVideo.h>
#include <VideoToolbox/VideoToolbox.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <optional>

#include "frame_queue.h"
#include "gpu_frames.h"

// Maps `decoder_abi.h` codec IDs to VideoToolbox `CMVideoCodecType` (0 for unsupported codecs or profile-split ProRes).
inline CMVideoCodecType vt_codec_type(int codec) {
    switch (codec) {
    case CODEC_H264: return kCMVideoCodecType_H264;
    case CODEC_HEVC: return kCMVideoCodecType_HEVC;
    case CODEC_VP9: return kCMVideoCodecType_VP9;  // Supported on Apple silicon.
    case CODEC_AV1: return kCMVideoCodecType_AV1;  // Supported on M3 and later.
    default: return 0;
    }
}

// Returns true if this Mac's hardware decodes `codec` (registering supplemental VP9/AV1 decoders first
// so `VTIsHardwareDecodeSupported` recognizes them; ProRes checks all four 4:2:2 profiles).
inline bool vt_hardware_decodes(int codec) {
    static std::once_flag registered;
    std::call_once(registered, [] {
        VTRegisterSupplementalVideoDecoderIfAvailable(kCMVideoCodecType_VP9);
        VTRegisterSupplementalVideoDecoderIfAvailable(kCMVideoCodecType_AV1);
    });
    if (codec == CODEC_PRORES) {
        return VTIsHardwareDecodeSupported(kCMVideoCodecType_AppleProRes422Proxy) &&
               VTIsHardwareDecodeSupported(kCMVideoCodecType_AppleProRes422LT) &&
               VTIsHardwareDecodeSupported(kCMVideoCodecType_AppleProRes422) &&
               VTIsHardwareDecodeSupported(kCMVideoCodecType_AppleProRes422HQ);
    }
    const CMVideoCodecType type = vt_codec_type(codec);
    return type != 0 && VTIsHardwareDecodeSupported(type);
}

// Expected video-range and full-range biplanar `CVPixelBuffer` formats for a chroma layout and bit depth.
struct VtFormats {
    OSType video_range, full_range;
};
inline VtFormats vt_formats(int chroma, int bit_depth) {
    if (chroma == CHROMA_444 && bit_depth == 12)
        return {kCVPixelFormatType_444YpCbCr16BiPlanarVideoRange, kCVPixelFormatType_444YpCbCr16BiPlanarVideoRange};
    const bool deep = bit_depth > 8;
    if (chroma == CHROMA_444)
        return deep ? VtFormats{kCVPixelFormatType_444YpCbCr10BiPlanarVideoRange,
                                kCVPixelFormatType_444YpCbCr10BiPlanarFullRange}
                    : VtFormats{kCVPixelFormatType_444YpCbCr8BiPlanarVideoRange,
                                kCVPixelFormatType_444YpCbCr8BiPlanarFullRange};
    if (chroma == CHROMA_422)
        return deep ? VtFormats{kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange,
                                kCVPixelFormatType_422YpCbCr10BiPlanarFullRange}
                    : VtFormats{kCVPixelFormatType_422YpCbCr8BiPlanarVideoRange,
                                kCVPixelFormatType_422YpCbCr8BiPlanarFullRange};
    return deep ? VtFormats{kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
                            kCVPixelFormatType_420YpCbCr10BiPlanarFullRange}
                : VtFormats{kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
                            kCVPixelFormatType_420YpCbCr8BiPlanarFullRange};
}

// Validates a VideoToolbox `CVPixelBuffer` against expected format, dimensions, and (for 4:2:0) matching plane pitches.
inline std::optional<Failure> vt_picture_wrong(CVPixelBufferRef buffer, const Params &p, int chroma) {
    const OSType format = CVPixelBufferGetPixelFormatType(buffer);
    // ProRes with alpha uses a single packed AY'CbCr surface, not two planes.
    if (format == kCVPixelFormatType_4444AYpCbCr16 && p.shift == 4 && p.bit_depth == 12 &&
        p.codec == CODEC_PRORES && chroma == CHROMA_444) {
        if (CVPixelBufferIsPlanar(buffer) || CVPixelBufferGetWidth(buffer) != static_cast<size_t>(p.width) ||
            CVPixelBufferGetHeight(buffer) != static_cast<size_t>(p.height) ||
            CVPixelBufferGetBytesPerRow(buffer) < static_cast<size_t>(p.width) * 8 ||
            (CVPixelBufferGetBytesPerRow(buffer) & 1))
            return Failure{FAILURE_OTHER, "invalid packed VideoToolbox ProRes picture"};
        return std::nullopt;
    }
    const VtFormats expected = vt_formats(chroma, p.bit_depth);
    if ((format != expected.video_range && format != expected.full_range) || CVPixelBufferGetPlaneCount(buffer) != 2) {
        char text[200];
        snprintf(text, sizeof text, "a picture is not %s at the video's depth (VideoToolbox's format %c%c%c%c)",
                 chroma == CHROMA_444   ? "4:4:4"
                 : chroma == CHROMA_422 ? "4:2:2"
                                        : "4:2:0",
                 static_cast<char>(format >> 24), static_cast<char>(format >> 16), static_cast<char>(format >> 8),
                 static_cast<char>(format));
        return Failure{FAILURE_OTHER, text};
    }
    const size_t width = CVPixelBufferGetWidthOfPlane(buffer, 0), height = CVPixelBufferGetHeightOfPlane(buffer, 0);
    if (width != static_cast<size_t>(p.width) || height != static_cast<size_t>(p.height) ||
        CVPixelBufferGetWidthOfPlane(buffer, 1) != static_cast<size_t>(chroma_columns(p.width, chroma)) ||
        CVPixelBufferGetHeightOfPlane(buffer, 1) != static_cast<size_t>(chroma_rows(p.height, chroma))) {
        return wrong_size(static_cast<int>(width), static_cast<int>(height), p);
    }
    if (chroma == CHROMA_420 &&
        CVPixelBufferGetBytesPerRowOfPlane(buffer, 0) != CVPixelBufferGetBytesPerRowOfPlane(buffer, 1)) {
        return Failure{FAILURE_OTHER, "a picture's planes have different pitches"};
    }
    return std::nullopt;
}

// Failure message when `VtPlanes` cannot lock a `CVPixelBuffer`.
inline constexpr const char *VT_UNREADABLE = "a picture of VideoToolbox's could not be read";

// RAII read-only lock exposing a biplanar `CVPixelBuffer`'s luma (`y`) and interleaved chroma (`uv`) planes.
// 10-bit surfaces store samples in the upper 10 bits of each 16-bit word.
class VtPlanes {
public:
    explicit VtPlanes(CVPixelBufferRef buffer) : buffer_(buffer) {
        locked_ = CVPixelBufferLockBaseAddress(buffer_, kCVPixelBufferLock_ReadOnly) == kCVReturnSuccess;
        if (locked_ && CVPixelBufferGetPixelFormatType(buffer_) == kCVPixelFormatType_4444AYpCbCr16) {
            packed = static_cast<const uint8_t *>(CVPixelBufferGetBaseAddress(buffer_));
            pitch = CVPixelBufferGetBytesPerRow(buffer_);
        } else if (locked_) {
            y = static_cast<const uint8_t *>(CVPixelBufferGetBaseAddressOfPlane(buffer_, 0));
            uv = static_cast<const uint8_t *>(CVPixelBufferGetBaseAddressOfPlane(buffer_, 1));
            pitch = CVPixelBufferGetBytesPerRowOfPlane(buffer_, 0);
            uv_pitch = CVPixelBufferGetBytesPerRowOfPlane(buffer_, 1);
        }
    }
    ~VtPlanes() {
        if (locked_) CVPixelBufferUnlockBaseAddress(buffer_, kCVPixelBufferLock_ReadOnly);
    }
    VtPlanes(const VtPlanes &) = delete;
    VtPlanes &operator=(const VtPlanes &) = delete;

    bool ok() const { return locked_ && (packed || (y && uv)); }

    const uint8_t *packed = nullptr;
    const uint8_t *y = nullptr;
    const uint8_t *uv = nullptr;
    size_t pitch = 0, uv_pitch = 0;

private:
    CVPixelBufferRef buffer_;
    bool locked_ = false;
};

extern "C" {
#include "libswscale/swscale.h"
}

inline void vt_pack12(const Params &p, const VtPlanes &src, uint16_t *out);

// Load only the scaler beside the already verified bundled libavutil.
// No lookup on PATH and no dependency for plain luma downloads.
class AppleScale12 {
    struct Api {
        decltype(&::sws_alloc_context) allocate = nullptr;
        decltype(&::sws_scale_frame) convert_frame = nullptr;
        decltype(&::sws_getContext) create = nullptr;
        decltype(&::sws_scale) scale = nullptr;
        decltype(&::sws_free_context) release = nullptr;

        Api() {
            Dl_info where{};
            if (!dladdr(reinterpret_cast<const void *>(g_av.avutil_version), &where) || !where.dli_fname) return;
            const std::string path(where.dli_fname);
            if (path.empty() || path.front() != '/') return;
            const auto file = path.substr(0, path.rfind('/') + 1) + "libswscale.10.dylib";
            void *library = dlopen(file.c_str(), RTLD_LOCAL | RTLD_LAZY);
            if (!library) return;
            std::string missing;
            bind(library, allocate, "sws_alloc_context", missing);
            bind(library, convert_frame, "sws_scale_frame", missing);
            bind(library, create, "sws_getContext", missing);
            bind(library, scale, "sws_scale", missing);
            bind(library, release, "sws_free_context", missing);
        }
    };
    static const Api &api() {
        static const Api functions;
        return functions;
    }
    SwsContext *parallel = nullptr;
    AVFrame *source = nullptr;
    AVFrame *target = nullptr;

    // The two videos already download in parallel. Let swscale split the
    // heavier 4:4:4 conversion internally, retaining its filter boundaries.
    bool convert_rows(AVPixelFormat fmt, int w, int h, const uint8_t **in, const int *lines,
                      uint8_t **out, const int *strides) {
        const auto &lib = api();
        if (!parallel) {
            parallel = lib.allocate();
            if (!parallel) return false;
            parallel->threads = 2;
            parallel->flags = SWS_BICUBIC;
            parallel->backends = SWS_BACKEND_LEGACY;
        }
        if (!source) source = g_av.av_frame_alloc();
        if (!target) target = g_av.av_frame_alloc();
        if (!source || !target) return false;
        source->width = target->width = w;
        source->height = target->height = h;
        source->format = fmt;
        target->format = AV_PIX_FMT_YUV420P12LE;
        for (int i = 0; i < 3; ++i) {
            source->data[i] = const_cast<uint8_t *>(in[i]);
            source->linesize[i] = lines[i];
            target->data[i] = out[i];
            target->linesize[i] = strides[i];
        }
        return lib.convert_frame(parallel, target, source) >= 0;
    }

    SwsContext *convert = nullptr;
    SwsContext *resize = nullptr;
    AVPixelFormat input = AV_PIX_FMT_NONE;
    std::vector<uint8_t> planar, resized;

    // Allow padding for vector stores, then copy just the visible samples.
    static int pitch(int columns) { return (columns * 2 + 63) & ~63; }
    static void storage(std::vector<uint8_t> &bytes, uint8_t **planes, int *stride, int w, int h) {
        const size_t y = size_t(pitch(w)) * h;
        const size_t uv = size_t(pitch((w + 1) / 2)) * ((h + 1) / 2);
        bytes.resize(y + 2 * uv + 64);
        planes[0] = bytes.data();
        planes[1] = planes[0] + y;
        planes[2] = planes[1] + uv;
        stride[0] = pitch(w);
        stride[1] = stride[2] = pitch((w + 1) / 2);
    }

public:
    ~AppleScale12() {
        if (parallel) api().release(&parallel);
        if (source) g_av.av_frame_free(&source);
        if (target) g_av.av_frame_free(&target);
        if (convert) api().release(&convert);
        if (resize) api().release(&resize);
    }

    bool read(const Params &p, const VtPlanes &src, uint8_t *out) {
        const auto &lib = api();
        if (!lib.create || !lib.scale || !lib.release) return false;
        const AVPixelFormat fmt = src.packed ? AV_PIX_FMT_AYUV64LE : AV_PIX_FMT_P416LE;
        const int w = p.crop_w, h = p.crop_h, ow = out_width(p), oh = out_height(p);
        if (p.luma_only) {
            // Skip chroma resampling entirely for a luma-only resize.
            if (!resize) {
                constexpr int flags[] = {SWS_BILINEAR, SWS_BICUBIC, SWS_LANCZOS, SWS_SPLINE};
                resize = lib.create(w, h, AV_PIX_FMT_GRAY12LE, ow, oh, AV_PIX_FMT_GRAY12LE,
                                    flags[p.scaler], nullptr, nullptr, nullptr);
            }
            planar.resize(size_t(w) * h * 2 + 64);
            resized.resize(size_t(pitch(ow)) * oh + 64);
            vt_pack12(p, src, reinterpret_cast<uint16_t *>(planar.data()));
            const uint8_t *in[4] = {planar.data()};
            uint8_t *dest[4] = {resized.data()};
            const int lines[4] = {2 * w}, result[4] = {pitch(ow)};
            if (!resize || lib.scale(resize, in, lines, 0, h, dest, result) != oh) return false;
            for (int row = 0; row < oh; ++row)
                std::memcpy(out + size_t(row) * ow * 2, resized.data() + size_t(row) * pitch(ow), ow * 2);
            return true;
        }
        const bool split = !is_scaled(p) && w >= 1280 && h >= 720 && lib.allocate && lib.convert_frame;
        if (!split && !convert) {
            input = fmt;
            convert = lib.create(w, h, fmt, w, h, AV_PIX_FMT_YUV420P12LE, SWS_BICUBIC, nullptr, nullptr, nullptr);
        }
        if (!split && (!convert || input != fmt)) return false;
        const size_t y = p.crop_y, x = p.crop_x;
        const uint8_t *in[4] = {src.packed ? src.packed + y * src.pitch + x * 8 : src.y + y * src.pitch + x * 2,
                                src.packed ? nullptr : src.uv + y * src.uv_pitch + x * 4};
        const int lines[4] = {int(src.pitch), int(src.uv_pitch)};
        uint8_t *planes[4]{};
        int strides[4]{};
        // Aligned, full rows need no staging or second copy.
        if (!is_scaled(p) && w % 64 == 0 && h % 2 == 0 && reinterpret_cast<uintptr_t>(out) % 16 == 0) {
            planes[0] = out;
            planes[1] = out + size_t(w) * h * 2;
            planes[2] = planes[1] + size_t(w) * h / 2;
            strides[0] = w * 2;
            strides[1] = strides[2] = w;
            if (split) return convert_rows(fmt, w, h, in, lines, planes, strides);
            return lib.scale(convert, in, lines, 0, h, planes, strides) == h;
        }
        storage(planar, planes, strides, w, h);
        if (split) {
            if (!convert_rows(fmt, w, h, in, lines, planes, strides)) return false;
        } else if (lib.scale(convert, in, lines, 0, h, planes, strides) != h) return false;
        // FFmpeg applies the requested resize after conversion to the analysis format.
        if (is_scaled(p)) {
            constexpr int flags[] = {SWS_BILINEAR, SWS_BICUBIC, SWS_LANCZOS, SWS_SPLINE};
            if (!resize)
                resize = lib.create(w, h, AV_PIX_FMT_YUV420P12LE, ow, oh, AV_PIX_FMT_YUV420P12LE,
                                    flags[p.scaler], nullptr, nullptr, nullptr);
            const uint8_t *before[4] = {planes[0], planes[1], planes[2]};
            const int before_stride[4] = {strides[0], strides[1], strides[2]};
            storage(resized, planes, strides, ow, oh);
            if (!resize || lib.scale(resize, before, before_stride, 0, h, planes, strides) != oh) return false;
        }
        for (int c = 0; c < 3; ++c) {
            const int bytes = 2 * (c ? (ow + 1) / 2 : ow);
            for (int row = 0; row < (c ? (oh + 1) / 2 : oh); ++row) {
                std::memcpy(out, planes[c] + size_t(row) * strides[c], bytes);
                out += bytes;
            }
        }
        return true;
    }
};

// Match FFmpeg's P416 -> planar 12-bit rounding, including saturated whites.
// A 10-bit P010 partner already has six zero low bits. NV12 widens by four.
inline uint16_t vt_sample12(uint16_t word) {
    return static_cast<uint16_t>(std::min((word + 8) >> 4, 4095));
}

// Directly pack the scorer's planes. VMAF reads only Y. Standalone Vship
// reads all three planes at native 4:4:4 resolution, with a separate UV pitch.
inline void vt_pack12(const Params &p, const VtPlanes &src, uint16_t *out) {
    const size_t width = p.crop_w, samples = width * p.crop_h;
    for (int row = 0; row < p.crop_h; ++row) {
        const size_t y = p.crop_y + row;
        if (src.packed) {
            // y416 stores little-endian 16-bit A, Y, Cb, Cr. Match the
            // software metrics by comparing color without compositing alpha.
            const auto *ayuv = reinterpret_cast<const uint16_t *>(src.packed + y * src.pitch) + 4 * p.crop_x;
            for (size_t x = 0; x < width; ++x) out[x] = vt_sample12(ayuv[4 * x + 1]);
            if (!p.luma_only) {
                for (size_t x = 0; x < width; ++x) {
                    out[samples + x] = vt_sample12(ayuv[4 * x + 2]);
                    out[2 * samples + x] = vt_sample12(ayuv[4 * x + 3]);
                }
            }
            out += width;
            continue;
        }
        const auto *line = src.y + y * src.pitch;
        if (p.bit_depth == 8) {
            for (size_t x = 0; x < width; ++x) out[x] = static_cast<uint16_t>(line[p.crop_x + x] << 4);
        } else {
            const auto *luma = reinterpret_cast<const uint16_t *>(line) + p.crop_x;
            for (size_t x = 0; x < width; ++x) out[x] = vt_sample12(luma[x]);
        }
        if (!p.luma_only && p.bit_depth < 12 && row % 2 == 0) {
            // NV12 and P010 already have the desired chroma sampling.
            const uint8_t *line_uv = src.uv + (y / 2) * src.uv_pitch;
            // The locked input and the two planar output rows are disjoint.
            auto * __restrict u = out - row * width + samples + size_t(row / 2) * (width / 2);
            auto * __restrict v = out - row * width + samples + samples / 4 + size_t(row / 2) * (width / 2);
            if (p.bit_depth == 8) {
                const uint8_t * __restrict uv = line_uv + p.crop_x;
                for (size_t i = 0; i < width / 2; ++i) {
                    u[i] = uv[2 * i] << 4;
                    v[i] = uv[2 * i + 1] << 4;
                }
            } else {
                const auto *uv = reinterpret_cast<const uint16_t *>(line_uv) + p.crop_x;
                for (size_t i = 0; i < width / 2; ++i) {
                    u[i] = vt_sample12(uv[2 * i]);
                    v[i] = vt_sample12(uv[2 * i + 1]);
                }
            }
        } else if (!p.luma_only && p.bit_depth == 12) {
            const auto *uv = reinterpret_cast<const uint16_t *>(src.uv + y * src.uv_pitch) + 2 * p.crop_x;
            for (size_t x = 0; x < width; ++x) {
                out[samples + x] = vt_sample12(uv[2 * x]);
                out[2 * samples + x] = vt_sample12(uv[2 * x + 1]);
            }
        }
        out += width;
    }
}
