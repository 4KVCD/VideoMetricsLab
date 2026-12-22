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
        if (!p.luma_only) {
            const auto *uv = reinterpret_cast<const uint16_t *>(src.uv + y * src.uv_pitch) + 2 * p.crop_x;
            for (size_t x = 0; x < width; ++x) {
                out[samples + x] = vt_sample12(uv[2 * x]);
                out[2 * samples + x] = vt_sample12(uv[2 * x + 1]);
            }
        }
        out += width;
    }
}
