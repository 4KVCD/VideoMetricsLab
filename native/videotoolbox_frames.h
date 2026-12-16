// VideoToolbox's part of the software decoder library on macOS
// (software/decoder.h's Engine::videotoolbox): which codecs the Mac's
// hardware decodes, and the checks and locking of the pictures it makes.
//
// The pictures are decoded by FFmpeg's libavcodec with its videotoolbox
// hwaccel, in this process, as `ffmpeg -hwaccel videotoolbox` decodes them:
// libavcodec turns the stream's parameter sets into VideoToolbox's format
// description, hands the pictures back in display order, and asks
// VideoToolbox for pictures of the displayed size, with the stream's
// cropping applied (videotoolbox.c sets the buffers' width and height to
// the codec context's, the cropped size, and zeroes the frames' crop). Each
// picture is a CVPixelBuffer in IOSurface memory, of two planes (NV12 or P010;
// NV16, P210, NV24 or P410 of 4:2:2 and 4:4:4), which the CPU reads where it
// is: on a Mac's unified memory the download is the only copy.
//
// It is one library with the software decoder, not one of its own, as both
// drive the same libavcodec in the same process, and libavcodec's log
// callback, through which the decoders' errors are counted, is one for the
// process.

#pragma once

#include <CoreVideo/CoreVideo.h>
#include <VideoToolbox/VideoToolbox.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <optional>

#include "frame_queue.h"
#include "gpu_frames.h"

// VideoToolbox's codec type for a codec of decoder_abi.h; 0 for one it is
// not asked for (the app's GPU decoders take H.264, HEVC and AV1; Apple's
// takes VP9 too), or that has one for each profile (ProRes).
inline CMVideoCodecType vt_codec_type(int codec) {
    switch (codec) {
    case CODEC_H264: return kCMVideoCodecType_H264;
    case CODEC_HEVC: return kCMVideoCodecType_HEVC;
    case CODEC_VP9: return kCMVideoCodecType_VP9;  // Apple silicon decodes it
    case CODEC_AV1: return kCMVideoCodecType_AV1;  // M3 and later decode it
    default: return 0;
    }
}

// Whether this Mac's hardware decodes `codec`. VP9's and AV1's decoders are
// supplemental ones, which VTIsHardwareDecodeSupported knows only once they
// are registered; libavcodec registers them when it starts decoding, after
// this check, so they are registered here first (as the app's
// codecs_this_mac_decodes does). ProRes's four 4:2:2 profiles are decoded by
// the Macs with a ProRes engine (not a plain M1), known without registering.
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

// VideoToolbox's two-plane pixel formats of a ChromaFormat and depth: the samples are the same in both.
struct VtFormats {
    OSType video_range, full_range;
};
inline VtFormats vt_formats(int chroma, int bit_depth) {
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

// What is wrong with a picture VideoToolbox made for a video of `p` and
// ChromaFormat `chroma`, or nothing. Each check keeps a picture from being
// scored as something it is not: another size (scaled, or cropped otherwise
// than the stream says), another depth, or another chroma format. The range
// (video or full) is the stream's, and the samples are the same either way.
// 4:2:0's download copies both planes with one pitch (gpu_frames.h's
// convert_frame), which VideoToolbox's NV12 and P010 buffers have.
inline std::optional<Failure> vt_picture_wrong(CVPixelBufferRef buffer, const Params &p, int chroma) {
    const OSType format = CVPixelBufferGetPixelFormatType(buffer);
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

// The failure where a picture's planes cannot be locked (VtPlanes::ok).
inline constexpr const char *VT_UNREADABLE = "a picture of VideoToolbox's could not be read";

// A picture's planes, locked for reading while this lives: the luma at `y`,
// its rows `pitch` bytes apart, and U and V interleaved at `uv`, `uv_pitch`
// apart. 10-bit samples sit in the top bits of 16, as Intel's decoder's do.
class VtPlanes {
public:
    explicit VtPlanes(CVPixelBufferRef buffer) : buffer_(buffer) {
        locked_ = CVPixelBufferLockBaseAddress(buffer_, kCVPixelBufferLock_ReadOnly) == kCVReturnSuccess;
        if (locked_) {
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

    bool ok() const { return locked_ && y != nullptr && uv != nullptr; }

    const uint8_t *y = nullptr;
    const uint8_t *uv = nullptr;
    size_t pitch = 0, uv_pitch = 0;

private:
    CVPixelBufferRef buffer_;
    bool locked_ = false;
};
