// libavcodec decoding helpers for CPU, macOS VideoToolbox, and Vulkan engines.
//
// Included by `software_frames.cpp` only (`libraries.h` uses anonymous-namespace globals).

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

#include "gpu_frames.h"
#include "grain/grain_decoding.h"
#include "software/decoder.h"
#include "software/ffmpeg_headers.h"
#include "software/libraries.h"
#ifdef __APPLE__
#include "videotoolbox_frames.h"
#endif

namespace {

// Checks whether libavcodec reported an error for this stream (or an unattributed global/Vulkan error)
// since the last check, failing `d` so scoring can fall back to FFmpeg.
// Ignores pre-first-frame reference-marking errors ("mmco: ...") that occur normally at H.264 recovery points;
// corrupt frames are still caught via `AV_FRAME_FLAG_CORRUPT`.
bool error_reported(Decoder *d) {
    std::string said;
    bool failed = false;
    {
        std::lock_guard<std::mutex> queue(d->mutex);
        std::lock_guard<std::mutex> guard(g_last_error_lock);
        if (g_ffmpeg_errors.load() != d->errors_seen) {
            said = g_last_error;
            failed = true;
        } else if (d->own_errors.all != d->own_seen) {
            said = d->own_errors.last;
            failed = d->own_errors.not_marking > 0 || d->displayed > 0;
            d->own_seen = d->own_errors.all;
        }
#if defined(_WIN32) || defined(__linux__)
        if (!failed && d->engine == Engine::vulkan && g_vulkan_errors.load() != d->vulkan_errors_seen) {
            said = g_last_vulkan_error;
            failed = true;
        }
#endif
    }
    if (!failed) return false;
    d->fail("the decoder found an error in the video" + (said.empty() ? std::string() : ": " + said));
    return true;
}

// Returns true if software `AVPixelFormat` matches the decoder's configured chroma format and bit depth.
bool expected_format(const Decoder *d, int format) {
    const bool deep = d->params.bit_depth > 8;
    if (d->params.bit_depth == 12) {
        return format == (d->format.chroma == CHROMA_444   ? AV_PIX_FMT_YUV444P12LE
                          : d->format.chroma == CHROMA_422 ? AV_PIX_FMT_YUV422P12LE
                                                           : AV_PIX_FMT_YUV420P12LE);
    }
    switch (d->format.chroma) {
    case CHROMA_444:
        return deep ? format == AV_PIX_FMT_YUV444P10LE : format == AV_PIX_FMT_YUV444P || format == AV_PIX_FMT_YUVJ444P;
    case CHROMA_422:
        return deep ? format == AV_PIX_FMT_YUV422P10LE : format == AV_PIX_FMT_YUV422P || format == AV_PIX_FMT_YUVJ422P;
    default:
        return deep ? format == AV_PIX_FMT_YUV420P10LE : format == AV_PIX_FMT_YUV420P || format == AV_PIX_FMT_YUVJ420P;
    }
}

#if defined(_WIN32) || defined(__linux__)
// Returns true if `f` is a 3-image 10-bit 4:2:2 Vulkan frame (`AV_PIX_FMT_VULKAN` / `YUV422P10LE`).
bool vulkan_422(const AVFrame *f) {
    if (f->format != AV_PIX_FMT_VULKAN || !f->data[0] || !f->hw_frames_ctx) return false;
    const AVVkFrame *images = reinterpret_cast<const AVVkFrame *>(f->data[0]);
    return reinterpret_cast<const AVHWFramesContext *>(f->hw_frames_ctx->data)->sw_format == AV_PIX_FMT_YUV422P10LE &&
           images->img[0] && images->img[1] && images->img[2];
}
#endif

// Validates `d->frame`, moves it into a free slot, and queues it for `nvf_pop`. Returns false if stopped.
bool deliver_frame(Decoder *d) {
    AVFrame *f = d->frame;
    if (error_reported(d)) {
        g_av.av_frame_unref(f);
        return false;
    }
    if (f->width != d->params.width || f->height != d->params.height) {
        const Failure wrong = wrong_size(f->width, f->height, d->params);
        g_av.av_frame_unref(f);
        d->fail(wrong);
        return false;
    }
    if (d->engine == Engine::videotoolbox) {
#ifdef __APPLE__
        // Reject silent software fallback or unexpected VideoToolbox pixel formats so FFmpeg handles the stream.
        const std::optional<Failure> wrong =
            f->format != AV_PIX_FMT_VIDEOTOOLBOX || f->data[3] == nullptr
                ? Failure{FAILURE_OTHER, "VideoToolbox did not decode a picture"}
                : vt_picture_wrong(reinterpret_cast<CVPixelBufferRef>(f->data[3]), d->params, d->format.chroma);
        if (wrong) {
            g_av.av_frame_unref(f);
            d->fail(*wrong);
            return false;
        }
#endif
    } else {
#if defined(_WIN32) || defined(__linux__)
        const bool expected = d->engine == Engine::vulkan ? vulkan_422(f) : expected_format(d, f->format);
#else
        const bool expected = expected_format(d, f->format);
#endif
        if (!expected) {
            g_av.av_frame_unref(f);
            d->fail(std::string("a picture is not ") + chroma_name(d->format.chroma) + " at the video's depth");
            return false;
        }
    }
    if (f->flags & AV_FRAME_FLAG_CORRUPT) {
        // Error concealment can differ between bundled and user FFmpeg builds; fail over.
        g_av.av_frame_unref(f);
        d->fail("the decoder found an error in the video");
        return false;
    }
    const long long pts = f->pts != AV_NOPTS_VALUE ? f->pts : f->best_effort_timestamp;
    if (pts == AV_NOPTS_VALUE) {
        g_av.av_frame_unref(f);
        d->fail("the decoder lost a picture's timestamp");
        return false;
    }
    int slot = take_slot(d);
    if (slot < 0) {
        g_av.av_frame_unref(f);
        return false;
    }
    if (!d->slots[slot].frame && !(d->slots[slot].frame = g_av.av_frame_alloc())) {
        d->fail("out of memory");
        return false;
    }
    g_av.av_frame_move_ref(d->slots[slot].frame, f);
    return queue_picture(d, slot, pts);
}

// Drains all ready frames from `d->codec_context`. Returns false if decoding stopped.
bool receive_frames(Decoder *d) {
    while (true) {
        if (d->stopped()) return false;
        int result = g_av.avcodec_receive_frame(d->codec_context, d->frame);
        if (result == AVERROR(EAGAIN) || result == AVERROR_EOF) return !error_reported(d);
        if (result < 0) {
            d->fail("the decoder failed: " + av_error(result));
            return false;
        }
        std::string why;
        if (!d->lcevc.apply(frame_api(), *d->frame, why)) {
            d->fail(why);
            return false;
        }
        if (!deliver_frame(d)) return false;
    }
}

// Submits `packet` (or nullptr to flush) to `d->codec_context`, draining frames as needed. Returns false if stopped.
bool send_packet(Decoder *d, const AVPacket *packet) {
    while (true) {
        if (d->stopped()) return false;
        int result = g_av.avcodec_send_packet(d->codec_context, packet);
        if (result == 0) return receive_frames(d);
        if (result == AVERROR(EAGAIN)) {
            if (!receive_frames(d)) return false;
            continue;
        }
        if (result == AVERROR_EOF && !packet) return receive_frames(d);
        d->fail("the decoder failed: " + av_error(result));
        return false;
    }
}

// Maps `decoder_abi.h` codec IDs to libavcodec software decoder names.
const char *decoder_name(int codec) {
    switch (codec) {
    case CODEC_H264: return "h264";
    case CODEC_HEVC: return "hevc";
    case CODEC_VVC: return "vvc";
    case CODEC_VP9: return "vp9";
    case CODEC_MPEG2: return "mpeg2video";
    case CODEC_VC1: return "vc1";
    case CODEC_WMV3: return "wmv3";
    case CODEC_FFV1: return "ffv1";
    case CODEC_DNXHD: return "dnxhd";
    case CODEC_PRORES: return "prores";
    default: return nullptr;
    }
}

// Maps `decoder_abi.h` codec IDs to libavcodec decoder names supported via macOS VideoToolbox.
const char *videotoolbox_decoder_name(int codec) {
    switch (codec) {
    case CODEC_H264: return "h264";
    case CODEC_HEVC: return "hevc";
    case CODEC_VP9: return "vp9";
    case CODEC_AV1: return "av1";
    case CODEC_PRORES: return "prores";
    default: return nullptr;
    }
}

// `AVCodecContext::get_format` callback requiring hardware format `wanted` (failing rather than falling back to CPU).
template <AVPixelFormat wanted>
AVPixelFormat pick_hardware(AVCodecContext *, const AVPixelFormat *formats) {
    for (; *formats != AV_PIX_FMT_NONE; ++formats) {
        if (*formats == wanted) return *formats;
    }
    return AV_PIX_FMT_NONE;
}

// Returns true if FFmpeg's hardware-context symbols were bound, or sets `why` on failure.
bool hardware_bound(std::string &why) {
    std::lock_guard<std::mutex> lock(g_libraries_lock);
    if (g_av_ready && g_hardware_ready) return true;
    why = !g_av_ready ? g_libraries_error : "FFmpeg's libraries have no hardware decoding";
    return false;
}

// Returns true if `p` can be decoded via FFmpeg's Vulkan decoder (10-bit ProRes only).
bool decodes_with_vulkan(const Params &p, std::string &why) {
#if defined(_WIN32) || defined(__linux__)
    if (!hardware_bound(why)) return false;
    if (p.codec != CODEC_PRORES || p.bit_depth != 10) {
        why = "Vulkan decodes only 10-bit ProRes here";
        return false;
    }
    return ffmpeg_vulkan(p.device, why) != nullptr;
#else
    (void)p;
    why = "Vulkan decoding is unavailable on this platform";
    return false;
#endif
}

// Returns true if `p` can be decoded via macOS VideoToolbox (8/10-bit hardware codec with compatible film-grain handling:
// VideoToolbox omits H.274 grain on H.264/HEVC, so streams scored with grain or AV1 streams with grain use CPU).
bool decodes_with_videotoolbox(const Params &p, std::string &why) {
#ifdef __APPLE__
    if (!hardware_bound(why)) return false;
    const bool supported = p.codec == CODEC_PRORES && p.bit_depth == 12
                               ? VTIsHardwareDecodeSupported(kCMVideoCodecType_AppleProRes4444) ||
                                     VTIsHardwareDecodeSupported(kCMVideoCodecType_AppleProRes4444XQ)
                               : vt_hardware_decodes(p.codec);
    if (!videotoolbox_decoder_name(p.codec) || !supported) {
        why = "this Mac's VideoToolbox does not decode this codec";
        return false;
    }
    if (!g_av.avcodec_find_decoder_by_name(videotoolbox_decoder_name(p.codec))) {
        why = "this FFmpeg build has no " + std::string(videotoolbox_decoder_name(p.codec)) + " decoder";
        return false;
    }
    if (p.film_grain_kinds != 0 && (p.film_grain != 0 || p.codec == CODEC_AV1)) {
        why = "VideoToolbox does not add film grain as the video is scored";
        return false;
    }
    return true;
#else
    (void)p;
    why = "VideoToolbox is a Mac's";
    return false;
#endif
}

// Allocates the `AVCodecContext`, packet, receive frame, and per-slot frames, registering `d->own_errors`.
bool allocate_codec_and_frames(Decoder *d, const AVCodec *codec) {
    d->codec_context = g_av.avcodec_alloc_context3(codec);
    if (d->codec_context) {
        // Store `&d->own_errors` in `opaque` (inherited by frame-thread clones) so `count_errors` attributes logs per stream.
        d->codec_context->opaque = &d->own_errors;
        std::lock_guard<std::mutex> guard(g_last_error_lock);
        g_streams.insert(&d->own_errors);
    }
    d->packet = g_av.av_packet_alloc();
    d->frame = g_av.av_frame_alloc();
    for (Slot &slot : d->slots) slot.frame = g_av.av_frame_alloc();
    bool allocated = d->codec_context && d->packet && d->frame;
    for (Slot &slot : d->slots) allocated = allocated && slot.frame;
    return allocated;
}

// Copies container-level codec parameters (ProRes `codec_tag`, FFV1 and VC-1 dimensions/extradata, AV1 VideoToolbox `av1C`).
bool give_container_config(Decoder *d, const Params &given) {
    if (given.codec == CODEC_PRORES) d->codec_context->codec_tag = d->format.codec_tag;
    const bool av1_videotoolbox = d->engine == Engine::videotoolbox && given.codec == CODEC_AV1;
    const bool container_header = given.codec == CODEC_FFV1 || given.codec == CODEC_VC1 || given.codec == CODEC_WMV3;
    if (!container_header && !av1_videotoolbox) return true;
    AVCodecContext *context = d->codec_context;
    if (container_header) {
        context->width = given.width;
        context->height = given.height;
    }
    if (given.extradata && given.extradata_size > 0) {
        const size_t size = static_cast<size_t>(given.extradata_size);
        context->extradata = static_cast<uint8_t *>(g_av.av_mallocz(size + AV_INPUT_BUFFER_PADDING_SIZE));
        if (!context->extradata) return false;
        memcpy(context->extradata, given.extradata, size);
        context->extradata_size = given.extradata_size;
    }
    return true;
}

#ifdef __APPLE__
// `hwaccel_flags` bit of the bundled FFmpeg's scripts/patches/ffmpeg/videotoolbox-async.patch: VideoToolbox gets each
// picture without waiting for the one before, which keeps Apple's decoder full. An unpatched FFmpeg ignores it.
constexpr int VIDEOTOOLBOX_ASYNC = 1 << 16;

// Configures `d->codec_context` for hardware-only VideoToolbox output (`AV_PIX_FMT_VIDEOTOOLBOX`).
int start_videotoolbox(Decoder *d) {
    const int made = g_av.av_hwdevice_ctx_create(&d->hw_device, AV_HWDEVICE_TYPE_VIDEOTOOLBOX, nullptr, nullptr, 0);
    if (made < 0) return made;
    d->codec_context->hw_device_ctx = g_av.av_buffer_ref(d->hw_device);
    d->codec_context->get_format = pick_hardware<AV_PIX_FMT_VIDEOTOOLBOX>;
    d->codec_context->hwaccel_flags |= VIDEOTOOLBOX_ASYNC;
    return made;
}
#endif

#if defined(_WIN32) || defined(__linux__)
// Configures `d->codec_context` for hardware-only Vulkan output (`AV_PIX_FMT_VULKAN`) on the process GPU.
bool start_vulkan(Decoder *d, std::string &why) {
    AVBufferRef *device = ffmpeg_vulkan(d->params.device, why);
    if (!device) return false;
    d->codec_context->hw_device_ctx = g_av.av_buffer_ref(device);
    d->codec_context->get_format = pick_hardware<AV_PIX_FMT_VULKAN>;
    d->vulkan_errors_seen = g_vulkan_errors.load();
    d->vulkan = std::make_unique<VulkanPictures>(d->params);
    if (d->codec_context->hw_device_ctx && d->vulkan->make()) return true;
    why = "the copies of the GPU's pictures could not be set up";
    return false;
}
#endif

// Builds decoder open options: `threads=2` for GPU decoders (enough to keep VideoToolbox busy, where more
// only add buffers, and peak throughput on Vulkan ProRes), slice threading for CPU ProRes (110 MB vs 422 MB at 4K),
// and `scoring_parse_delay` for `libvvdec`.
AVDictionary *codec_options(const Decoder *d, const char *name) {
    AVDictionary *options = nullptr;
    g_av.av_dict_set(&options, "threads", decodes_on_gpu(d->engine) ? "2" : "auto", 0);
    if (std::string(name) == "prores" && !decodes_on_gpu(d->engine)) {
        g_av.av_dict_set(&options, "thread_type", "slice", 0);
    }
    if (std::string(name) == "libvvdec") {
        // Set VVdeC parse-ahead to 1 frame per thread instead of its 1.5x default (`scoring_parse_delay`).
        const std::string delay = std::to_string(scoring_parse_delay(std::thread::hardware_concurrency()));
        g_av.av_dict_set(&options, "parse_delay", delay.c_str(), 0);
    }
    return options;
}

// Opens `d->codec_context` for CPU, VideoToolbox, or Vulkan decoding with `grain` film-grain policy.
bool open_libavcodec(Decoder *d, const Params &given, const GrainDecoding &grain, std::string &why) {
    d->errors_seen = g_ffmpeg_errors.load();
    const char *name = d->engine == Engine::videotoolbox ? videotoolbox_decoder_name(given.codec)
                       : grain.decoder != nullptr          ? grain.decoder
                                                           : decoder_name(given.codec);
    const AVCodec *codec = g_av.avcodec_find_decoder_by_name(name);
    if (!codec) {
        why = std::string("this FFmpeg build has no ") + name + " decoder (scripts/build_ffmpeg_decoders.ps1)";
        return false;
    }
    bool allocated = allocate_codec_and_frames(d, codec) && give_container_config(d, given);
    // Export film-grain SEI/OBU as side data instead of synthesizing it when scoring without grain.
    if (allocated && grain.export_grain) {
        d->codec_context->export_side_data |= AV_CODEC_EXPORT_DATA_FILM_GRAIN;
    }
    if (allocated && d->engine == Engine::libavcodec) leave_out_unread_planes(d->codec_context, d->reads_chroma());
#ifdef __APPLE__
    if (allocated && d->engine == Engine::videotoolbox) {
        const int made = start_videotoolbox(d);
        if (made < 0) {
            why = "VideoToolbox could not start: " + av_error(made);
            return false;
        }
        allocated = d->codec_context->hw_device_ctx != nullptr;
    }
#endif
#if defined(_WIN32) || defined(__linux__)
    if (allocated && d->engine == Engine::vulkan && !start_vulkan(d, why)) return false;
#endif
    AVDictionary *options = codec_options(d, name);
    const int result = allocated ? g_av.avcodec_open2(d->codec_context, codec, &options) : -1;
    g_av.av_dict_free(&options);
    if (result < 0) {
        why = allocated ? "the decoder could not start: " + av_error(result) : std::string("out of memory");
        return false;
    }
    return true;
}

#ifdef __APPLE__
// Downloads a VideoToolbox picture into `host`.
static int download_videotoolbox(Decoder *d, Slot &held, uint8_t *host) {
    const VtPlanes planes(reinterpret_cast<CVPixelBufferRef>(held.frame->data[3]));
    if (!planes.ok()) {
        d->fail(VT_UNREADABLE);
        return NVF_ERROR;
    }
    if (d->params.shift == 4 && (is_scaled(d->params) || d->makes_chroma())) {
        if (!d->apple_scale.read(d->params, planes, host)) {
            d->fail("could not convert a 12-bit VideoToolbox picture");
            return NVF_ERROR;
        }
        return 0;
    }
    if (d->params.shift == 4)
        vt_pack12(d->params, planes, reinterpret_cast<uint16_t *>(host));
    else
        convert_frame(d->params, planes.y, planes.uv, planes.pitch, true, host);
    return 0;
}
#endif

}  // namespace
