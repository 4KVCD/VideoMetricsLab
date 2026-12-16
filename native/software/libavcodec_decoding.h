// Decoding with libavcodec, in software or on the GPU (VideoToolbox on a Mac,
// Vulkan on Windows): starting it, feeding it and taking its pictures.
//
// Included by software_frames.cpp only: the libraries and the error counts are
// variables of an unnamed namespace (libraries.h), so a second file including it
// (native/ is on the app's include path) would silently get its own, never set.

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

// Whether libavcodec has reported an error since this decoder last looked,
// which makes the run again through FFmpeg: one of this stream's own, or one
// no decoder is known to have reported (it may be this stream's).
//
// Not the other video's (one process scores one pair): every error was
// counted for every decoder, so a start at an H.264 Blu-ray's recovery point
// failed both videos. Nor, before this stream's first picture, the errors
// that only mark reference pictures: a decoder started at a recovery point is
// told to drop pictures from before it, which it never had ("mmco: unref short
// failure", once a start on an interlaced Blu-ray), and the pictures from it
// on decode exactly (the recovery point says so: h264_opens_cleanly). A
// picture FFmpeg finds damaged still fails (AV_FRAME_FLAG_CORRUPT).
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
#ifdef _WIN32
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

// Whether libavcodec's software picture of pixel format `format` is as the
// video was opened: of its chroma format and bit depth.
bool expected_format(const Decoder *d, int format) {
    const bool deep = d->params.bit_depth > 8;
    switch (d->format.chroma) {
    case CHROMA_444:
        return deep ? format == AV_PIX_FMT_YUV444P10LE : format == AV_PIX_FMT_YUV444P || format == AV_PIX_FMT_YUVJ444P;
    case CHROMA_422:
        return deep ? format == AV_PIX_FMT_YUV422P10LE : format == AV_PIX_FMT_YUV422P || format == AV_PIX_FMT_YUVJ422P;
    default:
        return deep ? format == AV_PIX_FMT_YUV420P10LE : format == AV_PIX_FMT_YUV420P || format == AV_PIX_FMT_YUVJ420P;
    }
}

#ifdef _WIN32
// Whether libavcodec's picture is Vulkan's, a 10-bit 4:2:2 one of three images.
bool vulkan_422(const AVFrame *f) {
    if (f->format != AV_PIX_FMT_VULKAN || !f->data[0] || !f->hw_frames_ctx) return false;
    const AVVkFrame *images = reinterpret_cast<const AVVkFrame *>(f->data[0]);
    return reinterpret_cast<const AVHWFramesContext *>(f->hw_frames_ctx->data)->sw_format == AV_PIX_FMT_YUV422P10LE &&
           images->img[0] && images->img[1] && images->img[2];
}
#endif

// A picture libavcodec has decoded (in d->frame), checked and queued for
// nvf_pop. False when decoding has stopped.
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
        // Not decoded by VideoToolbox (libavcodec turned to software), or
        // not as the video is scored: FFmpeg decodes it instead.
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
#ifdef _WIN32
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
        // FFmpeg would conceal the damage, perhaps not as this version does.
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
    g_av.av_frame_move_ref(d->slots[slot].frame, f);
    return queue_picture(d, slot, pts);
}

// Takes every picture libavcodec has ready. False when decoding has stopped.
bool receive_frames(Decoder *d) {
    while (true) {
        if (d->stopped()) return false;
        int result = g_av.avcodec_receive_frame(d->codec_context, d->frame);
        if (result == AVERROR(EAGAIN) || result == AVERROR_EOF) return !error_reported(d);
        if (result < 0) {
            d->fail("the decoder failed: " + av_error(result));
            return false;
        }
        if (!deliver_frame(d)) return false;
    }
}

// Sends one packet to libavcodec (null: drains it), taking pictures out
// whenever it wants room. False when decoding has stopped.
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

// libavcodec's decoders by the codec numbers of decoder_abi.h.
const char *decoder_name(int codec) {
    switch (codec) {
    case CODEC_H264: return "h264";
    case CODEC_HEVC: return "hevc";
    case CODEC_VVC: return "vvc";
    case CODEC_VP9: return "vp9";
    case CODEC_MPEG2: return "mpeg2video";
    case CODEC_FFV1: return "ffv1";
    case CODEC_PRORES: return "prores";
    default: return nullptr;
    }
}

// libavcodec's decoders VideoToolbox decodes through on a Mac, by the codec
// numbers of decoder_abi.h (vt_codec_type's).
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

// libavcodec's get_format for the GPU's decoding: its pictures (`wanted`), or
// none (the decoding fails, and another decoder takes the video) where
// libavcodec offers only software ones.
template <AVPixelFormat wanted>
AVPixelFormat pick_hardware(AVCodecContext *, const AVPixelFormat *formats) {
    for (; *formats != AV_PIX_FMT_NONE; ++formats) {
        if (*formats == wanted) return *formats;
    }
    return AV_PIX_FMT_NONE;
}

// Whether FFmpeg's libraries are bound with their hardware decoding, or why not.
bool hardware_bound(std::string &why) {
    std::lock_guard<std::mutex> lock(g_libraries_lock);
    if (g_av_ready && g_hardware_ready) return true;
    why = !g_av_ready ? g_libraries_error : "FFmpeg's libraries have no hardware decoding";
    return false;
}

// Whether a video of `p` is decoded here by FFmpeg's Vulkan decoder, or why
// not: 10-bit ProRes, on a GPU whose Vulkan starts and hands pictures over.
bool decodes_with_vulkan(const Params &p, std::string &why) {
#ifdef _WIN32
    if (!hardware_bound(why)) return false;
    if (p.codec != CODEC_PRORES || p.bit_depth != 10) {
        why = "Vulkan decodes only 10-bit ProRes here";
        return false;
    }
    return ffmpeg_vulkan(p.device, why) != nullptr;
#else
    (void)p;
    why = "Vulkan's decoding is for Windows";
    return false;
#endif
}

// Whether a video of `p` is decoded here by VideoToolbox, or why not: a
// codec this Mac's hardware decodes, at 8 or 10 bits, as it is scored. The
// film grain a stream describes is left out by VideoToolbox's H.264 and HEVC
// (libavcodec adds H.274 grain to software pictures only), which is how a
// video scored without its grain is decoded; one scored with it, or whose
// grain is not known (FFmpeg's software decoding would add it), is
// FFmpeg's, as is any AV1 video with grain (VideoToolbox may add AV1's).
bool decodes_with_videotoolbox(const Params &p, std::string &why) {
#ifdef __APPLE__
    if (!hardware_bound(why)) return false;
    if (!videotoolbox_decoder_name(p.codec) || !vt_hardware_decodes(p.codec)) {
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

// libavcodec's context for `codec`, its errors the decoder's own, and the
// packet and frames it is fed and decodes into. False where any of them
// could not be allocated.
bool allocate_codec_and_frames(Decoder *d, const AVCodec *codec) {
    d->codec_context = g_av.avcodec_alloc_context3(codec);
    if (d->codec_context) {
        // Its errors told from the other video's (count_errors): its frame
        // threads' copies of the context keep the opaque.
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

// FFV1's size, which its frames do not carry, and its configuration (a
// version 3 stream's is not in its packets): the container's, as
// ffmpeg.exe gives its decoder. ProRes's codec tag, which names its
// profile. AV1's sequence header, from which libavcodec opens VideoToolbox
// (its av1C), as the container gives it to ffmpeg. FFV1's and AV1's come
// from `given`, the caller's parameters (the decoder's own keep no
// extradata). Allocated as libavcodec frees it with the context, padded.
// False where that allocation failed.
bool give_container_config(Decoder *d, const Params &given) {
    if (given.codec == CODEC_PRORES) d->codec_context->codec_tag = d->format.codec_tag;
    const bool av1_videotoolbox = d->engine == Engine::videotoolbox && given.codec == CODEC_AV1;
    if (given.codec != CODEC_FFV1 && !av1_videotoolbox) return true;
    AVCodecContext *context = d->codec_context;
    if (given.codec == CODEC_FFV1) {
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
// VideoToolbox's decoding, as `ffmpeg -hwaccel videotoolbox
// -hwaccel_output_format videotoolbox_vld` asks for it: the pictures stay
// VideoToolbox's (pick_hardware), never turned to software.
// av_hwdevice_ctx_create's result: below 0 where VideoToolbox could not
// start.
int start_videotoolbox(Decoder *d) {
    const int made = g_av.av_hwdevice_ctx_create(&d->hw_device, AV_HWDEVICE_TYPE_VIDEOTOOLBOX, nullptr, nullptr, 0);
    if (made < 0) return made;
    d->codec_context->hw_device_ctx = g_av.av_buffer_ref(d->hw_device);
    d->codec_context->get_format = pick_hardware<AV_PIX_FMT_VIDEOTOOLBOX>;
    return made;
}
#endif

#ifdef _WIN32
// Vulkan's decoding, as `ffmpeg -hwaccel vulkan -hwaccel_output_format vulkan`
// asks for it, on the process's device (decodes_with_vulkan made it). False
// (why) where it could not start.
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

// The options libavcodec's decoder `name` opens with. FFmpeg's own
// threading, as its decode in ffmpeg.exe has it; two frame threads for
// VideoToolbox. VideoToolbox's pictures are decoded by the hardware, one at
// a time, so more frame threads only hold them back: with "auto" (11 on an
// M1 Pro) a 4K HEVC video's first picture came out after 13-14 packets,
// 210 ms after a VMAF pass fed the first one; with two after 3-4, in
// 116 ms. Whole passes took as long with two as with "auto" (within 1%:
// VMAF on 1,200 pairs, SSIMULACRA2 on 600); with one, 1-3% longer, as each
// packet then waits for the hardware in the thread that feeds it. ProRes's
// threads share each picture's slices, as fast as a picture each (the
// default) and without holding one for every thread: 110 MB against 422 on
// 8 threads at 4K. Vulkan's decoding of it has two too: 600 4K pairs' VMAF
// took 2.14 s against 2.41 with one (RTX 5090), and with four no less.
AVDictionary *codec_options(const Decoder *d, const char *name) {
    AVDictionary *options = nullptr;
    g_av.av_dict_set(&options, "threads", decodes_on_gpu(d->engine) ? "2" : "auto", 0);
    if (std::string(name) == "prores" && !decodes_on_gpu(d->engine)) {
        g_av.av_dict_set(&options, "thread_type", "slice", 0);
    }
    if (std::string(name) == "libvvdec") {
        // One picture parsed ahead per thread, not VVdeC's 1.5 (scoring_parse_delay).
        const std::string delay = std::to_string(scoring_parse_delay(std::thread::hardware_concurrency()));
        g_av.av_dict_set(&options, "parse_delay", delay.c_str(), 0);
    }
    return options;
}

// Starts libavcodec's decoder of the video, in software, with VideoToolbox or
// with Vulkan, as `grain` says for its film grain; `given`: the caller's
// parameters. False (why) where it cannot start.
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
    // A video scored without its film grain: its parameters given as the
    // frames' side data, not added (H.274's, AFGS1, and VVdeC's).
    if (allocated && grain.export_grain) {
        d->codec_context->export_side_data |= AV_CODEC_EXPORT_DATA_FILM_GRAIN;
    }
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
#ifdef _WIN32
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
// nvf_download's for an unscaled 4:2:0 picture VideoToolbox made: its NV12 or
// P010 planes read where they are (videotoolbox_frames.h), as Intel's are.
static int download_videotoolbox(Decoder *d, Slot &held, uint8_t *host) {
    const VtPlanes planes(reinterpret_cast<CVPixelBufferRef>(held.frame->data[3]));
    if (!planes.ok()) {
        d->fail(VT_UNREADABLE);
        return NVF_ERROR;
    }
    convert_frame(d->params, planes.y, planes.uv, planes.pitch, true, host);
    return 0;
}
#endif

}  // namespace
