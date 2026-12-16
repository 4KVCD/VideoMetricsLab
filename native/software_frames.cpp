// software_frames: decodes a video on the CPU in the scoring process and
// hands back its pictures cropped and laid out as the GPU metrics read them.
// It is for the videos FFmpeg would decode in software, the counterpart of
// nvdec_frames.cpp, vpl_frames.cpp and amf_frames.cpp, with the same C API
// (decoder_abi.h).
//
// Don't pipe these videos to the scoring process from FFmpeg: every picture
// goes through raw, 25 MB a frame at 4K, and a Windows pipe carries 60-80
// such frames a second however fast the decoding is. Here they are decoded
// in this process by FFmpeg's own decoders: FFmpeg 9.0.2's libavcodec and
// libavutil, built for the app with only the decoders below (LGPL;
// resources/tools/ffmpeg, from scripts/build_ffmpeg_decoders.ps1). AV1 is
// decoded by dav1d (BSD; beside them, from scripts/build_dav1d.ps1), because
// this FFmpeg has no dav1d wrapper and FFmpeg's own AV1 decoder only drives a
// GPU's; AV2, which FFmpeg does not decode, by splot (an AV2 decoder in
// Rust; scripts/build_splot.ps1). The app loads them
// (cpp/core/src/decoder_library.cpp) and hands them over with nvf_set_libraries;
// this library links none. It is compiled against FFmpeg's headers
// (native/ffmpeg) and refuses libraries of another major version; of dav1d
// and splot it mirrors the few structures it uses (dav1d/dav1d_api.h,
// av2/splot_api.h), checked against their versions. The app feeds the packets FFmpeg copies out of the container
// with their timestamps (a raw stream's made up), as for the GPU decoders;
// AV2's units, which FFmpeg cannot read, come from the app's own reader.
//
// Their pictures are the same as FFmpeg's decode, sample for sample.
// 4:2:2 and 4:4:4 ones (nvf_open_stream) are handed back so (for Vship), as
// their luma alone, or 4:2:0, their chroma halved as FFmpeg's format filter
// halves it (make_420_chroma). H.265's and 4:2:2 ProRes a Mac's hardware
// decodes too (nvf_open_videotoolbox_stream), and ProRes on Windows a
// graphics card, with FFmpeg's Vulkan decoder (nvf_open_vulkan_stream), whose
// pictures can stay on the GPU (software/vulkan_pictures.h).
//
// The film grain a stream asks for is as the video is scored (Params::film_grain):
// left out, its parameters exported; or added, VVC's H.274 by VVdeC (FFmpeg's
// libvvdec, of either model at any depth), AFGS1 as FFmpeg 9 adds it and
// AV1's by dav1d, AV2's by splot; or, the grain not known, as the decoders add it by
// themselves (FFmpeg's H.274 at 8 bits only). Pictures are held as the
// decoder made them, by reference, until the caller has downloaded them or
// read them where they are (nvf_slot_planes, for a picture a download would
// only copy). nvf_download makes the one CPU pass a picture costs, straight
// into the caller's buffer: it copies the crop's planes, aligns 10-bit
// samples as asked and widens 8-bit ones as FFmpeg widens them, or scales
// the crop with the GPU decoders' filters (scale_filter.h), in bands of rows
// on a few threads (scale_bands.h), as FFmpeg's scale filter scales in
// slices; a resolution test's in two steps (two_steps), as its two scale
// filters do.
//
// A damaged stream is left to FFmpeg. Its decoders conceal damage, and one
// FFmpeg's concealment is not another's: on a stream with a few garbled
// packets, FFmpeg 9 lost 200 frames where 7.1 gave every one. The FFmpeg the
// app runs is the user's, of whatever version. libavcodec reports
// what it finds at its error level, which this library counts (the log goes
// nowhere else: ffmpeg.exe's is read by the app, but this one would print to
// the scoring process's console), and dav1d or splot fails decoding: either stops
// decoding here, and the run is made again through FFmpeg.
//
// One thread feeds the packets (nvf_push, nvf_finish) and waits for a free
// slot when the pool is full; nvf_pop, nvf_download, nvf_slot_planes and
// nvf_release come from another.
//
// Black-bar detection's keyframe previews are decoded here too, demuxer
// and all (nvf_keyframe_luma, with libavformat: nvf_set_demuxer): one
// picture each, for which starting and ending an ffmpeg.exe cost 23 ms (of
// 80 ms for a 1080p H.264 preview), and a filter, Y4M and a pipe more.
//
// The parts, in software/: libraries.h (FFmpeg, dav1d and splot as bound, and
// whose an FFmpeg error is), decoder.h (a decoder, its slots and pictures) with
// planar_pictures.h (copying and scaling them), libavcodec_decoding.h,
// dav1d_decoding.h and splot_decoding.h (one library each), file_reading.h with
// keyframe_previews.h, frame_previews.h (with one_keyframe.h) and
// packet_listing.h (what is read from a file here). This file has the calls the
// app makes, and which library decodes a video.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <optional>
#include <string>

#include "gpu_frames.h"
#include "grain/grain_decoding.h"
#include "software/dav1d_decoding.h"
#include "software/decoder.h"
#include "software/ffmpeg_headers.h"
#include "software/file_reading.h"
#include "software/frame_previews.h"
#include "software/keyframe_previews.h"
#include "software/libavcodec_decoding.h"
#include "software/libraries.h"
#include "software/packet_listing.h"
#include "software/planar_pictures.h"
#include "software/sampled_keyframes.h"
#include "software/splot_decoding.h"
#ifdef __APPLE__
#include "videotoolbox_frames.h"
#endif

// --------------------------------------------------------------------- API

// What is wrong with the libraries nvf_set_libraries was given (empty: nothing).
NVF_API int nvf_libraries_error(char *out, int size) {
    std::lock_guard<std::mutex> lock(g_libraries_lock);
    copy_text(out, size, g_libraries_error);
    return static_cast<int>(g_libraries_error.size());
}

// The libraries to decode with, loaded by the app (their module handles):
// its FFmpeg's libavutil and libavcodec, dav1d and splot (any may be null).
// 0 when all work; else what is wrong, in nvf_open's and nvf_supports'
// refusals. Bound by the first call only: the app's software and
// VideoToolbox decoders each hand over the same libraries, and a second
// binding would rewrite the functions while the other decodes.
NVF_API int nvf_set_libraries(void *avutil, void *avcodec, void *dav1d, void *splot) {
    std::lock_guard<std::mutex> lock(g_libraries_lock);
    if (g_libraries_set) return g_libraries_result;
    g_libraries_set = true;
    std::string missing, problems;
    if (avutil && avcodec) {
        void *u = avutil, *c = avcodec;
        Ffmpeg &a = g_av;
        bool bound = bind(u, a.avutil_version, "avutil_version", missing)
                     && bind(u, a.av_frame_alloc, "av_frame_alloc", missing)
                     && bind(u, a.av_frame_free, "av_frame_free", missing)
                     && bind(u, a.av_frame_unref, "av_frame_unref", missing)
                     && bind(u, a.av_frame_move_ref, "av_frame_move_ref", missing)
                     && bind(u, a.av_frame_ref, "av_frame_ref", missing)
                     && bind(u, a.av_dict_set, "av_dict_set", missing) && bind(u, a.av_dict_free, "av_dict_free", missing)
                     && bind(u, a.av_strerror, "av_strerror", missing)
                     && bind(u, a.av_mallocz, "av_mallocz", missing)
                     && bind(u, a.av_log_set_callback, "av_log_set_callback", missing)
                     && bind(c, a.avcodec_version, "avcodec_version", missing)
                     && bind(c, a.avcodec_find_decoder_by_name, "avcodec_find_decoder_by_name", missing)
                     && bind(c, a.avcodec_alloc_context3, "avcodec_alloc_context3", missing)
                     && bind(c, a.avcodec_open2, "avcodec_open2", missing)
                     && bind(c, a.avcodec_free_context, "avcodec_free_context", missing)
                     && bind(c, a.avcodec_send_packet, "avcodec_send_packet", missing)
                     && bind(c, a.avcodec_receive_frame, "avcodec_receive_frame", missing)
                     && bind(c, a.av_packet_alloc, "av_packet_alloc", missing)
                     && bind(c, a.av_packet_free, "av_packet_free", missing)
                     && bind(c, a.av_new_packet, "av_new_packet", missing)
                     && bind(c, a.av_packet_unref, "av_packet_unref", missing);
        if (!bound) {
            problems = "FFmpeg's libraries have no " + missing;
        } else if (a.avutil_version() >> 16 != LIBAVUTIL_VERSION_MAJOR
                   || a.avcodec_version() >> 16 != LIBAVCODEC_VERSION_MAJOR) {
            problems = "FFmpeg's libraries are not the version this decoder was built for (libavutil "
                       + std::to_string(a.avutil_version() >> 16) + ", libavcodec "
                       + std::to_string(a.avcodec_version() >> 16) + ")";
        } else {
            g_av_ready = true;
            a.av_log_set_callback(count_errors);
            std::string hardware_missing;
            g_hardware_ready = bind(u, a.av_hwdevice_ctx_create, "av_hwdevice_ctx_create", hardware_missing)
                               && bind(u, a.av_buffer_ref, "av_buffer_ref", hardware_missing)
                               && bind(u, a.av_buffer_unref, "av_buffer_unref", hardware_missing);
        }
    } else {
        problems = "FFmpeg's libraries are not bundled";
    }
    if (dav1d) {
        g_dav1d_ready = bind_dav(dav1d, g_dav1d, problems);
    } else {
        problems += (problems.empty() ? "" : "; ") + std::string("dav1d is not bundled");
    }
    g_splot_missing = splot ? "" : "splot is not bundled";
    if (splot) g_splot_ready = bind_splot(splot, problems);
    g_libraries_error = problems.empty() ? "" : problems;
    g_libraries_result = problems.empty() ? 0 : NVF_ERROR;
    return g_libraries_result;
}

// What black-bar keyframe previews need beyond nvf_set_libraries' (their
// module handles, after it): FFmpeg's libavformat, and more of its
// libavutil's and libavcodec's functions. 0 when they work; else what is
// wrong (`error`), and nvf_keyframe_luma refuses every preview. Bound by
// the first call only.
NVF_API int nvf_set_demuxer(void *avutil, void *avcodec, void *avformat, char *error, int error_size) {
    std::lock_guard<std::mutex> lock(g_libraries_lock);
    if (!g_demux_set) {
        g_demux_set = true;
        std::string missing;
        Demuxer &d = g_demux;
        const bool bound = g_av_ready && avutil && avcodec && avformat
                           && bind(avformat, d.avformat_version, "avformat_version", missing)
                           && bind(avformat, d.avformat_alloc_context, "avformat_alloc_context", missing)
                           && bind(avformat, d.avformat_open_input, "avformat_open_input", missing)
                           && bind(avformat, d.avformat_find_stream_info, "avformat_find_stream_info", missing)
                           && bind(avformat, d.avformat_seek_file, "avformat_seek_file", missing)
                           && bind(avformat, d.av_read_frame, "av_read_frame", missing)
                           && bind(avformat, d.avformat_close_input, "avformat_close_input", missing)
                           && bind(avcodec, d.avcodec_find_decoder, "avcodec_find_decoder", missing)
                           && bind(avcodec, d.avcodec_parameters_to_context, "avcodec_parameters_to_context", missing)
                           && bind(avcodec, d.avcodec_flush_buffers, "avcodec_flush_buffers", missing)
                           && bind(avutil, d.av_frame_apply_cropping, "av_frame_apply_cropping", missing)
                           && bind(avutil, d.av_pix_fmt_desc_get, "av_pix_fmt_desc_get", missing)
                           && bind(avutil, d.av_get_pix_fmt_name, "av_get_pix_fmt_name", missing)
                           && bind(avutil, d.av_rescale_q, "av_rescale_q", missing);
        if (!g_av_ready) {
            g_demux_error = g_libraries_error;
        } else if (!avformat) {
            g_demux_error = "FFmpeg's libavformat is not bundled";
        } else if (!bound) {
            g_demux_error = "FFmpeg's libraries have no " + missing;
        } else if (d.avformat_version() >> 16 != LIBAVFORMAT_VERSION_MAJOR) {
            g_demux_error = "FFmpeg's libavformat is not the version this decoder was built for (libavformat "
                            + std::to_string(d.avformat_version() >> 16) + ")";
        } else {
            g_demux_ready = true;
            g_demux_error.clear();
        }
    }
    copy_text(error, error_size, g_demux_error);
    return g_demux_ready ? 0 : NVF_ERROR;
}

// The luma of the picture ffmpeg.exe's `-thread_type slice -skip_frame nokey
// -noaccurate_seek -ss <start> -noautorotate -i <path> -map 0:V:0 -frames:v 1
// -vf extractplanes=y` gives (crop_keyframes.h's keyframe_preview_command),
// at 8 bits, decoded here instead of by a program of its own: the keyframe
// the seek lands on. `path` in UTF-8, `start_us` -ss's time in
// microseconds. `stop` is asked between steps and as libavformat waits
// (nonzero: stop, which it may also hold off while the run is paused);
// `target` gives where the luma goes. NVF_FRAME: written; NVF_END: the file
// ended with no keyframe; NVF_ABORTED: stopped; NVF_ERROR: left to ffmpeg.exe,
// why in `error` (a codec, format or container not decoded here, an error
// FFmpeg reported, libavformat not bundled).
NVF_API int nvf_keyframe_luma(const char *path, long long start_us, StopCall stop, LumaTarget target, void *context,
                              char *error, int error_size) {
    {
        std::lock_guard<std::mutex> lock(g_libraries_lock);
        if (!g_demux_ready) {
            copy_text(error, error_size, g_demux_error);
            return NVF_ERROR;
        }
    }
    std::string why;
    int result = NVF_END;
    for (const bool alone : {true, false}) {
        KeyframeDecode k;
        result = decode_keyframe(k, path, start_us, alone, stop, target, context, why);
        // Its packet alone gave no picture: with those after it
        if (result == NVF_FRAME || result == NVF_ABORTED || !k.ended_early) break;
    }
    copy_text(error, error_size, why);
    return result;
}

// The keyframes of `path` a seek to each of `count` times lands on (`times_us`, in microseconds from the file's
// start, in order), each given to `sink` once: its time from the video's start and its luma as it was decoded. The
// file and the decoder stay open from one to the next, and a keyframe that fails to decode is left out. `stop` as
// nvf_keyframe_luma's. NVF_END: all done; NVF_ABORTED: stopped; NVF_TIMEOUT: given up, as the file has no index and
// a seek reads on and on through it; NVF_ERROR: left to ffmpeg.exe, why in `error` (as nvf_keyframe_luma's).
NVF_API int nvf_sampled_keyframes(const char *path, const long long *times_us, int count, StopCall stop,
                                  KeyframeSink sink, void *context, char *error, int error_size) {
    {
        std::lock_guard<std::mutex> lock(g_libraries_lock);
        if (!g_demux_ready) {
            copy_text(error, error_size, g_demux_error);
            return NVF_ERROR;
        }
    }
    std::string why;
    int result;
    {
        KeyframeDecode k;
        result = sample_keyframes(k, path, times_us, count, stop, sink, context, why);
    }
    copy_text(error, error_size, why);
    return result;
}

// For each of `previews` times, in order: the lumas of the `count` pictures
// ffmpeg.exe's `-ss <start> -noautorotate -i <path> -map 0:V:0 -frames:v
// <count> -vf extractplanes=y -fps_mode passthrough` gives
// (crop_previews.cpp's preview_command in software: a black-bar preview's own
// frames, from the keyframe the seek lands on, those before the time
// trimmed), each at 8 bits where `target` says, decoded here on `threads`
// threads instead (FFmpeg's own decoders: H.264, HEVC, VP9, MPEG-2): one
// preview's after another's, each once. Only for the first times, whose seeks
// land on one keyframe, one at least: those are decoded once for them all.
// Before the lumas are written, all known to be ffmpeg.exe's, `pictures`
// gets how many each time has: -1 for those not decoded.
// NVF_FRAME: `count` each (stopped, those that had them by then); NVF_END: the
// file ended first; NVF_ABORTED: stopped before any had (`stop` as
// nvf_keyframe_luma's); NVF_ERROR: left to ffmpeg.exe, why
// in `error`.
NVF_API int nvf_previews_luma(const char *path, const long long *starts_us, int previews, int count, int threads,
                              StopCall stop, LumaTarget target, void *context, int *pictures, char *error,
                              int error_size) {
    {
        std::lock_guard<std::mutex> lock(g_libraries_lock);
        if (!g_demux_ready) {
            copy_text(error, error_size, g_demux_error);
            return NVF_ERROR;
        }
    }
    const bool none = previews < 1 || count < 1;
    std::string why = none ? "no pictures asked for" : "";
    int result = none ? NVF_ERROR : kDecodeInFull;
    const std::vector<long long> starts(starts_us, starts_us + std::max(0, previews));
    const size_t each = static_cast<size_t>(std::max(0, count));
    for (bool skip = true; result == kDecodeInFull; skip = false) {
        KeyframeDecode k;
        k.kept.resize(starts.size() * each);
        size_t answered = 0;
        result = decode_frames(k, path, starts, each, threads, skip, stop, context, answered, why);
        if (result == NVF_FRAME || result == NVF_END) {
            for (size_t i = 0; i < starts.size(); i++) {
                const auto begin = k.kept.begin() + static_cast<std::ptrdiff_t>(i * each);
                const auto kept = std::count_if(begin, begin + count, [](const AVFrame *picture) { return picture; });
                pictures[i] = i < answered ? static_cast<int>(kept) : -1;
            }
            // The decoder's own pictures, a third of the memory held, freed before the lumas take theirs (an error it
            // reports from here on is a later picture's)
            k.past_keyframe = !k.failure();
            g_av.avcodec_free_context(&k.decoder);
            for (size_t at = 0; at < answered * each; at++) {
                if (!k.kept[at]) continue;  // the file ended first
                const int written = write_luma(k, k.kept[at], target, context, why);
                if (written != NVF_FRAME) {
                    result = written;
                    break;
                }
            }
        }
    }
    copy_text(error, error_size, why);
    return result;
}

NVF_API int nvf_list_packets(const char *path, const char *format_name, const PacketQuery *query, StopCall stop,
                             PacketSink sink, void *context, char *error, int error_size) {
    if (query == nullptr || query->size != static_cast<int>(sizeof(PacketQuery))) {
        copy_text(error, error_size, "the app and the software decoder are of other builds");
        return NVF_ERROR;
    }
    {
        std::lock_guard<std::mutex> lock(g_libraries_lock);
        if (!g_demux_ready) {
            copy_text(error, error_size, g_demux_error);
            return NVF_ERROR;
        }
    }
    std::string why;
    int result;
    {
        KeyframeDecode k;
        result = list_packets(k, path, format_name, *query, stop, sink, context, why);
    }
    copy_text(error, error_size, why);
    return result;
}

namespace {

// Which library decodes a video of `params`: libavcodec, dav1d or splot in
// software, or libavcodec with VideoToolbox when asked.
Engine software_engine(int codec) {
    return codec == CODEC_AV1 ? Engine::dav1d : codec == CODEC_AV2 ? Engine::splot : Engine::libavcodec;
}

// Whether `codec` is decoded here, or why not.
bool decodes(int codec, std::string &why) {
    std::lock_guard<std::mutex> lock(g_libraries_lock);
    if (codec == CODEC_AV1 || codec == CODEC_AV2) {
        const bool ready = codec == CODEC_AV1 ? g_dav1d_ready : g_splot_ready;
        if (!ready) why = codec == CODEC_AV2 && !g_splot_missing.empty() ? g_splot_missing : g_libraries_error;
        return ready;
    }
    if (!g_av_ready) {
        why = g_libraries_error;
        return false;
    }
    const char *name = decoder_name(codec);
    if (!name || !g_av.avcodec_find_decoder_by_name(name)) {
        why = "no software decoder for this codec";
        return false;
    }
    return true;
}

// Starts dav1d (AV1) or splot (AV2), the film grain added unless the video
// is scored without it. False (why) where it cannot start.
bool open_dav_or_splot(Decoder *d, bool apply_grain, std::string &why) {
    const bool dav1d = d->engine == Engine::dav1d;
    if (dav1d ? open_dav(d, g_dav1d, apply_grain) : open_splot(d, apply_grain)) return true;
    why = std::string(dav1d ? "dav1d" : "splot") + " could not start";
    return false;
}

}  // namespace

// nvf_open's and the GPU decoders': the decoder of a video by `engine`,
// software_engine's, VideoToolbox's or Vulkan's.
static void *open_decoder(const Params *params, const StreamFormat &format, Engine engine, char *error,
                          int error_size) {
    if (const char *problem = params_problem(*params, true)) {
        copy_text(error, error_size, problem);
        return nullptr;
    }
    std::string why;
    if (!(engine == Engine::videotoolbox ? decodes_with_videotoolbox(*params, why)
          : engine == Engine::vulkan     ? decodes_with_vulkan(*params, why)
                                         : decodes(params->codec, why))) {
        copy_text(error, error_size, why);
        return nullptr;
    }
    Decoder *d = allocate_decoder(*params, format, engine);
    const GrainDecoding grain = grain_decoding(params->codec == CODEC_VVC, params->film_grain);
    const bool dav_or_splot = d->engine == Engine::dav1d || d->engine == Engine::splot;
    const bool opened = prepare_scaling(d, why) && (dav_or_splot ? open_dav_or_splot(d, grain.apply_grain, why)
                                                                 : open_libavcodec(d, *params, grain, why));
    if (!opened) {
        copy_text(error, error_size, why);
        destroy(d);
        return nullptr;
    }
    return d;
}

NVF_API void *nvf_open(const Params *params, char *error, int error_size) {
    return open_decoder(params, StreamFormat{}, software_engine(params->codec), error, error_size);
}

// Whether `engine` is given a `codec` video of ChromaFormat `chroma` at
// `bit_depth`: 4:2:0, and in software 4:2:2 and 4:4:4 of any codec; on the GPU
// 10-bit ProRes 422, and H.265's with VideoToolbox.
static bool takes_layout(Engine engine, int codec, int bit_depth, int chroma) {
    if (chroma == CHROMA_420) return true;
    if (chroma != CHROMA_422 && chroma != CHROMA_444) return false;
    if (!decodes_on_gpu(engine)) return true;
    if (codec == CODEC_PRORES) return chroma == CHROMA_422 && bit_depth == 10;
    return engine == Engine::videotoolbox && codec == CODEC_HEVC;
}

// open_decoder for a video whose chroma format `format` says (takes_layout);
// cropped on even rows and columns as every other.
static void *open_stream_decoder(const Params *params, const StreamFormat *format, Engine engine, char *error,
                                 int error_size) {
    const bool known = takes_layout(engine, params->codec, params->bit_depth, format->chroma);
    const bool asked = format->out_chroma == CHROMA_420 || format->out_chroma == format->chroma;
    if (!known || !asked) {
        copy_text(error, error_size, "this chroma format is not decoded here");
        return nullptr;
    }
    return open_decoder(params, *format, engine, error, error_size);
}

NVF_API void *nvf_open_stream(const Params *params, const StreamFormat *format, char *error, int error_size) {
    return open_stream_decoder(params, format, software_engine(params->codec), error, error_size);
}

#ifdef _WIN32
// The decoder of a 4:2:2 ProRes video by FFmpeg's Vulkan decoder, on Vulkan's GPU number Params::device: the app's
// "vulkan" decoder (gpu_decoders.cpp), which shares this library with the software one.
NVF_API void *nvf_open_vulkan_stream(const Params *params, const StreamFormat *format, char *error, int error_size) {
    return open_stream_decoder(params, format, Engine::vulkan, error, error_size);
}
#endif

#ifdef __APPLE__
// The decoder of a video VideoToolbox decodes: the app's "apple" decoder
// (gpu_decoders.cpp), which shares this library with the software one.
NVF_API void *nvf_open_videotoolbox(const Params *params, char *error, int error_size) {
    return open_decoder(params, StreamFormat{}, Engine::videotoolbox, error, error_size);
}

NVF_API void *nvf_open_videotoolbox_stream(const Params *params, const StreamFormat *format, char *error,
                                           int error_size) {
    return open_stream_decoder(params, format, Engine::videotoolbox, error, error_size);
}
#endif

NVF_API int nvf_push(void *handle, const unsigned char *data, int size, long long pts) {
    Decoder *d = static_cast<Decoder *>(handle);
    if (d->stopped()) return d->aborted ? NVF_ABORTED : NVF_ERROR;
    if (size <= 0) {
        // libavcodec takes an empty packet for the end of the stream.
        d->fail("the video has an empty packet");
        return NVF_ERROR;
    }
    if (d->engine == Engine::dav1d) {
        push_dav(d, g_dav1d, data, size, pts);
    } else if (d->engine == Engine::splot) {
        push_splot(d, data, size, pts);
    } else {
#ifdef _WIN32
        const int spare = d->engine == Engine::vulkan ? VULKAN_PACKET_SPARE : 0;
#else
        const int spare = 0;
#endif
        if (g_av.av_new_packet(d->packet, size + spare) < 0) {
            d->fail("out of memory");
            return NVF_ERROR;
        }
        memcpy(d->packet->data, data, static_cast<size_t>(size));
        memset(d->packet->data + size, 0, static_cast<size_t>(spare));
        d->packet->size = size;
        d->packet->pts = pts;
        d->packet->dts = AV_NOPTS_VALUE;
        send_packet(d, d->packet);
        g_av.av_packet_unref(d->packet);
    }
    std::lock_guard<std::mutex> guard(d->mutex);
    return d->aborted ? NVF_ABORTED : d->failed ? NVF_ERROR : 0;
}

NVF_API int nvf_finish(void *handle) {
    Decoder *d = static_cast<Decoder *>(handle);
    if (!d->stopped()) {
        if (d->engine == Engine::dav1d) {
            drain_pictures(d, g_dav1d);
        } else if (d->engine == Engine::splot) {
            finish_splot(d);
        } else {
            send_packet(d, nullptr);
        }
    }
    std::lock_guard<std::mutex> guard(d->mutex);
    d->ended = true;
    d->changed.notify_all();
    return d->aborted ? NVF_ABORTED : d->failed ? NVF_ERROR : 0;
}

NVF_API int nvf_pop(void *handle, int timeout_ms, int *slot, long long *pts) {
    return static_cast<Decoder *>(handle)->pop(timeout_ms, slot, pts);
}

// Whether nvf_download only copies the planes: neither scaled nor widened, 10-bit samples kept in the low bits.
static bool copied_as_is(const Params &p) {
    return !is_scaled(p) && !p.widen && (p.bit_depth == 8 || p.shift != 0);
}

// Copies the slot's picture, cropped (and scaled) and planes packed, into `host`.
NVF_API int nvf_download(void *handle, int slot, void *host) {
    Decoder *d = static_cast<Decoder *>(handle);
    Slot *held = held_slot(d, slot);
    if (!held) return NVF_ERROR;
    uint8_t *out = static_cast<uint8_t *>(host);
    if (is_scaled(d->params)) {
        memcpy(out, held->scaled.data(), held->scaled.size());
        return 0;
    }
#ifdef __APPLE__
    if (d->engine == Engine::videotoolbox && d->format.chroma == CHROMA_420)
        return download_videotoolbox(d, *held, out);
#endif
#ifdef _WIN32
    const bool chroma_kept = !d->params.luma_only && !d->makes_chroma();
    if (d->engine == Engine::vulkan && copied_as_is(d->params) &&
        d->vulkan->copy_to_pinned(held->frame, {true, chroma_kept}, out)) {
        // (4:2:0 chroma was made as the picture was decoded: make_chroma)
        if (d->makes_chroma()) memcpy(out + frame_bytes(d->params) - held->chroma.size(), held->chroma.data(), held->chroma.size());
        return 0;
    }
#endif
    const bool read = read_crop(d, *held, Reading::download, [&](const CroppedPicture &crop) {
        convert_planar(d->params, with_made_chroma(d, *held, crop), out);
    });
    return read ? 0 : NVF_ERROR;
}

// The stream's own U and V of a slot's 4:2:2 or 4:4:4 picture, cropped, packed, as nvf_download would give them.
NVF_API int nvf_download_own_chroma(void *handle, int slot, void *u, void *v) {
    Decoder *d = static_cast<Decoder *>(handle);
    Slot *held = held_slot(d, slot);
    if (!held || is_scaled(d->params) || d->format.chroma == CHROMA_420) return NVF_ERROR;
#ifdef _WIN32
    if (d->engine == Engine::vulkan && copied_as_is(d->params)) {
        // By the GPU, straight into memory it knows (nvf_pin), where V follows U
        const size_t samples = static_cast<size_t>(chroma_columns(d->params.crop_w, d->format.chroma)) *
                               chroma_rows(d->params.crop_h, d->format.chroma);
        uint8_t *first = static_cast<uint8_t *>(u);
        if (v == first + samples * (d->params.bit_depth > 8 ? 2 : 1) &&
            d->vulkan->copy_to_pinned(held->frame, {false, true}, first)) {
            return 0;
        }
    }
#endif
    const bool read = read_crop(d, *held, Reading::chroma, [&](const CroppedPicture &crop) {
        convert_chroma(d->params, crop, static_cast<uint8_t *>(u), static_cast<uint8_t *>(v));
    });
    return read ? 0 : NVF_ERROR;
}

// The crop of the slot's picture where the decoder holds it, for a caller
// that reads it there rather than download it: each plane's first sample and
// the bytes from one row to the next, valid until nvf_release. Only for a
// picture nvf_download would only copy (copied_as_is); NVF_ERROR
// otherwise. The app's decoder_choice.cpp can_lend_planes has the same rule.
NVF_API int nvf_slot_planes(void *handle, int slot, const void **planes, long long *pitches) {
    Decoder *d = static_cast<Decoder *>(handle);
    const std::optional<CroppedPicture> picture = copied_as_is(d->params) ? held_picture(d, slot) : std::nullopt;
    if (!picture) return NVF_ERROR;
    for (int c = 0; c < 3; c++) {
        planes[c] = picture->plane[c];
        pitches[c] = picture->pitch[c];
    }
    return 0;
}

#ifdef _WIN32
// The decoder where its pictures are on the GPU, for what only those do; null for the others.
static Decoder *vulkan_decoder(void *handle) {
    Decoder *d = static_cast<Decoder *>(handle);
    return d->engine == Engine::vulkan ? d : nullptr;
}

// The held picture's luma into memory nvf_import_vulkan imported. `value`: not waited for (nvf_copy_luma_async), what
// the timeline semaphore reaches once the copy is done.
static int copy_luma(void *handle, int slot, unsigned long long address, long long pitch, uint64_t *value) {
    Decoder *d = vulkan_decoder(handle);
    Slot *held = d && copied_as_is(d->params) ? held_slot(d, slot) : nullptr;
    if (!held) return NVF_ERROR;
    if (d->vulkan->copy_luma(held->frame, address, pitch, value)) return 0;
    d->fail("copying a picture on the GPU failed");
    return NVF_ERROR;
}

NVF_API int nvf_copy_luma(void *handle, int slot, unsigned long long address, long long pitch) {
    return copy_luma(handle, slot, address, pitch, nullptr);
}

NVF_API int nvf_copy_luma_async(void *handle, int slot, unsigned long long address, long long pitch,
                                unsigned long long *value) {
    uint64_t reached = 0;
    const int result = copy_luma(handle, slot, address, pitch, &reached);
    *value = reached;
    return result;
}

NVF_API int nvf_timeline(void *handle, void **win32_handle) {
    *win32_handle = nullptr;
    return vulkan_decoder(handle) && handover::g_device.timeline ? handover::export_timeline(win32_handle) : -1;
}

NVF_API int nvf_import_vulkan(void *handle, void *win32_handle, unsigned long long bytes, unsigned memory_type,
                              const unsigned char *device_uuid, const unsigned char *driver_uuid,
                              unsigned long long *address, void **memory) {
    if (!vulkan_decoder(handle)) return -1;
    return handover::import_memory(win32_handle, bytes, memory_type, device_uuid, driver_uuid, address, memory);
}

NVF_API void nvf_unimport(void *handle, void *memory) {
    if (vulkan_decoder(handle) && memory) handover::unimport(memory);
}

// System memory nvf_download then has the GPU write straight into (VulkanPictures::copy_to_pinned).
NVF_API int nvf_pin(void *handle, void *host, unsigned long long bytes) {
    return vulkan_decoder(handle) ? handover::pin(host, bytes) : -1;
}

NVF_API int nvf_unpin(void *handle, void *host) { return vulkan_decoder(handle) ? handover::unpin(host) : -1; }
#else
NVF_API int nvf_copy_luma(void *, int, unsigned long long, long long) {
    return NVF_ERROR;  // pictures in system memory: there is no GPU copy to make
}
#endif

NVF_API void nvf_release(void *handle, int slot) {
    Decoder *d = static_cast<Decoder *>(handle);
    if (slot < 0 || slot >= static_cast<int>(d->slots.size())) return;
    Slot &held = d->slots[slot];
    {
        std::lock_guard<std::mutex> guard(d->mutex);
        if (!held.held) return;
    }
    unhold(d, held);  // the decoder's buffer goes back to its pool (thread-safe in both libraries)
    std::lock_guard<std::mutex> guard(d->mutex);
    d->free_slots.push_back(slot);
    d->changed.notify_all();
}

NVF_API void nvf_abort(void *handle) { static_cast<Decoder *>(handle)->abort(); }

NVF_API void nvf_close(void *handle) {
    if (handle) destroy(static_cast<Decoder *>(handle));
}

NVF_API int nvf_error(void *handle, char *out, int size) {
    return static_cast<Decoder *>(handle)->error_text(out, size);
}

NVF_API int nvf_failure_kind(void *handle) { return static_cast<Decoder *>(handle)->kind(); }

#ifdef __APPLE__
// Whether VideoToolbox decodes `codec` at `bit_depth` here: a codec this
// Mac's hardware decodes, 4:2:0 at 8 or 10 bits (ProRes: 4:2:2 at 10), at any
// size it takes (a size it does not is found when it decodes, and FFmpeg
// decodes the video).
NVF_API int nvf_supports_videotoolbox(int, int codec, int bit_depth, int width, int height, char *error,
                                      int error_size) {
    Params p{};
    p.codec = codec;
    std::string why;
    if (!decodes_with_videotoolbox(p, why)) {
        copy_text(error, error_size, why);
        return 0;
    }
    if ((bit_depth != 8 && bit_depth != 10) || width <= 0 || height <= 0) {
        copy_text(error, error_size, "VideoToolbox's decoding here takes 8- and 10-bit 4:2:0 video");
        return 0;
    }
    return 1;
}
#endif

#ifdef __APPLE__
// nvf_supports_videotoolbox for a video of ChromaFormat `chroma`, 4:2:2 or 4:4:4 (takes_layout). The hardware is not
// asked for the layout: an M1 Pro's decodes H.265 in all of them.
NVF_API int nvf_supports_videotoolbox_stream(int device, int codec, int bit_depth, int chroma, int width, int height,
                                             char *error, int error_size) {
    if (takes_layout(Engine::videotoolbox, codec, bit_depth, chroma))
        return nvf_supports_videotoolbox(device, codec, bit_depth, width, height, error, error_size);
    copy_text(error, error_size, "VideoToolbox's decoding here takes 4:2:2 and 4:4:4 of H.265, and ProRes 422");
    return 0;
}
#endif

#ifdef _WIN32
// Whether FFmpeg's Vulkan decoder decodes `codec` at `bit_depth` on Vulkan's GPU number `device` (decodes_with_vulkan);
// a size it does not take is found when it decodes, and the app's CPU decoder then decodes the video.
NVF_API int nvf_supports_vulkan(int device, int codec, int bit_depth, int, int, char *error, int error_size) {
    Params p{};
    p.device = device;
    p.codec = codec;
    p.bit_depth = bit_depth;
    std::string why;
    if (decodes_with_vulkan(p, why)) return 1;
    copy_text(error, error_size, why);
    return 0;
}
#endif

// Whether `codec` at `bit_depth` is decoded here: a codec the libraries decode at 8 or 10 bits, 4:2:0, 4:2:2 or
// 4:4:4 (nvf_open_stream), at any size.
NVF_API int nvf_supports(int, int codec, int bit_depth, int width, int height, char *error, int error_size) {
    std::string why;
    if (!decodes(codec, why)) {
        copy_text(error, error_size, why);
        return 0;
    }
    if ((bit_depth != 8 && bit_depth != 10) || width <= 0 || height <= 0) {
        copy_text(error, error_size, "the software decoder takes 8- and 10-bit video");
        return 0;
    }
    return 1;
}
