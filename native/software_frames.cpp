// software_frames: in-process CPU, macOS VideoToolbox, and Windows Vulkan ProRes decoder library
// implementing the shared C ABI (`decoder_abi.h`), avoiding the ~60-80 fps 4K Windows pipe bottleneck.
//
// Uses dynamically loaded bundled libraries passed via `nvf_set_libraries` (libavcodec/libavutil, dav1d
// for AV1, and optional splot for AV2) without link-time dependencies, checking major API versions at bind time.
// Supports 4:2:0/4:2:2/4:4:4 chroma, stream film grain (`Params::film_grain`), zero-copy plane lending
// (`nvf_slot_planes`), band-parallel CPU scaling (`scale_filter.h`, including two-step resolution tests),
// and in-process libavformat previews/packet listing (`nvf_set_demuxer`).
//
// Damaged streams are handed off to the user's FFmpeg (error concealment varies across FFmpeg versions):
// libavcodec `AV_LOG_ERROR` events and dav1d/splot errors stop decoding so the app can fall back.
//
// Sub-headers in `native/software/`: `libraries.h`, `decoder.h`, `planar_pictures.h`, `libavcodec_decoding.h`,
// `dav1d_decoding.h`, `splot_decoding.h`, `file_reading.h`, `keyframe_previews.h`, `frame_previews.h`,
// `one_keyframe.h`, `sampled_keyframes.h`, `packet_listing.h`, and `vulkan_pictures.h`.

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

// Copies any library-binding error message from `nvf_set_libraries` into `out` and returns its length.
NVF_API int nvf_libraries_error(char *out, int size) {
    std::lock_guard<std::mutex> lock(g_libraries_lock);
    copy_text(out, size, g_libraries_error);
    return static_cast<int>(g_libraries_error.size());
}

// Binds dynamically loaded libavutil, libavcodec, dav1d, and optional splot handles once for the process.
// Returns 0 if all required libraries bound cleanly, or `NVF_ERROR` (details in `nvf_libraries_error`).
NVF_API int nvf_set_libraries(void *avutil, void *avcodec, void *dav1d, void *splot) {
    std::lock_guard<std::mutex> lock(g_libraries_lock);
    if (g_libraries_set) return g_libraries_result;
    g_libraries_set = true;
    std::string missing, problems;
    if (avutil && avcodec) {
        void *u = avutil, *c = avcodec;
        Ffmpeg &a = g_av;
#ifdef __linux__
        decltype(&::av_log_default_callback) original = nullptr;
#endif
        bool bound = bind(u, a.avutil_version, "avutil_version", missing)
                     && bind(u, a.av_frame_alloc, "av_frame_alloc", missing)
                     && bind(u, a.av_frame_get_buffer, "av_frame_get_buffer", missing)
                     && bind(u, a.av_frame_copy_props, "av_frame_copy_props", missing)
                     && bind(u, a.av_frame_remove_side_data, "av_frame_remove_side_data", missing)
                     && bind(u, a.av_frame_apply_cropping, "av_frame_apply_cropping", missing)
                     && bind(u, a.av_frame_free, "av_frame_free", missing)
                     && bind(u, a.av_frame_unref, "av_frame_unref", missing)
                     && bind(u, a.av_frame_move_ref, "av_frame_move_ref", missing)
                     && bind(u, a.av_frame_ref, "av_frame_ref", missing)
                     && bind(u, a.av_dict_set, "av_dict_set", missing) && bind(u, a.av_dict_free, "av_dict_free", missing)
                     && bind(u, a.av_strerror, "av_strerror", missing)
                     && bind(u, a.av_mallocz, "av_mallocz", missing)
                     && bind(u, a.av_log_set_callback, "av_log_set_callback", missing)
#ifdef __linux__
                     && bind(u, original, "av_log_default_callback", missing)
#endif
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
                     && bind(c, a.av_packet_ref, "av_packet_ref", missing)
                     && bind(c, a.av_packet_new_side_data, "av_packet_new_side_data", missing)
                     && bind(c, a.av_packet_unref, "av_packet_unref", missing);
        if (!bound) {
            problems = "FFmpeg's libraries have no " + missing;
        } else if (a.avutil_version() >> 16 != LIBAVUTIL_VERSION_MAJOR
                   || a.avcodec_version() >> 16 != LIBAVCODEC_VERSION_MAJOR) {
            problems = "FFmpeg's libraries are not the version this decoder was built for (libavutil "
                       + std::to_string(a.avutil_version() >> 16) + ", libavcodec "
                       + std::to_string(a.avcodec_version() >> 16) + ")";
        } else {
#ifdef __linux__
            // FFmpeg shares the callback with Video Compare. Its GPU device can log during
            // shutdown after this module has unloaded. Register the reset here, after the
            // library registry and count_errors' state, so both still exist when it runs.
            struct RestoreLog {
                decltype(&::av_log_default_callback) original;
                ~RestoreLog() { g_av.av_log_set_callback(original); }
            };
            static const RestoreLog restore{original};
#endif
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
        g_dav1d_ready = bind_dav1d(dav1d, problems);
    } else {
        problems += (problems.empty() ? "" : "; ") + std::string("dav1d is not bundled");
    }
    g_splot_missing = splot ? "" : "splot is not bundled";
    if (splot) g_splot_ready = bind_splot(splot, problems);
    g_libraries_error = problems.empty() ? "" : problems;
    g_libraries_result = problems.empty() ? 0 : NVF_ERROR;
    return g_libraries_result;
}

// Binds libavformat and extra libavutil/libavcodec symbols once for in-process previews and packet listing.
// Returns 0 on success or `NVF_ERROR` (reason written to `error`).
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

// In-process replacement for `keyframe_preview_command`: seeks `path` (UTF-8) to `start_us` and writes the
// first decoded keyframe's 8-bit luma to `target`. Returns `NVF_FRAME`, `NVF_END`, `NVF_ABORTED`, or `NVF_ERROR`.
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
        // If flushing VVdeC after the keyframe alone produced no picture, retry with following packets.
        if (result == NVF_FRAME || result == NVF_ABORTED || !k.ended_early) break;
    }
    copy_text(error, error_size, why);
    return result;
}

// Samples unique keyframes at `times_us[0..count)` keeping file and decoder open, delivering each luma to `sink`.
// Returns `NVF_END`, `NVF_ABORTED`, `NVF_TIMEOUT` (unindexed file), or `NVF_ERROR` (fall back to FFmpeg).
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

// In-process replacement for `preview_command`: decodes `count` 8-bit luma frames at each leading timestamp
// in `starts_us[0..previews)` sharing the first seek's keyframe, writing per-target counts to `pictures` (-1 if not covered).
// Returns `NVF_FRAME`, `NVF_END`, `NVF_ABORTED`, or `NVF_ERROR` (fall back to FFmpeg).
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
            // Free the decoder context (~1/3 of peak RAM) before allocating output luma buffers; ignore teardown logs.
            k.past_keyframe = !k.failure();
            g_av.avcodec_free_context(&k.decoder);
            for (size_t at = 0; at < answered * each; at++) {
                if (!k.kept[at]) continue;  // File reached EOF before collecting all `count` frames.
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

// Maps a software codec ID to its decode engine (dav1d for AV1, splot for AV2, libavcodec otherwise).
Engine software_engine(int codec) {
    return codec == CODEC_AV1 ? Engine::dav1d : codec == CODEC_AV2 ? Engine::splot : Engine::libavcodec;
}

// Returns true if `codec` can be decoded in software with the bound libraries, or sets `why`.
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

// Opens dav1d (AV1) or splot (AV2) with `apply_grain`, or sets `why` on failure.
bool open_dav_or_splot(Decoder *d, bool apply_grain, std::string &why) {
    const bool dav1d = d->engine == Engine::dav1d;
    if (dav1d ? open_dav1d(d, apply_grain) : open_splot(d, apply_grain)) return true;
    why = std::string(dav1d ? "dav1d" : "splot") + " could not start";
    return false;
}

}  // namespace

// The codecs whose 12-bit video is decoded on the CPU here.
static bool software_takes_12_bits(int codec) {
    return codec == CODEC_PRORES || codec == CODEC_DNXHD || codec == CODEC_HEVC;
}

// Returns true if `engine` gives the pictures of a 12-bit comparison (`shift` 4) as `p` and `format` ask.
static bool takes_12_bit_output(const Params &p, const StreamFormat &format, Engine engine) {
    if (two_steps(p)) return false;
    if (!decodes_on_gpu(engine)) return p.bit_depth == 12 && !p.widen && software_takes_12_bits(p.codec);
    if (engine != Engine::videotoolbox) return false;
    if (p.codec == CODEC_PRORES && p.bit_depth == 12 && format.chroma == CHROMA_444)
        return !is_scaled(p) || format.out_chroma == CHROMA_420;
    const bool raised = p.bit_depth == 8 ? p.widen == WIDEN_SHIFT : p.bit_depth == 10 && !p.widen;
    const bool even = !((p.crop_w | p.crop_h) & 1);
    return raised && !is_scaled(p) && (p.luma_only || (format.chroma == CHROMA_420 && even));
}

// Shared opener for software, VideoToolbox, and Vulkan decoders.
static void *open_decoder(const Params *params, const StreamFormat &format, Engine engine, char *error,
                          int error_size, bool keeps_own_chroma = false) {
    // Only these decoders have 12-bit output: `params_problem` keeps to the 8 and 10 bits that all of them share.
    Params checked = *params;
    if (params->shift == 4) {
        if (!takes_12_bit_output(*params, format, engine)) {
            copy_text(error, error_size, "this 12-bit conversion is not made here");
            return nullptr;
        }
        checked.shift = 0;
        checked.bit_depth = std::min(params->bit_depth, 10);
    }
    if (const char *problem = params_problem(checked, true)) {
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
    d->keeps_own_chroma = keeps_own_chroma;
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

// Returns true if `engine` supports `codec`/`bit_depth`/`chroma` (all 4:2:0; CPU supports 4:2:2/4:4:4;
// GPU supports 10-bit ProRes 422 and VideoToolbox HEVC 4:2:2/4:4:4).
static bool takes_layout(Engine engine, int codec, int bit_depth, int chroma) {
    if (chroma == CHROMA_420) return true;
    if (chroma != CHROMA_422 && chroma != CHROMA_444) return false;
    if (!decodes_on_gpu(engine)) return true;
    if (codec == CODEC_PRORES)
        return (chroma == CHROMA_422 && bit_depth == 10) ||
               (engine == Engine::videotoolbox && chroma == CHROMA_444 && bit_depth == 12);
    return engine == Engine::videotoolbox && codec == CODEC_HEVC;
}

// Validates `format` against `takes_layout` and delegates to `open_decoder`.
static void *open_stream_decoder(const Params *params, const StreamFormat *format, Engine engine, char *error,
                                 int error_size, bool keeps_own_chroma = false) {
    const bool known = takes_layout(engine, params->codec, params->bit_depth, format->chroma);
    const bool asked = format->out_chroma == CHROMA_420 || format->out_chroma == format->chroma;
    if (!known || !asked) {
        copy_text(error, error_size, "this chroma format is not decoded here");
        return nullptr;
    }
    return open_decoder(params, *format, engine, error, error_size, keeps_own_chroma);
}

NVF_API void *nvf_open_stream(const Params *params, const StreamFormat *format, char *error, int error_size) {
    return open_stream_decoder(params, format, software_engine(params->codec), error, error_size);
}

// Like `nvf_open_stream`, but decodes chroma even when `luma_only` is set, for `nvf_download_own_chroma`.
NVF_API void *nvf_open_keeping_chroma(const Params *params, const StreamFormat *format, char *error,
                                      int error_size) {
    return open_stream_decoder(params, format, software_engine(params->codec), error, error_size, true);
}

#if defined(_WIN32) || defined(__linux__)
// Opens FFmpeg's Vulkan 4:2:2 ProRes decoder on Vulkan GPU ordinal `params->device`.
NVF_API void *nvf_open_vulkan_stream(const Params *params, const StreamFormat *format, char *error, int error_size) {
    return open_stream_decoder(params, format, Engine::vulkan, error, error_size);
}
#endif

#ifdef __APPLE__
// Opens macOS VideoToolbox hardware decoder (shares this library with the software decoder).
NVF_API void *nvf_open_videotoolbox(const Params *params, char *error, int error_size) {
    return open_decoder(params, StreamFormat{}, Engine::videotoolbox, error, error_size);
}

NVF_API void *nvf_open_videotoolbox_stream(const Params *params, const StreamFormat *format, char *error,
                                           int error_size) {
    return open_stream_decoder(params, format, Engine::videotoolbox, error, error_size);
}
#endif

// Returns 0 if the decoder can take a packet of `size` bytes, else the status `nvf_push` returns.
static int refuses_packet(Decoder *d, int size) {
    if (const int reason = d->status()) return reason;
    if (size <= 0) {
        // Reject empty packets because libavcodec treats them as EOF flush signals.
        d->fail("the video has an empty packet");
        return NVF_ERROR;
    }
    return 0;
}

NVF_API int nvf_push(void *handle, const unsigned char *data, int size, long long pts) {
    Decoder *d = static_cast<Decoder *>(handle);
    if (const int refused = refuses_packet(d, size)) return refused;
    if (d->engine == Engine::dav1d) {
        push_dav1d(d, data, size, pts);
    } else if (d->engine == Engine::splot) {
        push_splot(d, data, size, pts);
    } else {
#if defined(_WIN32) || defined(__linux__)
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
        if (d->params.codec == CODEC_VVC) d->lcevc.packet(*d->packet, pts, true);
        d->packet->dts = AV_NOPTS_VALUE;
        send_packet(d, d->packet);
        g_av.av_packet_unref(d->packet);
    }
    return d->status();
}

NVF_API int nvf_push_packet(void *handle, const AVPacket *packet, long long pts) {
    Decoder *d = static_cast<Decoder *>(handle);
    d->lcevc.packet(*packet, pts, d->params.codec == CODEC_VVC);
    if (d->engine == Engine::vulkan || d->engine == Engine::dav1d || d->engine == Engine::splot) {
        return nvf_push(handle, packet->data, packet->size, pts);  // Need spare room behind the data, or are not FFmpeg's.
    }
    if (const int refused = refuses_packet(d, packet->size)) return refused;
    if (g_av.av_packet_ref(d->packet, packet) < 0) {
        d->fail("out of memory");
        return NVF_ERROR;
    }
    // What nvf_push gives: data and a time. With the container's flags libavcodec would drop the pictures an edit list
    // hides, which the app expects and leaves out itself.
    d->packet->flags = 0;
    d->packet->pts = pts;
    d->packet->dts = AV_NOPTS_VALUE;
    d->packet->duration = 0;
    send_packet(d, d->packet);
    g_av.av_packet_unref(d->packet);
    return d->status();
}

NVF_API int nvf_finish(void *handle) {
    Decoder *d = static_cast<Decoder *>(handle);
    if (!d->stopped()) {
        if (d->engine == Engine::dav1d) {
            drain_dav1d(d);
        } else if (d->engine == Engine::splot) {
            finish_splot(d);
        } else {
            send_packet(d, nullptr);
        }
    }
    return d->finish();
}

NVF_API int nvf_pop(void *handle, int timeout_ms, int *slot, long long *pts) {
    return static_cast<Decoder *>(handle)->pop(timeout_ms, slot, pts);
}

// Returns true when `nvf_download` needs no scaling, widening, or 10-bit bit-shifting.
static bool copied_as_is(const Params &p) {
    return (p.shift != 4 || p.bit_depth == 12) && !is_scaled(p) && !p.widen && (p.bit_depth == 8 || p.shift != 0);
}

// Downloads the cropped (and optionally scaled) frame in `slot` into tightly packed planar `host`.
NVF_API int nvf_download(void *handle, int slot, void *host) {
    Decoder *d = static_cast<Decoder *>(handle);
    Slot *held = held_slot(d, slot);
    if (!held) return NVF_ERROR;
    uint8_t *out = static_cast<uint8_t *>(host);
    if (is_scaled(d->params) && !d->converts_on_download()) {
        memcpy(out, held->scaled.data(), held->scaled.size());
        return 0;
    }
#ifdef __APPLE__
    if (d->engine == Engine::videotoolbox && (d->format.chroma == CHROMA_420 || d->converts_on_download()))
        return download_videotoolbox(d, *held, out);
#endif
#if defined(_WIN32) || defined(__linux__)
    const bool chroma_kept = !d->params.luma_only && !d->makes_chroma();
    if (d->engine == Engine::vulkan && copied_as_is(d->params) &&
        d->vulkan->copy_to_pinned(held->frame, {true, chroma_kept}, out)) {
        // Append 4:2:0 chroma already downsampled on the decode thread (`make_chroma`).
        if (d->makes_chroma()) memcpy(out + frame_bytes(d->params) - held->chroma.size(), held->chroma.data(), held->chroma.size());
        return 0;
    }
#endif
    const bool read = read_crop(d, *held, Reading::download, [&](const CroppedPicture &crop) {
        convert_planar(d->params, with_made_chroma(d, *held, crop), out);
    });
    return read ? 0 : NVF_ERROR;
}

// Downloads the native 4:2:2 or 4:4:4 U and V planes of an unscaled `slot` into packed buffers `u` and `v`.
NVF_API int nvf_download_own_chroma(void *handle, int slot, void *u, void *v) {
    Decoder *d = static_cast<Decoder *>(handle);
    Slot *held = held_slot(d, slot);
    if (!held || is_scaled(d->params) || d->format.chroma == CHROMA_420) return NVF_ERROR;
#if defined(_WIN32) || defined(__linux__)
    if (d->engine == Engine::vulkan && copied_as_is(d->params)) {
        // Direct GPU transfer into pinned host memory when V immediately follows U.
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

// Exposes read-only pointers and strides to a held software slot's cropped planes (valid until `nvf_release`)
// when no conversion is needed (`copied_as_is`, matching `can_lend_planes` in `decoder_choice.cpp`).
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

#if defined(_WIN32) || defined(__linux__)
// Returns `handle` as `Decoder*` if it is a Vulkan GPU decoder, or nullptr otherwise.
static Decoder *vulkan_decoder(void *handle) {
    Decoder *d = static_cast<Decoder *>(handle);
    return d->engine == Engine::vulkan ? d : nullptr;
}

// Copies `slot`'s luma plane into imported Vulkan memory (`value` non-null requests async timeline signalling).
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

// Pins host memory so `nvf_download` can transfer directly from Vulkan (`VulkanPictures::copy_to_pinned`).
NVF_API int nvf_pin(void *handle, void *host, unsigned long long bytes) {
    return vulkan_decoder(handle) ? handover::pin(host, bytes) : -1;
}

NVF_API int nvf_unpin(void *handle, void *host) { return vulkan_decoder(handle) ? handover::unpin(host) : -1; }
#else
NVF_API int nvf_copy_luma(void *, int, unsigned long long, long long) {
    return NVF_ERROR;  // CPU-only build: no GPU frame to copy.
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
    unhold(d, held);  // Return underlying frame reference to its decoder pool (thread-safe).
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
// Returns 1 if VideoToolbox supports `codec` at `bit_depth` (8 or 10), or 0 with a reason in `error`.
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
// Like `nvf_supports_videotoolbox`, additionally checking `chroma` via `takes_layout`.
NVF_API int nvf_supports_videotoolbox_stream(int device, int codec, int bit_depth, int chroma, int width, int height,
                                             char *error, int error_size) {
    if (codec == CODEC_PRORES && chroma == CHROMA_444 && bit_depth == 12 && width > 0 && height > 0) {
        Params p{};
        p.codec = codec;
        p.bit_depth = bit_depth;
        std::string why;
        if (decodes_with_videotoolbox(p, why)) return 1;
        copy_text(error, error_size, why);
        return 0;
    }
    if (takes_layout(Engine::videotoolbox, codec, bit_depth, chroma))
        return nvf_supports_videotoolbox(device, codec, bit_depth, width, height, error, error_size);
    copy_text(error, error_size, "VideoToolbox's decoding here takes 4:2:2 and 4:4:4 of H.265, and ProRes 422");
    return 0;
}
#endif

#if defined(_WIN32) || defined(__linux__)
// Returns 1 if FFmpeg's Vulkan decoder supports `codec`/`bit_depth` on Vulkan GPU `device`, or 0 with `error`.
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

// Returns 1 if `codec` at `bit_depth` (8, 10, or 12 for some codecs) is supported in software, or 0 with `error`.
NVF_API int nvf_supports(int, int codec, int bit_depth, int width, int height, char *error, int error_size) {
    std::string why;
    if (!decodes(codec, why)) {
        copy_text(error, error_size, why);
        return 0;
    }
    const bool known_depth = bit_depth == 8 || bit_depth == 10 || (bit_depth == 12 && software_takes_12_bits(codec));
    if (!known_depth || width <= 0 || height <= 0) {
        copy_text(error, error_size, "the software decoder does not take this codec at this bit depth");
        return 0;
    }
    return 1;
}
