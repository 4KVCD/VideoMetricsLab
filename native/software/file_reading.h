// Shared libavformat file-reading, seeking, packet reading, decoder setup, and 8-bit luma extraction
// used by black-bar previews (`keyframe_previews.h`, `frame_previews.h`) and packet listing (`packet_listing.h`).
//
// Included by `software_frames.cpp` only (`libraries.h` uses anonymous-namespace globals).

#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "gpu_frames.h"
#include "grain/grain_decoding.h"
#include "software/ffmpeg_headers.h"
#include "software/libraries.h"

namespace {

// Executable name used in fallback reason messages logged by the app.
#ifdef _WIN32
constexpr const char *ffmpeg_program = "ffmpeg.exe";
#else
constexpr const char *ffmpeg_program = "ffmpeg";
#endif

// Codecs supported for in-process keyframe previews: FFmpeg's built-in decoders verified against ffmpeg.exe,
// AV1 via dav1d (bundled FFmpeg's native AV1 decoder is hwaccel-only), and VVC via VVdeC (`grain_decoding`).
bool keyframe_codec(AVCodecID id) {
    return id == AV_CODEC_ID_H264 || id == AV_CODEC_ID_HEVC || id == AV_CODEC_ID_VP9 || id == AV_CODEC_ID_MPEG2VIDEO ||
           id == AV_CODEC_ID_VC1 || id == AV_CODEC_ID_WMV3 || id == AV_CODEC_ID_PRORES ||
           (id == AV_CODEC_ID_AV1 && g_dav1d_ready) ||
           (id == AV_CODEC_ID_VVC && g_av.avcodec_find_decoder_by_name(grain_decoding(true, 0).decoder));
}

// Codecs supported for in-process arbitrary-frame previews (`nvf_previews_luma`); AV1 and VVC use other paths.
bool frames_codec(AVCodecID id) {
    return id == AV_CODEC_ID_H264 || id == AV_CODEC_ID_HEVC || id == AV_CODEC_ID_VP9 || id == AV_CODEC_ID_MPEG2VIDEO ||
           id == AV_CODEC_ID_VC1 || id == AV_CODEC_ID_WMV3 || id == AV_CODEC_ID_PRORES;
}

// Returns true if the container specifies frame cropping side data (Matroska/MP4), which is left to ffmpeg.exe.
bool container_crops(const AVCodecParameters *par) {
    for (int i = 0; i < par->nb_coded_side_data; i++) {
        if (par->coded_side_data[i].type == AV_PKT_DATA_FRAME_CROPPING) return true;
    }
    return false;
}

// Returns the first non-attached-pic video stream index (matching `-map 0:V:0`), or -1 if none.
int first_video(const AVFormatContext *input) {
    for (unsigned i = 0; i < input->nb_streams; i++) {
        const AVStream *stream = input->streams[i];
        if (stream->codecpar->codec_type == AVMEDIA_TYPE_VIDEO && !(stream->disposition & AV_DISPOSITION_ATTACHED_PIC))
            return static_cast<int>(i);
    }
    return -1;
}

// Builds per-stream decoder options matching ffmpeg.exe's `-thread_type slice -skip_frame nokey`
// during `avformat_find_stream_info` (replicating `filter_codec_opts` stream-type filtering).
AVDictionary *probe_options(const AVStream *stream) {
    const AVMediaType type = stream->codecpar->codec_type;
    AVDictionary *options = nullptr;
    if (type != AVMEDIA_TYPE_SUBTITLE) g_av.av_dict_set(&options, "thread_type", "slice", 0);
    if (type != AVMEDIA_TYPE_SUBTITLE && type != AVMEDIA_TYPE_AUDIO) g_av.av_dict_set(&options, "skip_frame", "nokey", 0);
    return options;
}

// RAII wrapper for libavformat/libavcodec state during one preview or packet-listing operation.
struct KeyframeDecode {
    vml_lcevc::Decoder lcevc;
    vml_lcevc::Tracks tracks;
    AVFormatContext *input = nullptr;
    AVCodecContext *decoder = nullptr;
    AVPacket *packet = nullptr;
    AVFrame *frame = nullptr;
    // Errors logged during open/probe (e.g. MPEG-TS cut mid-picture); ignored like ffmpeg.exe does.
    StreamErrors probe_errors;
    // Post-seek errors from decoder and demuxer: unexpected errors fall back to ffmpeg.exe since
    // error concealment differs across FFmpeg versions, while pre-keyframe/header-drop errors are tolerated.
    StreamErrors errors;
    bool at_keyframe = false;  // First keyframe-flagged packet has been seen.
    bool vvdec = false;        // Using VVdeC (`open_keyframe_decoder`).
    bool ended_early = false;  // Sent EOF to VVdeC immediately after the keyframe packet.
    // Set once the keyframe decoded cleanly so subsequent errors belong to later packets.
    bool past_keyframe = false;
    // Decoded frames accumulated by `decode_frames` until all requested previews succeed.
    std::vector<AVFrame *> kept;

    KeyframeDecode() { t_preview_errors = &probe_errors; }
    ~KeyframeDecode() {
        for (AVFrame *&picture : kept) g_av.av_frame_free(&picture);
        if (decoder) g_av.avcodec_free_context(&decoder);  // Joins decoder threads before unregistering `errors`.
        if (input) g_demux.avformat_close_input(&input);
        g_av.av_packet_free(&packet);
        g_av.av_frame_free(&frame);
        t_preview_errors = nullptr;
        std::lock_guard<std::mutex> guard(g_last_error_lock);
        g_streams.erase(&errors);
    }
    KeyframeDecode(const KeyframeDecode &) = delete;
    KeyframeDecode &operator=(const KeyframeDecode &) = delete;

    // Switches error tracking from probe errors to post-seek preview errors.
    void seeked() {
        t_preview_errors = &errors;
        std::lock_guard<std::mutex> guard(g_last_error_lock);
        g_streams.insert(&errors);
    }
    // Resets error counters at the first keyframe packet, discarding pre-keyframe skip errors.
    void at_key_packet() {
        at_keyframe = true;
        std::lock_guard<std::mutex> guard(g_last_error_lock);
        errors = StreamErrors{};
    }
    // Returns a fallback reason if an unexpected FFmpeg error occurred before `past_keyframe`.
    std::optional<std::string> failure() {
        std::lock_guard<std::mutex> guard(g_last_error_lock);
        if (past_keyframe || errors.not_marking == errors.before_headers) return std::nullopt;
        return "FFmpeg reported an error: " + errors.last_other;
    }
    // Returns true if an unexpected FFmpeg error occurred after `past_keyframe`.
    bool errors_past_keyframe() {
        std::lock_guard<std::mutex> guard(g_last_error_lock);
        return past_keyframe && errors.not_marking != errors.before_headers;
    }
    // Returns how many frames were dropped for missing stream headers.
    unsigned dropped_before_headers() {
        std::lock_guard<std::mutex> guard(g_last_error_lock);
        return errors.before_headers;
    }
};

// Stream probing mode: `keyframes` passes `probe_options` (`-skip_frame nokey`); `frames` uses defaults.
enum class Probe { keyframes, frames };

// Opens `path` matching ffmpeg.exe's `ifile_open` and `-map 0:V:0`.
// Returns the video stream index, or `NVF_ERROR` (with `why`) / `NVF_ABORTED`.
int open_video(KeyframeDecode &k, const char *path, Probe probing, StopCall stop, void *context, std::string &why) {
    k.input = g_demux.avformat_alloc_context();
    if (!k.input) {
        why = "out of memory";
        return NVF_ERROR;
    }
    k.input->flags |= AVFMT_FLAG_NONBLOCK;
    k.input->interrupt_callback = {stop, context};
    AVDictionary *format_options = nullptr;
    g_av.av_dict_set(&format_options, "scan_all_pmts", "1", 0);
    int result = g_demux.avformat_open_input(&k.input, path, nullptr, &format_options);
    g_av.av_dict_free(&format_options);
    if (result < 0) {
        why = "the file could not be opened: " + av_error(result);
        return result == AVERROR_EXIT || stop(context) ? NVF_ABORTED : NVF_ERROR;
    }
    // Probe streams (continuing on non-fatal probe errors if streams were found, matching ffmpeg.exe).
    std::vector<AVDictionary *> probe(k.input->nb_streams);
    if (probing == Probe::keyframes) {
        for (unsigned i = 0; i < k.input->nb_streams; i++) probe[i] = probe_options(k.input->streams[i]);
    }
    result = g_demux.avformat_find_stream_info(k.input, probe.data());
    for (AVDictionary *&options : probe) g_av.av_dict_free(&options);
    if (stop(context)) return NVF_ABORTED;
    if (result < 0 && k.input->nb_streams == 0) {
        why = "its streams could not be found: " + av_error(result);
        return NVF_ERROR;
    }
    const int index = first_video(k.input);
    if (index < 0) {
        why = "it has no video stream";
        return NVF_ERROR;
    }
    const AVCodecParameters *par = k.input->streams[index]->codecpar;
    if (probing == Probe::keyframes ? !keyframe_codec(par->codec_id) : !frames_codec(par->codec_id)) {
        why = std::string(probing == Probe::keyframes ? "its codec's keyframes are decoded by "
                                                      : "its codec's own frames are decoded by ") +
              ffmpeg_program;
        return NVF_ERROR;
    }
    if (container_crops(par)) {
        why = "its container crops its pictures";
        return NVF_ERROR;
    }
    return index;
}

// Seeks `k.input` to `start_us` matching ffmpeg.exe's `-ss`. Returns 0, `NVF_ERROR`, or `NVF_ABORTED`.
int seek_to(KeyframeDecode &k, long long start_us, StopCall stop, void *context, std::string &why) {
    // Apply ffmpeg.exe's `dts_heuristic`: back up slightly for DTS-seeking demuxers when any stream has B-frame delay.
    long long target = start_us + (k.input->start_time != AV_NOPTS_VALUE ? k.input->start_time : 0);
    if (!(k.input->iformat->flags & AVFMT_SEEK_TO_PTS)) {
        for (unsigned i = 0; i < k.input->nb_streams; i++) {
            if (k.input->streams[i]->codecpar->video_delay) {
                target -= 3 * AV_TIME_BASE / 23;
                break;
            }
        }
    }
    const int result = g_demux.avformat_seek_file(k.input, -1, INT64_MIN, target, target, 0);
    if (result < 0) {
        // Fall back rather than continuing from where probing stopped.
        why = "it could not be seeked: " + av_error(result);
        return result == AVERROR_EXIT || stop(context) ? NVF_ABORTED : NVF_ERROR;
    }
    return 0;
}

// Marks every stream and program except `index` as discarded.
void discard_all_but(KeyframeDecode &k, int index) {
    for (unsigned i = 0; i < k.input->nb_streams; i++) {
        k.input->streams[i]->discard = static_cast<int>(i) == index ? AVDISCARD_NONE : AVDISCARD_ALL;
    }
    for (unsigned p = 0; p < k.input->nb_programs; p++) {
        AVProgram *program = k.input->programs[p];
        program->discard = AVDISCARD_ALL;
        for (unsigned i = 0; i < program->nb_stream_indexes; i++) {
            if (static_cast<int>(program->stream_index[i]) == index) program->discard = AVDISCARD_DEFAULT;
        }
    }
}

// Opens `path`, seeks to `start_us`, and discards all streams other than the selected video stream.
int open_at(KeyframeDecode &k, const char *path, long long start_us, Probe probing, StopCall stop, void *context,
            std::string &why) {
    const int index = open_video(k, path, probing, stop, context, why);
    if (index < 0) return index;
    if (const int sought = seek_to(k, start_us, stop, context, why); sought < 0) return sought;
    discard_all_but(k, index);
    k.tracks.select(*k.input, index);
    return index;
}

// Reads the next packet for stream `index` into `k.packet`, discarding other streams.
// Returns `NVF_FRAME`, `NVF_END`, `NVF_ABORTED`, or `NVF_ERROR` (with `why`).
int read_stream_packet(KeyframeDecode &k, int index, StopCall stop, void *context, std::string &why) {
    while (true) {
        if (stop(context)) return NVF_ABORTED;
        const int result = k.tracks.read({g_demux.av_read_frame, g_av.av_packet_alloc, g_av.av_packet_free,
                                          g_av.av_packet_unref, g_av.av_packet_ref, g_av.av_packet_new_side_data},
                                         k.input, k.packet);
        if (result == AVERROR(EAGAIN)) {  // Transient EAGAIN; match ffmpeg.exe's 10 ms backoff.
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            continue;
        }
        if (result == AVERROR_EOF) return NVF_END;
        if (result < 0) {
            why = "reading it failed: " + av_error(result);
            return result == AVERROR_EXIT || stop(context) ? NVF_ABORTED : NVF_ERROR;
        }
        if (k.packet->stream_index == index) {
            k.lcevc.packet(*k.packet, k.packet->pts, k.input->streams[index]->codecpar->codec_id == AV_CODEC_ID_VVC);
            // A packet truncated by cancellation is flagged corrupt by libavformat.
            return (k.packet->flags & AV_PKT_FLAG_CORRUPT) && stop(context) ? NVF_ABORTED : NVF_FRAME;
        }
        g_av.av_packet_unref(k.packet);
    }
}

// Starts keyframe error tracking on the first keyframe packet and rejects corrupt packets from that point on.
bool note_key_packet(KeyframeDecode &k, std::string &why) {
    if (!k.at_keyframe && (k.packet->flags & AV_PKT_FLAG_KEY)) k.at_key_packet();
    if (k.at_keyframe && (k.packet->flags & AV_PKT_FLAG_CORRUPT)) {
        why = "a packet of it is damaged";
        return false;
    }
    return true;
}

// Allocates and configures `k.decoder`, `k.packet`, and `k.frame` for `codec` and `stream` (without opening).
bool new_decoder(KeyframeDecode &k, const AVCodec *codec, const AVStream *stream, std::string &why) {
    k.decoder = codec ? g_av.avcodec_alloc_context3(codec) : nullptr;
    k.packet = g_av.av_packet_alloc();
    k.frame = g_av.av_frame_alloc();
    if (!codec || !k.decoder || !k.packet || !k.frame) {
        why = codec ? "out of memory" : "FFmpeg has no decoder for it";
        return false;
    }
    const int result = g_demux.avcodec_parameters_to_context(k.decoder, stream->codecpar);
    if (result < 0) {
        why = "the decoder could not start: " + av_error(result);
        return false;
    }
    k.decoder->opaque = &k.errors;  // Route decoder log errors to `k.errors` (`count_errors`).
    k.decoder->pkt_timebase = stream->time_base;
    leave_out_unread_planes(k.decoder, false);  // Previews and sampled keyframes are luma alone.
    return true;
}

// Opens `k.decoder` with `options` and frees `options`.
bool open_decoder(KeyframeDecode &k, const AVCodec *codec, AVDictionary *options, std::string &why) {
    const int result = g_av.avcodec_open2(k.decoder, codec, &options);
    g_av.av_dict_free(&options);
    if (result < 0) why = "the decoder could not start: " + av_error(result);
    return result >= 0;
}

// Returns the bit depth (8..16) if plane 0 is a plain little-endian packed-byte/word luma plane, or 0 otherwise.
int plain_luma_depth(AVPixelFormat pixel_format) {
    const AVPixFmtDescriptor *format = g_demux.av_pix_fmt_desc_get(pixel_format);
    const int depth = format ? format->comp[0].depth : 0;
    const uint64_t not_plain = AV_PIX_FMT_FLAG_BE | AV_PIX_FMT_FLAG_HWACCEL | AV_PIX_FMT_FLAG_PAL | AV_PIX_FMT_FLAG_BITSTREAM;
    const bool plain = format && depth >= 8 && depth <= 16 && !(format->flags & not_plain)
                       && format->comp[0].plane == 0 && format->comp[0].offset == 0 && format->comp[0].shift == 0
                       && format->comp[0].step == (depth > 8 ? 2 : 1);
    return plain ? depth : 0;
}

// Writes an 8-bit luma plane (right-shifting 9..16-bit samples to match `-vf extractplanes=y` / `Y4mLumaReader`)
// into the buffer returned by `target`. Unsupported formats return `NVF_ERROR` to fall back to ffmpeg.exe.
int write_plane_luma(AVPixelFormat pixel_format, const uint8_t *plane, ptrdiff_t pitch, int width, int height,
                     LumaTarget target, void *context, std::string &why) {
    const char *name = g_demux.av_get_pix_fmt_name(pixel_format);
    const int depth = plain_luma_depth(pixel_format);
    unsigned char *luma = depth && name ? target(context, width, height, name) : nullptr;
    if (!luma) {
        why = std::string("its pictures' format (") + (name ? name : "unknown") + ") is left to " + ffmpeg_program;
        return NVF_ERROR;
    }
    const size_t row_samples = static_cast<size_t>(width);
    for (int row = 0; row < height; row++) {
        const uint8_t *src = plane + static_cast<ptrdiff_t>(row) * pitch;
        unsigned char *out = luma + row * row_samples;
        if (depth == 8) {
            memcpy(out, src, row_samples);
        } else {
            const int shift = depth - 8;
            for (size_t i = 0; i < row_samples; i++) {
                const unsigned value = src[2 * i] | (unsigned{src[2 * i + 1]} << 8);
                out[i] = static_cast<unsigned char>(value >> shift);
            }
        }
    }
    return NVF_FRAME;
}

// Applies unaligned stream cropping to `frame`, checks for decode errors/corruption, and writes 8-bit luma.
int write_luma(KeyframeDecode &k, AVFrame *frame, LumaTarget target, void *context, std::string &why) {
    // Match ffmpeg.exe's exact sample-level cropping.
    if (g_av.av_frame_apply_cropping(frame, AV_FRAME_CROP_UNALIGNED) < 0) {
        why = "its picture could not be cropped";
        return NVF_ERROR;
    }
    if (const std::optional<std::string> failed = k.failure()) {
        why = *failed;
        return NVF_ERROR;
    }
    if (frame->flags & AV_FRAME_FLAG_CORRUPT) {
        why = "FFmpeg found its picture damaged";
        return NVF_ERROR;
    }
    if (!k.lcevc.apply(frame_api(), *frame, why)) return NVF_ERROR;
    return write_plane_luma(static_cast<AVPixelFormat>(frame->format), frame->data[0], frame->linesize[0],
                            frame->width, frame->height, target, context, why);
}

}  // namespace
