// Reading a video file with the app's libavformat, as ffmpeg.exe reads it: what
// the black-bar previews (keyframe_previews.h, frame_previews.h) and the packet
// listing (packet_listing.h) share. Opening and seeking it, its packets, its
// errors, a decoder for it, and the luma of a picture written out.
//
// Included by software_frames.cpp only: the libraries and the error counts are
// variables of an unnamed namespace (libraries.h), so a second file including it
// (native/ is on the app's include path) would silently get its own, never set.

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

// The FFmpeg program, as the reasons for leaving a video to it name it (the
// app logs them): ffmpeg.exe on Windows, ffmpeg elsewhere.
#ifdef _WIN32
constexpr const char *ffmpeg_program = "ffmpeg.exe";
#else
constexpr const char *ffmpeg_program = "ffmpeg";
#endif

// The codecs whose keyframes are decoded here, each by the app's decoder of
// it: FFmpeg's own for those whose previews were checked against
// ffmpeg.exe's; AV1 by dav1d where it is loaded, as ffmpeg.exe's libdav1d
// decodes it (this FFmpeg's own AV1 decoder only drives a GPU's); VVC by
// VVdeC (grain_decoding's decoder), as the app decodes every VVC video.
bool keyframe_codec(AVCodecID id) {
    return id == AV_CODEC_ID_H264 || id == AV_CODEC_ID_HEVC || id == AV_CODEC_ID_VP9 || id == AV_CODEC_ID_MPEG2VIDEO ||
           id == AV_CODEC_ID_PRORES || (id == AV_CODEC_ID_AV1 && g_dav1d_ready) ||
           (id == AV_CODEC_ID_VVC && g_av.avcodec_find_decoder_by_name(grain_decoding(true, 0).decoder));
}

// Whether a codec's own-frame previews (nvf_previews_luma) are decoded here:
// FFmpeg's own decoders, which ffmpeg.exe uses too. AV1 (ffmpeg.exe's
// libdav1d) and VVC (VVdeC, fed by the app: crop_sampling.cpp's
// app_decoder_previews) are not.
bool frames_codec(AVCodecID id) {
    return id == AV_CODEC_ID_H264 || id == AV_CODEC_ID_HEVC || id == AV_CODEC_ID_VP9 || id == AV_CODEC_ID_MPEG2VIDEO ||
           id == AV_CODEC_ID_PRORES;
}

// Whether the container crops the stream's pictures (Matroska's or MP4's
// cropping), which ffmpeg.exe does with a filter of its own.
bool container_crops(const AVCodecParameters *par) {
    for (int i = 0; i < par->nb_coded_side_data; i++) {
        if (par->coded_side_data[i].type == AV_PKT_DATA_FRAME_CROPPING) return true;
    }
    return false;
}

// The stream `-map 0:V:0` picks: the first video stream that is not a
// picture attached (a cover); -1 for none.
int first_video(const AVFormatContext *input) {
    for (unsigned i = 0; i < input->nb_streams; i++) {
        const AVStream *stream = input->streams[i];
        if (stream->codecpar->codec_type == AVMEDIA_TYPE_VIDEO && !(stream->disposition & AV_DISPOSITION_ATTACHED_PIC))
            return static_cast<int>(i);
    }
    return -1;
}

// The options ffmpeg.exe's `-thread_type slice -skip_frame nokey` give a
// stream's decoder while avformat_find_stream_info probes it, as its
// filter_codec_opts leaves them: an option goes to the streams of the types
// it is for (skip_frame: video; thread_type: video and audio; both: data,
// whose type no option names).
AVDictionary *probe_options(const AVStream *stream) {
    const AVMediaType type = stream->codecpar->codec_type;
    AVDictionary *options = nullptr;
    if (type != AVMEDIA_TYPE_SUBTITLE) g_av.av_dict_set(&options, "thread_type", "slice", 0);
    if (type != AVMEDIA_TYPE_SUBTITLE && type != AVMEDIA_TYPE_AUDIO) g_av.av_dict_set(&options, "skip_frame", "nokey", 0);
    return options;
}

// One keyframe preview's FFmpeg state, freed however it ends.
struct KeyframeDecode {
    AVFormatContext *input = nullptr;
    AVCodecContext *decoder = nullptr;
    AVPacket *packet = nullptr;
    AVFrame *frame = nullptr;
    // The errors reported while the file is opened and probed: from the
    // file's start, not the keyframe's (an MPEG-TS cut mid-picture), and
    // ffmpeg.exe goes on after them.
    StreamErrors probe_errors;
    // Those from the keyframe's packet on, the decoder's (its context's
    // opaque) and the demuxer's: any that may tell of damage leaves the
    // preview to ffmpeg.exe, as damage is concealed differently by other
    // FFmpeg versions. Not those of the packets before it, which the decoder
    // skips, nor "mmco: ...", nor those of pictures dropped whole before the
    // stream's headers (lacks_headers), which every version drops alike: a
    // seek into an MPEG-TS or MPEG-PS lands between keyframes, or on one
    // whose headers came before it, as ffmpeg.exe's does.
    StreamErrors errors;
    bool at_keyframe = false;  // the first packet flagged as a keyframe has been sent
    bool vvdec = false;        // decoded by VVdeC (open_keyframe_decoder)
    bool ended_early = false;  // VVdeC was told no packet follows the keyframe's (decode_keyframe)
    // The keyframe's packet was decoded with no error reported: those
    // reported from here on are the packets' after it (decode_keyframe)
    bool past_keyframe = false;
    // Own-frame previews' pictures (decode_frames), one preview's after
    // another's (null: none yet), held until all are known to be ffmpeg.exe's
    std::vector<AVFrame *> kept;

    KeyframeDecode() { t_preview_errors = &probe_errors; }
    ~KeyframeDecode() {
        for (AVFrame *&picture : kept) g_av.av_frame_free(&picture);
        if (decoder) g_av.avcodec_free_context(&decoder);  // its threads joined: no log names `errors` after
        if (input) g_demux.avformat_close_input(&input);
        g_av.av_packet_free(&packet);
        g_av.av_frame_free(&frame);
        t_preview_errors = nullptr;
        std::lock_guard<std::mutex> guard(g_last_error_lock);
        g_streams.erase(&errors);
    }
    KeyframeDecode(const KeyframeDecode &) = delete;
    KeyframeDecode &operator=(const KeyframeDecode &) = delete;

    // The errors from here on are the preview's own.
    void seeked() {
        t_preview_errors = &errors;
        std::lock_guard<std::mutex> guard(g_last_error_lock);
        g_streams.insert(&errors);
    }
    // The errors so far forgotten: those of the packets before the keyframe's.
    void at_key_packet() {
        at_keyframe = true;
        std::lock_guard<std::mutex> guard(g_last_error_lock);
        errors = StreamErrors{};
    }
    // Why the preview is left to ffmpeg.exe, if an error says it should be.
    std::optional<std::string> failure() {
        std::lock_guard<std::mutex> guard(g_last_error_lock);
        if (past_keyframe || errors.not_marking == errors.before_headers) return std::nullopt;
        return "FFmpeg reported an error: " + errors.last_other;
    }
    // Whether FFmpeg reported an error past_keyframe.
    bool errors_past_keyframe() {
        std::lock_guard<std::mutex> guard(g_last_error_lock);
        return past_keyframe && errors.not_marking != errors.before_headers;
    }
    // How many pictures were dropped for want of the stream's headers.
    unsigned dropped_before_headers() {
        std::lock_guard<std::mutex> guard(g_last_error_lock);
        return errors.before_headers;
    }
};

// How open_at probes a file's streams: with the decoder options of a
// keyframe preview's command (probe_options), or with none, as an own-frame
// preview's command (crop_previews.cpp's preview_command) leaves them. The
// probe sets the stream's video_delay, which the seek and the decoder use.
enum class Probe { keyframes, frames };

// Opens `path` as ffmpeg.exe opens it (ffmpeg_demux.c's ifile_open), its stream picked as `-map 0:V:0` picks
// it. The stream's index, or NVF_ERROR (why) or NVF_ABORTED.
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
    // Probed with each stream's decoder options (a run that finds no
    // parameters goes on, as ffmpeg.exe goes on, if there are streams).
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

// Seeks the open file to `start_us` as ffmpeg.exe's `-ss` does (an accurate seek seeks the same way). 0, or
// NVF_ERROR (why) or NVF_ABORTED.
int seek_to(KeyframeDecode &k, long long start_us, StopCall stop, void *context, std::string &why) {
    // From the file's start time; a stream that holds pictures back has its
    // packets' decode times earlier than their pictures' times, so a demuxer
    // that seeks by decode time seeks a little earlier (ffmpeg.exe's
    // "dts_heuristic").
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
        // ffmpeg.exe would read on from where the probe left off
        why = "it could not be seeked: " + av_error(result);
        return result == AVERROR_EXIT || stop(context) ? NVF_ABORTED : NVF_ERROR;
    }
    return 0;
}

// Every stream but `index` passed over as the file is read.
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

// open_video, then at `start_us`, the other streams discarded.
int open_at(KeyframeDecode &k, const char *path, long long start_us, Probe probing, StopCall stop, void *context,
            std::string &why) {
    const int index = open_video(k, path, probing, stop, context, why);
    if (index < 0) return index;
    if (const int sought = seek_to(k, start_us, stop, context, why); sought < 0) return sought;
    discard_all_but(k, index);
    return index;
}

// The next packet of stream `index` into k.packet, the other streams'
// passed over, as ffmpeg.exe reads them. NVF_FRAME: one read; NVF_END: the
// file ended; NVF_ABORTED; NVF_ERROR (why).
int read_stream_packet(KeyframeDecode &k, int index, StopCall stop, void *context, std::string &why) {
    while (true) {
        if (stop(context)) return NVF_ABORTED;
        const int result = g_demux.av_read_frame(k.input, k.packet);
        if (result == AVERROR(EAGAIN)) {  // not from a file; ffmpeg.exe waits as long
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            continue;
        }
        if (result == AVERROR_EOF) return NVF_END;
        if (result < 0) {
            why = "reading it failed: " + av_error(result);
            return result == AVERROR_EXIT || stop(context) ? NVF_ABORTED : NVF_ERROR;
        }
        if (k.packet->stream_index == index) {
            // One cut short by the stop is given as damaged
            return (k.packet->flags & AV_PKT_FLAG_CORRUPT) && stop(context) ? NVF_ABORTED : NVF_FRAME;
        }
        g_av.av_packet_unref(k.packet);
    }
}

// The packet just read noted: the first flagged as a keyframe's starts the
// preview's errors (at_key_packet). False (why) where it is damaged and is
// that keyframe's or one after it.
bool note_key_packet(KeyframeDecode &k, std::string &why) {
    if (!k.at_keyframe && (k.packet->flags & AV_PKT_FLAG_KEY)) k.at_key_packet();
    if (k.at_keyframe && (k.packet->flags & AV_PKT_FLAG_CORRUPT)) {
        why = "a packet of it is damaged";
        return false;
    }
    return true;
}

// k's decoder of `codec` (null: FFmpeg has none) for `stream`, not yet
// opened: the stream's parameters given, its errors the preview's, its
// times in the stream's time base; k's packet and frame too.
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
    k.decoder->opaque = &k.errors;  // its errors are the preview's (count_errors)
    k.decoder->pkt_timebase = stream->time_base;
    return true;
}

// Opens new_decoder's decoder with `options`, which it frees.
bool open_decoder(KeyframeDecode &k, const AVCodec *codec, AVDictionary *options, std::string &why) {
    const int result = g_av.avcodec_open2(k.decoder, codec, &options);
    g_av.av_dict_free(&options);
    if (result < 0) why = "the decoder could not start: " + av_error(result);
    return result >= 0;
}

// The depth of a format whose first plane is the luma alone, one sample to a byte or a word (RGB's gbrp has G
// there); 0 for any other, which is left to ffmpeg.exe.
int plain_luma_depth(AVPixelFormat pixel_format) {
    const AVPixFmtDescriptor *format = g_demux.av_pix_fmt_desc_get(pixel_format);
    const int depth = format ? format->comp[0].depth : 0;
    const uint64_t not_plain = AV_PIX_FMT_FLAG_BE | AV_PIX_FMT_FLAG_HWACCEL | AV_PIX_FMT_FLAG_PAL | AV_PIX_FMT_FLAG_BITSTREAM;
    const bool plain = format && depth >= 8 && depth <= 16 && !(format->flags & not_plain)
                       && format->comp[0].plane == 0 && format->comp[0].offset == 0 && format->comp[0].shift == 0
                       && format->comp[0].step == (depth > 8 ? 2 : 1);
    return plain ? depth : 0;
}

// plane at `plane`, `pitch` bytes a row, written where `target` says, at 8
// bits: as it is, or its 9- to 16-bit samples shifted down, as ffmpeg.exe's
// `-vf extractplanes=y` gives it and Y4mLumaReader reads it. Of a format with
// plain_luma_depth alone; another is left to ffmpeg.exe.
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

// The luma of `frame` (decoded by libavcodec, not yet cropped) written as
// write_plane_luma writes it.
int write_luma(KeyframeDecode &k, AVFrame *frame, LumaTarget target, void *context, std::string &why) {
    // ffmpeg.exe crops by the stream's numbers to the sample (not aligned)
    if (g_demux.av_frame_apply_cropping(frame, AV_FRAME_CROP_UNALIGNED) < 0) {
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
    return write_plane_luma(static_cast<AVPixelFormat>(frame->format), frame->data[0], frame->linesize[0],
                            frame->width, frame->height, target, context, why);
}

}  // namespace
