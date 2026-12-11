// A black-bar preview made from the keyframe the seek lands on
// (nvf_keyframe_luma): decoded by libavcodec, VVdeC or, for AV1, dav1d.
//
// Included by software_frames.cpp only: the libraries and the error counts are
// variables of an unnamed namespace (libraries.h), so a second file including it
// (native/ is on the app's include path) would silently get its own, never set.

#pragma once

#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>

#include "dav1d/dav1d_api.h"
#include "gpu_frames.h"
#include "grain/grain_decoding.h"
#include "software/ffmpeg_headers.h"
#include "software/file_reading.h"
#include "software/libraries.h"

namespace {

// The decoder of `stream` as ffmpeg.exe's `-thread_type slice -skip_frame
// nokey` opens it (ffmpeg_dec.c's dec_open): keyframes alone, on slice
// threads (`threads` as the option takes them); its pictures' cropping applied
// by the caller.
bool open_keyframe_decoder(KeyframeDecode &k, const AVStream *stream, const char *threads, std::string &why) {
    // VVdeC's pictures without their grain, as the app's feed gave VVC's
    // previews before; it decodes every picture (no skip_frame), so only
    // its key frames are taken (decode_keyframe).
    const GrainDecoding vvc = grain_decoding(true, 0);
    k.vvdec = stream->codecpar->codec_id == AV_CODEC_ID_VVC;
    const AVCodec *codec = k.vvdec ? g_av.avcodec_find_decoder_by_name(vvc.decoder)
                                   : g_demux.avcodec_find_decoder(stream->codecpar->codec_id);
    if (!new_decoder(k, codec, stream, why)) return false;
    AVDictionary *options = nullptr;
    g_av.av_dict_set(&options, "threads", threads, 0);
    g_av.av_dict_set(&options, "thread_type", "slice", 0);
    g_av.av_dict_set(&options, "skip_frame", "nokey", 0);
    g_av.av_dict_set(&options, "apply_cropping", "0", 0);
    if (k.vvdec) {
        // Several previews decode at once (keyframe_preview_jobs, as many
        // as VVdeC's memory allows): two threads each (one took as much
        // memory and was slower), nothing parsed ahead of the keyframe.
        k.decoder->export_side_data |= AV_CODEC_EXPORT_DATA_FILM_GRAIN;
        g_av.av_dict_set(&options, "vvdec_threads", "2", 0);
        g_av.av_dict_set(&options, "parse_delay", "0", 0);
        g_av.av_dict_set(&options, "afgs1_threads", "0", 0);
    }
    return open_decoder(k, codec, options, why);
}

// The format FFmpeg's libdav1d decoder gives a picture of dav1d's
// (libdav1d.c): by its layout and depth, and RGB (gbrp) for 4:4:4 with the
// identity matrix; none for any other.
AVPixelFormat dav1d_pixel_format(const Dav1dPicture &picture) {
    static const AVPixelFormat yuv[4][3] = {
        {AV_PIX_FMT_GRAY8, AV_PIX_FMT_GRAY10, AV_PIX_FMT_GRAY12},           // I400
        {AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P10, AV_PIX_FMT_YUV420P12},  // I420
        {AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUV422P10, AV_PIX_FMT_YUV422P12},  // I422
        {AV_PIX_FMT_YUV444P, AV_PIX_FMT_YUV444P10, AV_PIX_FMT_YUV444P12},  // I444
    };
    static const AVPixelFormat rgb[3] = {AV_PIX_FMT_GBRP, AV_PIX_FMT_GBRP10, AV_PIX_FMT_GBRP12};
    const int layout = picture.p.layout;
    const int bpc = picture.p.bpc;
    if (layout < kDav1dI400 || layout > kDav1dI444 || (bpc != 8 && bpc != 10 && bpc != 12)) return AV_PIX_FMT_NONE;
    const int depth = (bpc - 8) / 2;
    const auto *sequence = static_cast<const Dav1dSequenceHeaderStart *>(picture.seq_hdr);
    if (layout == kDav1dI444 && sequence && sequence->mtrx == kDav1dMatrixIdentity) return rgb[depth];
    return yuv[layout][depth];
}

// Whether an AV1 packet (a temporal unit of OBUs, each with its size, as
// Matroska and MP4 carry them) holds a sequence header.
bool has_sequence_header(const uint8_t *data, int size) {
    constexpr int sequence_header = 1;  // obu_type
    int at = 0;
    while (at < size) {
        const uint8_t header = data[at++];
        const int type = (header >> 3) & 15;
        if (type == sequence_header) return true;
        if (header & 4) at++;              // obu_extension_flag
        if (!(header & 2)) return false;   // obu_has_size_field: no size, the rest is this OBU
        unsigned long long length = 0;     // leb128
        for (int shift = 0; at < size && shift < 56; shift += 7) {
            const uint8_t byte = data[at++];
            length |= static_cast<unsigned long long>(byte & 127) << shift;
            if (!(byte & 128)) break;
        }
        if (length > static_cast<unsigned long long>(size - at)) return false;
        at += static_cast<int>(length);
    }
    return false;
}

// A dav1d decoder for one preview, and the picture it gave.
struct Dav1dKeyframe {
    void *dav = nullptr;
    Dav1dPicture picture{};
    Dav1dKeyframe() = default;
    ~Dav1dKeyframe() {
        g_dav1d.picture_unref(&picture);
        if (dav) g_dav1d.close(&dav);
    }
    Dav1dKeyframe(const Dav1dKeyframe &) = delete;
    Dav1dKeyframe &operator=(const Dav1dKeyframe &) = delete;
};

// Starts dav1d as FFmpeg's libdav1d starts it for `-skip_frame nokey`
// (libdav1d.c's libdav1d_init): key frames alone, film grain applied (no
// export of it), the operating point's highest layer, its own threads,
// FFmpeg's picture size limit. One frame in flight, where FFmpeg lets dav1d
// choose: that changes when the picture comes out, not the picture.
bool open_dav1d_keyframes(Dav1dKeyframe &d) {
    Dav1dSettings settings{};
    g_dav1d.default_settings(&settings);
    settings.n_threads = 0;
    settings.max_frame_delay = 1;
    settings.apply_grain = 1;
    settings.all_layers = 0;
    settings.frame_size_limit = INT_MAX;  // AVCodecContext's max_pixels
    settings.strict_std_compliance = 0;
    settings.decode_frame_type = kDav1dDecodeKeyFrames;
    settings.logger_callback = nullptr;
    return g_dav1d.open(&d.dav, &settings) >= 0;
}

// k.packet given to dav1d, all of it, and the first picture it gives taken into `d`: `result` is dav1d's answer (0:
// a picture may be there). 0, or NVF_ERROR (why) or NVF_ABORTED.
int send_to_dav1d(KeyframeDecode &k, Dav1dKeyframe &d, StopCall stop, void *context, int &result, std::string &why) {
    Dav1dData data{};
    uint8_t *buffer = g_dav1d.data_create(&data, static_cast<size_t>(k.packet->size));
    if (!buffer) {
        g_av.av_packet_unref(k.packet);
        why = "out of memory";
        return NVF_ERROR;
    }
    memcpy(buffer, k.packet->data, static_cast<size_t>(k.packet->size));
    g_av.av_packet_unref(k.packet);
    // All of the packet to dav1d, its pictures taken as it wants them taken
    while (data.sz > 0) {
        result = g_dav1d.send_data(d.dav, &data);
        if (result < 0 && result != kDav1dAgain) break;
        const int picture = g_dav1d.get_picture(d.dav, &d.picture);
        if (picture == 0 || (picture < 0 && picture != kDav1dAgain)) {
            result = picture;
            break;
        }
        if (stop(context)) {
            g_dav1d.data_unref(&data);
            return NVF_ABORTED;
        }
    }
    g_dav1d.data_unref(&data);
    return 0;
}

// An AV1 stream's keyframe preview (decode_keyframe's): its packets read on
// from where the seek landed, and given to dav1d, which decodes the key
// frames alone, as ffmpeg.exe's libdav1d does; the first picture it gives.
// Where the first packet is not a key frame's with its sequence header, or
// dav1d fails, the preview is left to ffmpeg.exe.
int decode_av1_keyframe(KeyframeDecode &k, int index, StopCall stop, LumaTarget target, void *context,
                        std::string &why) {
    Dav1dKeyframe d;
    if (!open_dav1d_keyframes(d)) {
        why = "dav1d could not start";
        return NVF_ERROR;
    }
    k.packet = g_av.av_packet_alloc();
    if (!k.packet) {
        why = "out of memory";
        return NVF_ERROR;
    }
    while (true) {
        const int read = read_stream_packet(k, index, stop, context, why);
        if (read < 0) return read;
        const bool end = read == NVF_END;
        int result = 0;
        if (!end) {
            // The first packet (none noted yet) must be a key frame's with its sequence header
            if (!k.at_keyframe &&
                (!(k.packet->flags & AV_PKT_FLAG_KEY) || !has_sequence_header(k.packet->data, k.packet->size))) {
                why = "the seek did not land on a key frame with its sequence header";
                return NVF_ERROR;
            }
            if (!note_key_packet(k, why)) return NVF_ERROR;
            if (const int failed = send_to_dav1d(k, d, stop, context, result, why); failed < 0) return failed;
        } else {
            result = g_dav1d.get_picture(d.dav, &d.picture);  // one frame in flight: all of them
        }
        if (result == 0 && d.picture.data[0]) {
            if (const std::optional<std::string> failed = k.failure()) {
                why = *failed;
                return NVF_ERROR;
            }
            return write_plane_luma(dav1d_pixel_format(d.picture), static_cast<const uint8_t *>(d.picture.data[0]),
                                    d.picture.stride[0], d.picture.p.w, d.picture.p.h, target, context, why);
        }
        if (result < 0 && result != kDav1dAgain) {
            why = "dav1d failed decoding (error " + std::to_string(result) + ")";
            return NVF_ERROR;
        }
        if (end) return NVF_END;
    }
}

// nvf_keyframe_luma's work: the first picture the decoder gives from where
// the seek landed, as `-frames:v 1` takes it; NVF_END when the file ends
// with none. `alone`: VVdeC is told that the stream ends with the keyframe's
// packet; without NVF_FRAME, k.ended_early then says that it gave no picture so.
int decode_keyframe(KeyframeDecode &k, const char *path, long long start_us, bool alone, StopCall stop,
                    LumaTarget target, void *context, std::string &why) {
    const int index = open_at(k, path, start_us, Probe::keyframes, stop, context, why);
    if (index < 0) return index;
    k.seeked();
    if (k.input->streams[index]->codecpar->codec_id == AV_CODEC_ID_AV1) {
        return decode_av1_keyframe(k, index, stop, target, context, why);
    }
    if (!open_keyframe_decoder(k, k.input->streams[index], "auto", why)) return NVF_ERROR;
    bool key_sent = false;  // the keyframe's packet has been given to the decoder
    while (true) {
        const int read = read_stream_packet(k, index, stop, context, why);
        if (read < 0) return read;
        const bool end = read == NVF_END;
        if (!end && !note_key_packet(k, why)) return NVF_ERROR;
        // A packet after the keyframe's, which was decoded with no error
        // reported: ffmpeg.exe counts what goes wrong from here (an HEVC
        // CRA's "Duplicate POC" once the pictures before it were skipped) and
        // reads on, and so does this decode: the same library given the same
        // packets puts out the same first picture (not always the keyframe:
        // a wrong POC can put a later one first). Not for VVdeC.
        if (key_sent && !k.past_keyframe && !k.vvdec && !k.failure()) k.past_keyframe = true;
        if (!end && k.at_keyframe) key_sent = true;
        // Every picture the decoder has is taken after each packet, so it
        // always takes the next one.
        const unsigned dropped = k.dropped_before_headers();
        int result = g_av.avcodec_send_packet(k.decoder, end ? nullptr : k.packet);
        g_av.av_packet_unref(k.packet);
        if (result < 0 && result != AVERROR_EOF && result != AVERROR(EAGAIN) && k.past_keyframe) {
            continue;  // as ffmpeg.exe, which asks for no picture after a packet that failed
        }
        if (result < 0 && result != AVERROR_EOF) {
            if (const std::optional<std::string> failed = k.failure()) {
                why = *failed;
                return NVF_ERROR;
            }
            // This packet's picture dropped before the stream's headers:
            // ffmpeg.exe counts a decode error and reads on, as here
            if (!end && k.dropped_before_headers() > dropped) continue;
            why = "decoding it failed: " + av_error(result);
            return NVF_ERROR;
        }
        result = g_av.avcodec_receive_frame(k.decoder, k.frame);
        // Past the keyframe, a picture that failed is counted and the decoder
        // asked again, as ffmpeg.exe asks it (ffmpeg_dec.c's packet_decode),
        // at most 16 times: a decoder stuck on one error refuses below
        for (int retries = 0; retries < 16 && result < 0 && result != AVERROR(EAGAIN) && result != AVERROR_EOF &&
                              k.past_keyframe && !stop(context); ++retries) {
            result = g_av.avcodec_receive_frame(k.decoder, k.frame);
        }
        // VVdeC holds its keyframe back until it has decoded as many pictures
        // after it as may have to be shown before it: several times the work
        // and the memory of the one picture wanted. Told that no more come, it
        // gives the keyframe, the same samples, at once.
        if (result == AVERROR(EAGAIN) && k.vvdec && alone && k.at_keyframe) {
            k.ended_early = true;
            g_av.avcodec_send_packet(k.decoder, nullptr);
            result = g_av.avcodec_receive_frame(k.decoder, k.frame);
        }
        // VVdeC's leading pictures come out before their key frame: passed over
        while (result >= 0 && k.vvdec && !(k.frame->flags & AV_FRAME_FLAG_KEY)) {
            g_av.av_frame_unref(k.frame);
            result = g_av.avcodec_receive_frame(k.decoder, k.frame);
        }
        if (result >= 0) return write_luma(k, k.frame, target, context, why);
        if ((result == AVERROR_EOF || (end && result == AVERROR(EAGAIN))) && k.errors_past_keyframe()) {
            why = "a picture after its keyframe failed to decode, and none came out";  // another FFmpeg may differ
            return NVF_ERROR;
        }
        if (result == AVERROR_EOF || (end && result == AVERROR(EAGAIN))) {
            const std::optional<std::string> failed = k.failure();  // another FFmpeg may have given a picture
            if (failed) why = *failed;
            return failed ? NVF_ERROR : NVF_END;
        }
        if (result != AVERROR(EAGAIN)) {
            why = "decoding it failed: " + av_error(result);
            return NVF_ERROR;
        }
    }
}

}  // namespace
