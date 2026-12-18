// In-process keyframe black-bar preview decoding (`nvf_keyframe_luma`) via libavcodec, VVdeC, or dav1d (AV1).
//
// Included by `software_frames.cpp` only (`libraries.h` uses anonymous-namespace globals).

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

// Opens `stream`'s decoder matching ffmpeg.exe's `-thread_type slice -skip_frame nokey` with manual cropping.
bool open_keyframe_decoder(KeyframeDecode &k, const AVStream *stream, const char *threads, std::string &why) {
    // VVdeC skips film grain for previews and ignores `skip_frame`, so `decode_keyframe` filters for key frames.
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
        // Multiple preview jobs run concurrently (`keyframe_preview_jobs`): use 2 VVdeC threads and zero parse_delay.
        k.decoder->export_side_data |= AV_CODEC_EXPORT_DATA_FILM_GRAIN;
        g_av.av_dict_set(&options, "vvdec_threads", "2", 0);
        g_av.av_dict_set(&options, "parse_delay", "0", 0);
        g_av.av_dict_set(&options, "afgs1_threads", "0", 0);
    }
    return open_decoder(k, codec, options, why);
}

// Maps a dav1d picture's layout, bit depth, and matrix to its FFmpeg `AVPixelFormat` (matching `libdav1d.c`).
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

// Returns true if an AV1 temporal-unit packet (length-prefixed OBUs) contains a Sequence Header OBU.
bool has_sequence_header(const uint8_t *data, int size) {
    constexpr int sequence_header = 1;  // OBU_SEQUENCE_HEADER
    int at = 0;
    while (at < size) {
        const uint8_t header = data[at++];
        const int type = (header >> 3) & 15;
        if (type == sequence_header) return true;
        if (header & 4) at++;              // obu_extension_flag
        if (!(header & 2)) return false;   // obu_has_size_field == 0: remaining bytes belong to this OBU.
        unsigned long long length = 0;     // LEB128 OBU payload size.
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

// RAII owner for a single-use dav1d keyframe decoder and its output picture.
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

// Opens dav1d matching `libdav1d_init` with `-skip_frame nokey` (key frames only, grain on, `max_frame_delay = 1`).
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

// Feeds `k.packet` into dav1d until consumed or the first picture is produced. Sets `result` to dav1d's status.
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
    // Submit all bytes of the packet, polling `get_picture` when dav1d requests output drainage.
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

// Decodes the first AV1 keyframe from the current seek position using dav1d (matching `libdav1d`).
// Falls back to ffmpeg.exe if the first packet is not a keyframe with a sequence header or if dav1d errors.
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
            // Require the first packet to be a keyframe carrying a sequence header.
            if (!k.at_keyframe &&
                (!(k.packet->flags & AV_PKT_FLAG_KEY) || !has_sequence_header(k.packet->data, k.packet->size))) {
                why = "the seek did not land on a key frame with its sequence header";
                return NVF_ERROR;
            }
            if (!note_key_packet(k, why)) return NVF_ERROR;
            if (const int failed = send_to_dav1d(k, d, stop, context, result, why); failed < 0) return failed;
        } else {
            result = g_dav1d.get_picture(d.dav, &d.picture);  // With `max_frame_delay = 1`, one poll drains the frame.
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

// Seeks to `start_us` and decodes the first output picture (`nvf_keyframe_luma`, matching `-frames:v 1`).
// When `alone` is true for VVdeC, flushes immediately after the keyframe packet (setting `k.ended_early`).
int decode_keyframe(KeyframeDecode &k, const char *path, long long start_us, bool alone, StopCall stop,
                    LumaTarget target, void *context, std::string &why) {
    const int index = open_at(k, path, start_us, Probe::keyframes, stop, context, why);
    if (index < 0) return index;
    k.seeked();
    if (k.input->streams[index]->codecpar->codec_id == AV_CODEC_ID_AV1) {
        return decode_av1_keyframe(k, index, stop, target, context, why);
    }
    if (!open_keyframe_decoder(k, k.input->streams[index], "auto", why)) return NVF_ERROR;
    bool key_sent = false;  // True once the keyframe packet has been submitted to the decoder.
    while (true) {
        const int read = read_stream_packet(k, index, stop, context, why);
        if (read < 0) return read;
        const bool end = read == NVF_END;
        if (!end && !note_key_packet(k, why)) return NVF_ERROR;
        // Once the keyframe packet decoded cleanly (non-VVdeC), mark `past_keyframe` so subsequent errors
        // (e.g. HEVC CRA "Duplicate POC") are tolerated like ffmpeg.exe instead of aborting early.
        if (key_sent && !k.past_keyframe && !k.vvdec && !k.failure()) k.past_keyframe = true;
        if (!end && k.at_keyframe) key_sent = true;
        // Drain a frame after each packet so the decoder always has room for the next one.
        const unsigned dropped = k.dropped_before_headers();
        int result = g_av.avcodec_send_packet(k.decoder, end ? nullptr : k.packet);
        g_av.av_packet_unref(k.packet);
        if (result < 0 && result != AVERROR_EOF && result != AVERROR(EAGAIN) && k.past_keyframe) {
            continue;  // Match ffmpeg.exe: skip `receive_frame` after a failed post-keyframe packet.
        }
        if (result < 0 && result != AVERROR_EOF) {
            if (const std::optional<std::string> failed = k.failure()) {
                why = *failed;
                return NVF_ERROR;
            }
            // Ignore packets dropped before stream headers arrive (matches ffmpeg.exe).
            if (!end && k.dropped_before_headers() > dropped) continue;
            why = "decoding it failed: " + av_error(result);
            return NVF_ERROR;
        }
        result = g_av.avcodec_receive_frame(k.decoder, k.frame);
        // Past the keyframe, retry failed `receive_frame` calls up to 16 times (matching `packet_decode`).
        for (int retries = 0; retries < 16 && result < 0 && result != AVERROR(EAGAIN) && result != AVERROR_EOF &&
                              k.past_keyframe && !stop(context); ++retries) {
            result = g_av.avcodec_receive_frame(k.decoder, k.frame);
        }
        // Flush VVdeC immediately after the keyframe when `alone` is set so it outputs the keyframe
        // without decoding following B-frames.
        if (result == AVERROR(EAGAIN) && k.vvdec && alone && k.at_keyframe) {
            k.ended_early = true;
            g_av.avcodec_send_packet(k.decoder, nullptr);
            result = g_av.avcodec_receive_frame(k.decoder, k.frame);
        }
        // Skip any RASL/leading pictures VVdeC emits before the keyframe itself.
        while (result >= 0 && k.vvdec && !(k.frame->flags & AV_FRAME_FLAG_KEY)) {
            g_av.av_frame_unref(k.frame);
            result = g_av.avcodec_receive_frame(k.decoder, k.frame);
        }
        if (result >= 0) return write_luma(k, k.frame, target, context, why);
        if ((result == AVERROR_EOF || (end && result == AVERROR(EAGAIN))) && k.errors_past_keyframe()) {
            why = "a picture after its keyframe failed to decode, and none came out";  // Fall back to user's FFmpeg.
            return NVF_ERROR;
        }
        if (result == AVERROR_EOF || (end && result == AVERROR(EAGAIN))) {
            const std::optional<std::string> failed = k.failure();  // Fall back if errors occurred before EOF.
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
