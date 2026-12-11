// A video's keyframes at many times (nvf_sampled_keyframes), for a search that looks for a clip in a film: the file
// and the decoder stay open, and each keyframe's packet alone is decoded.
//
// Included by software_frames.cpp only: the libraries and the error counts are
// variables of an unnamed namespace (libraries.h), so a second file including it
// (native/ is on the app's include path) would silently get its own, never set.

#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include "gpu_frames.h"
#include "software/ffmpeg_headers.h"
#include "software/file_reading.h"
#include "software/keyframe_previews.h"
#include "software/libraries.h"

namespace {

// The app's stop, and besides it a bound on what one keyframe may read: libavformat reads a file without an index
// on and on for a seek.
struct BoundedReading {
    static constexpr int64_t most_bytes = 64 << 20;  // an 8K remux's keyframe is some 10 MB

    StopCall stop;
    void *context;
    const KeyframeDecode *keyframes;
    int64_t from = 0;  // the bytes read before this keyframe
    bool too_far = false;

    int64_t read_so_far() const {
        return keyframes->input && keyframes->input->pb ? keyframes->input->pb->bytes_read : 0;
    }
    static int stopped(void *self) {
        auto *reading = static_cast<BoundedReading *>(self);
        if (reading->stop(reading->context)) return 1;
        if (reading->read_so_far() - reading->from > most_bytes) reading->too_far = true;
        return reading->too_far ? 1 : 0;
    }
};

// The picture of k.packet, a keyframe's, into k.frame (dav1d: into `av1`). Whether there is one: a damaged keyframe
// gives none, and the search goes on without it.
bool decode_key_packet(KeyframeDecode &k, std::optional<Dav1dKeyframe> &av1, BoundedReading &reading) {
    if (k.input->streams[k.packet->stream_index]->codecpar->codec_id == AV_CODEC_ID_AV1) {
        av1.emplace();
        int result = 0;
        std::string why;
        return open_dav1d_keyframes(*av1) &&
               send_to_dav1d(k, *av1, BoundedReading::stopped, &reading, result, why) == 0 && result == 0 &&
               av1->picture.data[0];
    }
    g_demux.avcodec_flush_buffers(k.decoder);  // from the picture before, and from its end
    return g_av.avcodec_send_packet(k.decoder, k.packet) >= 0 && g_av.avcodec_send_packet(k.decoder, nullptr) >= 0 &&
           g_av.avcodec_receive_frame(k.decoder, k.frame) >= 0 &&
           g_demux.av_frame_apply_cropping(k.frame, AV_FRAME_CROP_UNALIGNED) >= 0;
}

// The luma of what decode_key_packet decoded, given to `sink`.
bool give_luma(const KeyframeDecode &k, const std::optional<Dav1dKeyframe> &av1, long long at_us, KeyframeSink sink,
               void *context) {
    const AVPixelFormat format = av1 ? dav1d_pixel_format(av1->picture) : static_cast<AVPixelFormat>(k.frame->format);
    const int depth = plain_luma_depth(format);
    if (depth == 0) return false;
    if (av1) {
        sink(context, at_us, static_cast<const unsigned char *>(av1->picture.data[0]), av1->picture.stride[0],
             av1->picture.p.w, av1->picture.p.h, depth);
    } else {
        sink(context, at_us, k.frame->data[0], k.frame->linesize[0], k.frame->width, k.frame->height, depth);
    }
    return true;
}

// nvf_sampled_keyframes' work: NVF_TIMEOUT where the file has no index.
int sample_keyframes(KeyframeDecode &k, const char *path, const long long *times_us, int count, StopCall stop,
                     KeyframeSink sink, void *context, std::string &why) {
    BoundedReading reading{stop, context, &k};
    const auto ended = [&](int result) {  // an end the bound made is no Cancel
        return reading.too_far ? static_cast<int>(NVF_TIMEOUT) : result;
    };
    const int index = open_video(k, path, Probe::keyframes, BoundedReading::stopped, &reading, why);
    if (index < 0) return ended(index);
    k.seeked();
    discard_all_but(k, index);
    const AVStream *stream = k.input->streams[index];
    if (stream->codecpar->codec_id == AV_CODEC_ID_AV1) {
        k.packet = g_av.av_packet_alloc();
        if (!k.packet) return NVF_ERROR;
    } else if (!open_keyframe_decoder(k, stream, "1", why)) {
        return NVF_ERROR;
    }
    const AVRational microseconds{1, AV_TIME_BASE};
    const int64_t start = stream->start_time != AV_NOPTS_VALUE
                              ? g_demux.av_rescale_q(stream->start_time, stream->time_base, microseconds)
                              : (k.input->start_time != AV_NOPTS_VALUE ? k.input->start_time : 0);
    int64_t last = AV_NOPTS_VALUE;
    std::optional<Dav1dKeyframe> av1;
    for (int i = 0; i < count; i++) {
        reading.from = reading.read_so_far();
        if (const int sought = seek_to(k, times_us[i], BoundedReading::stopped, &reading, why); sought < 0) {
            return ended(sought);
        }
        int read = NVF_FRAME;
        do {
            g_av.av_packet_unref(k.packet);
            read = read_stream_packet(k, index, BoundedReading::stopped, &reading, why);
        } while (read == NVF_FRAME && !(k.packet->flags & AV_PKT_FLAG_KEY));
        if (read == NVF_END) continue;
        if (read < 0) return ended(read);
        const int64_t time = k.packet->pts != AV_NOPTS_VALUE ? k.packet->pts : k.packet->dts;
        if (time == AV_NOPTS_VALUE) {
            why = "its packets have no times";
            return NVF_ERROR;
        }
        if (time == last) continue;  // the keyframe given before
        last = time;
        if (decode_key_packet(k, av1, reading) &&
            !give_luma(k, av1, g_demux.av_rescale_q(time, stream->time_base, microseconds) - start, sink, context)) {
            why = std::string("its pictures' format is left to ") + ffmpeg_program;
            return NVF_ERROR;
        }
    }
    g_av.av_packet_unref(k.packet);
    return NVF_END;
}

}  // namespace
