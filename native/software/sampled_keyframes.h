// Multi-timestamp keyframe sampler (`nvf_sampled_keyframes`) for content-alignment searches:
// keeps one file and decoder open and decodes only each target keyframe's packet.
//
// Included by `software_frames.cpp` only (`libraries.h` uses anonymous-namespace globals).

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

// Interrupt callback combining caller cancellation with a per-keyframe byte budget
// (prevents libavformat from scanning gigabytes when seeking in an unindexed file).
struct BoundedReading {
    static constexpr int64_t most_bytes = 64 << 20;  // 64 MB budget (~10 MB for an 8K remux keyframe).

    StopCall stop;
    void *context;
    const KeyframeDecode *keyframes;
    int64_t from = 0;  // `bytes_read` snapshot at the start of the current keyframe seek.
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

// Decodes the single keyframe packet `k.packet` into `k.frame` (or `av1` for AV1).
// Returns false on damaged keyframes so the caller can skip them and continue sampling.
bool decode_key_packet(KeyframeDecode &k, std::optional<Dav1dKeyframe> &av1, BoundedReading &reading) {
    if (k.input->streams[k.packet->stream_index]->codecpar->codec_id == AV_CODEC_ID_AV1) {
        av1.emplace();
        int result = 0;
        std::string why;
        const bool ready = open_dav1d_keyframes(*av1) &&
               send_to_dav1d(k, *av1, BoundedReading::stopped, &reading, result, why) == 0 && result == 0 &&
               av1->picture.data[0];
        if (!ready || (!k.lcevc.pending() && !dav1d_lcevc(av1->picture).size)) return ready;
        if (!enhance_av1(k.lcevc, av1->picture, k.frame, why)) return false;
        av1.reset();
        return true;
    }
    std::string why;
    g_demux.avcodec_flush_buffers(k.decoder);  // Reset decoder state after the previous keyframe drain.
    return g_av.avcodec_send_packet(k.decoder, k.packet) >= 0 && g_av.avcodec_send_packet(k.decoder, nullptr) >= 0 &&
           g_av.avcodec_receive_frame(k.decoder, k.frame) >= 0 &&
           g_av.av_frame_apply_cropping(k.frame, AV_FRAME_CROP_UNALIGNED) >= 0 &&
           k.lcevc.apply(frame_api(), *k.frame, why);
}

// Passes the decoded luma plane from `decode_key_packet` to `sink`.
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

// Seeks to each timestamp in `times_us[0..count)` and delivers each unique keyframe's luma to `sink`.
// Returns `NVF_TIMEOUT` if seeking exceeds the per-keyframe read budget (e.g. unindexed container).
int sample_keyframes(KeyframeDecode &k, const char *path, const long long *times_us, int count, StopCall stop,
                     KeyframeSink sink, void *context, std::string &why) {
    BoundedReading reading{stop, context, &k};
    const auto ended = [&](int result) {  // Distinguish byte-budget timeouts from caller cancellation.
        return reading.too_far ? static_cast<int>(NVF_TIMEOUT) : result;
    };
    const int index = open_video(k, path, Probe::keyframes, BoundedReading::stopped, &reading, why);
    if (index < 0) return ended(index);
    k.seeked();
    discard_all_but(k, index);
    k.tracks.select(*k.input, index);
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
        k.tracks.clear();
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
        if (time == last) continue;  // Skip duplicate keyframe already delivered.
        last = time;
        k.lcevc.reset();
        k.lcevc.packet(*k.packet, k.packet->pts, stream->codecpar->codec_id == AV_CODEC_ID_VVC);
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
