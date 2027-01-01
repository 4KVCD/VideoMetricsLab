// In-process arbitrary-frame black-bar previews (`nvf_previews_luma`), including safe HEVC non-ref skipping.
//
// Included by `software_frames.cpp` only (`libraries.h` uses anonymous-namespace globals).

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "gpu_frames.h"
#include "software/ffmpeg_headers.h"
#include "software/file_reading.h"
#include "software/hevc_sub_layers.h"
#include "software/libraries.h"
#include "software/one_keyframe.h"

namespace {

// Opens `stream`'s software decoder for frame previews with `threads` threads and manual cropping.
bool open_frames_decoder(KeyframeDecode &k, const AVStream *stream, int threads, std::string &why) {
    const AVCodec *codec = g_demux.avcodec_find_decoder(stream->codecpar->codec_id);
    if (!new_decoder(k, codec, stream, why)) return false;
    AVDictionary *options = nullptr;
    g_av.av_dict_set(&options, "threads", std::to_string(std::max(1, threads)).c_str(), 0);
    g_av.av_dict_set(&options, "apply_cropping", "0", 0);
    return open_decoder(k, codec, options, why);
}

// Returns the frame properties that trigger filtergraph reinitialization in ffmpeg.exe (`ifilter_send_frame`).
std::array<long long, 9> filters_built_for(const AVFrame *picture) {
    return {picture->width,
            picture->height,
            picture->format,
            picture->color_range,
            picture->colorspace,
            static_cast<long long>(picture->crop_top),
            static_cast<long long>(picture->crop_bottom),
            static_cast<long long>(picture->crop_left),
            static_cast<long long>(picture->crop_right)};
}

// Sentinel returned by `decode_frames` when non-ref skipping could alter timestamps; caller retries without skipping.
constexpr int kDecodeInFull = -100;

// Controls HEVC non-reference frame skipping before `first_` (stream time base) when the stream has
// a single temporal sub-layer and every packet carries a PTS.
class HevcSkipping {
public:
    HevcSkipping(bool skip, const AVCodecParameters *par, long long first)
        : may_skip_(skip && par->codec_id == AV_CODEC_ID_HEVC), one_sub_layer_(par->extradata, par->extradata_size), first_(first) {}

    // Returns `AVDISCARD_NONREF` when safe to skip, `AVDISCARD_DEFAULT` otherwise, or `std::nullopt`
    // (triggering `kDecodeInFull`) if a PTS-less packet arrives after frames have already been skipped.
    std::optional<AVDiscard> discard_for(const AVPacket &packet) {
        if (packet.pts == AV_NOPTS_VALUE) {
            if (skipped_) return std::nullopt;
            timed_ = false;
        }
        if (may_skip_) one_sub_layer_.read(packet.data, packet.size);
        const bool skipping = may_skip_ && timed_ && one_sub_layer_.yes() && packet.pts < first_;
        skipped_ = skipped_ || skipping;
        return skipping ? AVDISCARD_NONREF : AVDISCARD_DEFAULT;
    }

    // Returns true if any packet was sent with `AVDISCARD_NONREF`.
    bool skipped() const { return skipped_; }

private:
    const bool may_skip_;
    HevcOneSubLayer one_sub_layer_;
    const long long first_;
    bool timed_ = true;     // True while every packet seen so far has a valid PTS.
    bool skipped_ = false;  // True once any packet was marked `AVDISCARD_NONREF`.
};

// Checks `picture` for filtergraph-breaking format changes (`NVF_ERROR`) or timestamp issues that
// require retrying without skipping (`kDecodeInFull`). Returns 0 if acceptable.
int check_picture(const AVFrame *picture, std::optional<std::array<long long, 9>> &filters, bool skipped,
                  std::string &why) {
    const std::array<long long, 9> built_for = filters_built_for(picture);
    if (filters && *filters != built_for) {
        why = std::string("its pictures change size or format (") + ffmpeg_program + " builds its filters again)";
        return NVF_ERROR;
    }
    filters = built_for;
    if (picture->best_effort_timestamp == AV_NOPTS_VALUE) {
        if (skipped) return kDecodeInFull;
        why = std::string("a picture of it has no time (") + ffmpeg_program + " makes one up)";
        return NVF_ERROR;
    }
    // `guess_correct_pts` depends on prior packet counts, which skipping changes.
    if (skipped && picture->best_effort_timestamp != picture->pts) return kDecodeInFull;
    return 0;
}

// Decodes `count` frames starting at each timestamp in `starts_us` into `k.kept` for all leading targets
// sharing the same keyframe (`OneKeyframe`), setting `answered` to how many targets were satisfied.
// When `skip` is true on single-sub-layer HEVC, skips unreferenced pre-target frames (`HevcSkipping`),
// returning `kDecodeInFull` if timestamps become ambiguous. Returns `NVF_FRAME`, `NVF_END`, `NVF_ABORTED`, or `NVF_ERROR`.
int decode_frames(KeyframeDecode &k, const char *path, const std::vector<long long> &starts_us, size_t count,
                  int threads, bool skip, StopCall stop, void *context, size_t &answered, std::string &why) {
    const int index = open_at(k, path, starts_us[0], Probe::frames, stop, context, why);
    if (index < 0) return index;
    const AVStream *stream = k.input->streams[index];
    const int format_flags = k.input->iformat->flags;
    if (format_flags & AVFMT_NOTIMESTAMPS) {
        why = std::string("its container has no times (") + ffmpeg_program + " makes them up)";
        return NVF_ERROR;
    }
    k.seeked();
    if (!open_frames_decoder(k, stream, threads, why)) return NVF_ERROR;
    // Match ffmpeg.exe's `ts_offset` rounding in stream time base to compute each target's start PTS.
    const long long file_start = k.input->start_time != AV_NOPTS_VALUE ? k.input->start_time : 0;
    std::vector<long long> first;
    for (const long long start_us : starts_us) {
        first.push_back(g_demux.av_rescale_q(start_us + file_start, AV_TIME_BASE_Q, stream->time_base));
    }
    HevcSkipping skipping(skip, stream->codecpar, first[0]);
    std::vector<size_t> given(first.size());  // Frames collected per target timestamp.
    // Leave MPEG-TS / MPEG-PS timestamp discontinuities (`ts_discontinuity_detect`) to ffmpeg.exe.
    const bool jumps_matter = format_flags & AVFMT_TS_DISCONT;
    OneKeyframe keyframe(first, !jumps_matter);
    long long last_dts = AV_NOPTS_VALUE;
    std::optional<std::array<long long, 9>> filters;  // Initial frame properties for `check_picture`.
    while (true) {
        const int read = read_stream_packet(k, index, stop, context, why);
        if (read == NVF_ABORTED) {  // Return any leading targets that already collected all `count` frames.
            for (answered = 0; answered < keyframe.settled() && given[answered] == count;) answered++;
            return answered > 0 ? NVF_FRAME : NVF_ABORTED;
        }
        if (read < 0) return read;
        const bool end = read == NVF_END;
        if (!end) {
            keyframe.read(k.packet->flags & AV_PKT_FLAG_KEY, k.packet->dts, k.packet->pts);
            if (!note_key_packet(k, why)) return NVF_ERROR;
            const long long dts = k.packet->dts;
            if (jumps_matter && dts != AV_NOPTS_VALUE) {
                if (last_dts != AV_NOPTS_VALUE &&
                    (dts < last_dts ||
                     g_demux.av_rescale_q(dts - last_dts, stream->time_base, AV_TIME_BASE_Q) > AV_TIME_BASE)) {
                    why = std::string("its times jump (") + ffmpeg_program + " moves the pictures after)";
                    return NVF_ERROR;
                }
                last_dts = dts;
            }
            const std::optional<AVDiscard> discard = skipping.discard_for(*k.packet);
            if (!discard) return kDecodeInFull;
            k.decoder->skip_frame = *discard;  // Frame-threaded decoders latch `skip_frame` per packet.
        }
        const unsigned dropped = k.dropped_before_headers();
        int result = g_av.avcodec_send_packet(k.decoder, end ? nullptr : k.packet);
        g_av.av_packet_unref(k.packet);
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
        // Drain all available frames so the decoder can accept the next packet.
        while ((result = g_av.avcodec_receive_frame(k.decoder, k.frame)) >= 0) {
            if (!k.lcevc.apply(frame_api(), *k.frame, why)) return NVF_ERROR;
            if (const int wrong = check_picture(k.frame, filters, skipping.skipped(), why)) return wrong;
            for (size_t i = 0; i < first.size() && k.frame->best_effort_timestamp >= first[i]; i++) {
                if (given[i] == count) continue;
                AVFrame *&picture = k.kept[i * count + given[i]];
                picture = g_av.av_frame_alloc();
                if (!picture || g_av.av_frame_ref(picture, k.frame) < 0) {
                    why = "out of memory";
                    return NVF_ERROR;
                }
                given[i]++;
            }
            g_av.av_frame_unref(k.frame);
            answered = keyframe.previews();
            if (given[answered - 1] == count && keyframe.settled() == answered) return NVF_FRAME;  // Earlier targets are also full.
        }
        if (result == AVERROR_EOF || (end && result == AVERROR(EAGAIN))) {
            const std::optional<std::string> failed = k.failure();
            if (failed) why = *failed;
            answered = keyframe.previews();
            return failed ? NVF_ERROR : NVF_END;
        }
        if (result != AVERROR(EAGAIN)) {
            why = "decoding it failed: " + av_error(result);
            return NVF_ERROR;
        }
    }
}

}  // namespace
