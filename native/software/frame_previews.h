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

// Tracks whether an HEVC stream has only one temporal sub-layer (from extradata hvcC/Annex B and in-band SPS).
// In a single-sub-layer stream, pictures skipped by `AVDISCARD_NONREF` (TRAIL_N, RASL_N, etc.) are never referenced
// by any other picture, so skipping them before the target timestamp is bit-exact.
class HevcOneSubLayer {
public:
    explicit HevcOneSubLayer(const AVCodecParameters *par) {
        const uint8_t *data = par->extradata;
        const size_t size = par->extradata_size > 0 ? static_cast<size_t>(par->extradata_size) : 0;
        if (size >= 23 && data[0] == 1) {  // ISO/IEC 14496-15 hvcC record (length-prefixed NAL units).
            length_size_ = (data[21] & 3) + 1;
            read_hvcc(data, size);
        } else {
            read_annex_b(data, size);
        }
    }

    // Scans all NAL units in one packet.
    void read(const uint8_t *data, int packet_size) {
        const size_t size = packet_size > 0 ? static_cast<size_t>(packet_size) : 0;
        if (length_size_ == 0) {
            read_annex_b(data, size);
            return;
        }
        size_t at = 0;
        while (size - at >= length_size_) {
            size_t length = 0;
            for (size_t i = 0; i < length_size_; i++) length = length << 8 | data[at++];
            if (length > size - at) return;
            nal(data + at, length);
            at += length;
        }
    }

    bool yes() const { return seen_sps_ && one_; }

private:
    // Parses NAL unit arrays after the 23-byte hvcC header (2-byte big-endian length per unit).
    void read_hvcc(const uint8_t *data, size_t size) {
        size_t at = 23;
        for (int array = 0; array < data[22]; array++) {
            if (size - at < 3) return;
            const size_t units = static_cast<size_t>(data[at + 1] << 8 | data[at + 2]);
            at += 3;
            for (size_t unit = 0; unit < units; unit++) {
                if (size - at < 2) return;
                const size_t length = static_cast<size_t>(data[at] << 8 | data[at + 1]);
                at += 2;
                if (length > size - at) return;
                nal(data + at, length);
                at += length;
            }
        }
    }

    // Splits Annex B 00 00 01 start-code NAL units (only the first 3 bytes of each unit are inspected).
    void read_annex_b(const uint8_t *data, size_t size) {
        size_t begin = 0;
        bool in_unit = false;
        for (size_t i = 0; i + 2 < size; i++) {
            if (data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1) {
                if (in_unit) nal(data + begin, i - begin);
                begin = i + 3;
                in_unit = true;
                i += 2;
            }
        }
        if (in_unit && begin < size) nal(data + begin, size - begin);
    }

    // Inspects the 2-byte HEVC NAL header (`nuh_layer_id`, `nuh_temporal_id_plus1`) and, for SPS (type 33),
    // `sps_max_sub_layers_minus1` in byte 2 (no emulation prevention byte can precede it since byte 1 is non-zero).
    void nal(const uint8_t *unit, size_t size) {
        constexpr int sps = 33;
        if (size < 2) return;
        const int type = (unit[0] >> 1) & 63;
        const int layer = (unit[0] & 1) << 5 | unit[1] >> 3;
        const int temporal_id_plus1 = unit[1] & 7;
        if (layer != 0 || temporal_id_plus1 > 1) one_ = false;
        if (type != sps || size < 3) return;
        seen_sps_ = true;
        if ((unit[2] >> 1) & 7) one_ = false;
    }

    size_t length_size_ = 0;  // NAL length field size in bytes (hvcC), or 0 for Annex B start codes.
    bool seen_sps_ = false;
    bool one_ = true;
};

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
        : may_skip_(skip && par->codec_id == AV_CODEC_ID_HEVC), one_sub_layer_(par), first_(first) {}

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
