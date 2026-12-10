// Black-bar previews' own frames, from their times on (nvf_previews_luma), and the
// HEVC pictures before it that need not be decoded.
//
// Included by software_frames.cpp only: the libraries and the error counts are
// variables of an unnamed namespace (libraries.h), so a second file including it
// (native/ is on the app's include path) would silently get its own, never set.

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

// The decoder of `stream` as ffmpeg.exe's own-frame preview command
// (preview_command, in software) opens it: every picture, on frame and
// slice threads, `threads` of them (any number gives the same pictures; the
// caller's share of the CPU); its pictures' cropping applied by the caller.
bool open_frames_decoder(KeyframeDecode &k, const AVStream *stream, int threads, std::string &why) {
    const AVCodec *codec = g_demux.avcodec_find_decoder(stream->codecpar->codec_id);
    if (!new_decoder(k, codec, stream, why)) return false;
    AVDictionary *options = nullptr;
    g_av.av_dict_set(&options, "threads", std::to_string(std::max(1, threads)).c_str(), 0);
    g_av.av_dict_set(&options, "apply_cropping", "0", 0);
    return open_decoder(k, codec, options, why);
}

// Whether an HEVC stream's pictures are all in one temporal sub-layer, as
// its sequence parameter sets (SPS) say: then a picture FFmpeg's
// AVDISCARD_NONREF skips (TRAIL_N, RASL_N and the others: a sub-layer
// non-reference picture, which only a picture of a higher sub-layer may
// refer to) is referred to by no picture at all, and skipping it changes no
// other picture. Read from the stream's extradata (hvcC, or Annex B) and
// from the packets given to read (in-band SPSs); no until an SPS is seen,
// and for good once any NAL unit says more layers or sub-layers.
class HevcOneSubLayer {
public:
    explicit HevcOneSubLayer(const AVCodecParameters *par) {
        const uint8_t *data = par->extradata;
        const size_t size = par->extradata_size > 0 ? static_cast<size_t>(par->extradata_size) : 0;
        if (size >= 23 && data[0] == 1) {  // hvcC (ISO/IEC 14496-15): packets' NAL units length-prefixed
            length_size_ = (data[21] & 3) + 1;
            read_hvcc(data, size);
        } else {
            read_annex_b(data, size);
        }
    }

    // A packet's NAL units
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
    // hvcC's arrays of NAL units after its 23-byte header, each unit's
    // length in 2 bytes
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

    // NAL units each after a 00 00 01 start code, up to the next one (a
    // 4-byte start code's first 00 ends the unit before: only the first
    // bytes of a unit are read)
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

    // One NAL unit, its 2-byte header first (forbidden bit, nal_unit_type 6
    // bits, nuh_layer_id 6, nuh_temporal_id_plus1 3); an SPS's first byte
    // after it holds sps_video_parameter_set_id (4 bits), then
    // sps_max_sub_layers_minus1 (3 bits). No emulation prevention byte can
    // come before that byte: the header's second byte is never 0.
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

    size_t length_size_ = 0;  // the bytes of a NAL unit's length in packets (hvcC); 0: Annex B start codes
    bool seen_sps_ = false;
    bool one_ = true;
};

// What ffmpeg.exe's filters are built for (ffmpeg_filter.c's
// ifilter_send_frame): a picture that differs from the first in any of it
// has them built again, which a detection takes as the video changing size
// (crop_previews.cpp's run_detection).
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

// decode_frames: pictures were skipped where that may change the pictures
// after them or their times; decode the preview again, skipping none.
constexpr int kDecodeInFull = -100;

// decode_frames' skipping: where it is asked for and the stream is HEVC of
// one sub-layer (HevcOneSubLayer), the pictures before the preview's time
// (`first`, in the stream's time base) that no picture refers to are not
// decoded, while every packet so far had a time.
class HevcSkipping {
public:
    HevcSkipping(bool skip, const AVCodecParameters *par, long long first)
        : may_skip_(skip && par->codec_id == AV_CODEC_ID_HEVC), one_sub_layer_(par), first_(first) {}

    // What the decoder does with the picture of `packet`, the packet just
    // read: AVDISCARD_NONREF skips it if no picture refers to it,
    // AVDISCARD_DEFAULT decodes it. Nothing where a picture was skipped and
    // this packet has no time: its picture's time would be guessed from
    // those before it (kDecodeInFull).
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

    // Whether a picture may have been skipped.
    bool skipped() const { return skipped_; }

private:
    const bool may_skip_;
    HevcOneSubLayer one_sub_layer_;
    const long long first_;
    bool timed_ = true;     // every packet so far had a time
    bool skipped_ = false;  // a picture may have been skipped
};

// The picture just decoded checked against what ffmpeg.exe makes of it: 0
// where it is taken as it is; NVF_ERROR (why) where ffmpeg.exe builds its
// filters again (`filters`: what they were built for, from the first
// picture) or makes its time up; kDecodeInFull where its time may differ
// for a picture skipped before it.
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
    // The time FFmpeg picked from the packets' (guess_correct_pts) counts
    // the pictures before: fewer here
    if (skipped && picture->best_effort_timestamp != picture->pts) return kDecodeInFull;
    return 0;
}

// nvf_previews_luma's work: the first `count` pictures from each of the times
// `starts_us` on (in order), kept in k.kept, as ffmpeg.exe's own-frame
// preview command takes them (an accurate -ss: decoded from the keyframe the
// seek lands on, those before the time trimmed), in one run for the first
// `answered` times, whose seeks land on one keyframe (OneKeyframe). Where
// `skip` is set and the stream is HEVC of one sub-layer, the pictures before
// the first time that no picture refers to are not decoded (HevcSkipping:
// about half the work of a 4K film's preview); where that may change what
// comes after (a packet or picture with no time once one was skipped; a time
// guessed from fewer pictures than ffmpeg.exe's: check_picture),
// kDecodeInFull. NVF_FRAME: `count` kept of each; NVF_END: the file ended
// first. Stopped, it answers the previews that have all theirs (NVF_ABORTED:
// none has).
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
    // ffmpeg.exe shifts the times back by the seek's and the file's start
    // (ffmpeg_demux.c's ts_offset, rounded to the nearest in the stream's
    // time base, half away from 0) and trims the pictures before 0: those
    // before `first`, unshifted
    const long long file_start = k.input->start_time != AV_NOPTS_VALUE ? k.input->start_time : 0;
    std::vector<long long> first;
    for (const long long start_us : starts_us) {
        first.push_back(g_demux.av_rescale_q(start_us + file_start, AV_TIME_BASE_Q, stream->time_base));
    }
    HevcSkipping skipping(skip, stream->codecpar, first[0]);
    std::vector<size_t> given(first.size());  // how many pictures each has
    // In MPEG-TS and MPEG-PS ffmpeg.exe moves the times after a jump
    // (ts_discontinuity_detect): left to it
    const bool jumps_matter = format_flags & AVFMT_TS_DISCONT;
    OneKeyframe keyframe(first, !jumps_matter);
    long long last_dts = AV_NOPTS_VALUE;
    std::optional<std::array<long long, 9>> filters;  // what ffmpeg.exe's filters are built for (check_picture)
    while (true) {
        const int read = read_stream_packet(k, index, stop, context, why);
        if (read == NVF_ABORTED) {  // those that have their pictures keep them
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
            k.decoder->skip_frame = *discard;  // frame threads take it per packet
        }
        const unsigned dropped = k.dropped_before_headers();
        int result = g_av.avcodec_send_packet(k.decoder, end ? nullptr : k.packet);
        g_av.av_packet_unref(k.packet);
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
        // Every picture the decoder has, so that it takes the next packet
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
            if (given[answered - 1] == count && keyframe.settled() == answered) return NVF_FRAME;  // the earlier ones have theirs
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
