// A video's packets, as ffprobe lists them (nvf_list_packets).
//
// Included by software_frames.cpp only: the libraries and the error counts are
// variables of an unnamed namespace (libraries.h), so a second file including it
// (native/ is on the app's include path) would silently get its own, never set.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "gpu_frames.h"
#include "software/ffmpeg_headers.h"
#include "software/file_reading.h"
#include "software/libraries.h"

// One packet as `ffprobe -show_packets` gives it: its times in its
// stream's time base (AV_NOPTS_VALUE where it has none), its place in the
// file (-1 where unknown), its size, its flags (AV_PKT_FLAG_KEY, _DISCARD,
// _CORRUPT, ffprobe's K, D and C), its stream and that stream's time base,
// and how many pieces of side data it carries (ffprobe lists them).
// Mirrored by the app (vml::PacketFacts, vml/packet_listing.h).
struct PacketFacts {
    long long pts, dts, duration, pos;
    int size, flags, stream_index, time_base_num, time_base_den, side_data;
};
static_assert(sizeof(PacketFacts) == 56, "PacketFacts");
// Takes a batch of packets; nonzero: stop.
using PacketSink = int (*)(void *context, const PacketFacts *packets, int count);

// Which packets an ffprobe command lists, its options as nvf_list_packets
// takes them. Mirrored by the app (vml::PacketQuery, vml/packet_listing.h).
struct PacketQuery {
    int size;     // sizeof(PacketQuery), so that a library and app of other builds refuse each other
    int streams;  // packet_streams_*: no -select_streams, v:0 or V:0
    int analysed;           // 0: -probesize 32 -analyzeduration 0
    int export_film_grain;  // -export_side_data film_grain
    // -read_intervals' one interval, as ffprobe's parse_read_interval
    // keeps it: a start (microseconds), an end in microseconds or, with
    // end_is_packets, in packets, which with end_is_offset counts from the
    // first packet read
    int has_start, has_end, end_is_offset, end_is_packets;
    long long start, end;
};
static_assert(sizeof(PacketQuery) == 48, "PacketQuery");
constexpr int packet_streams_all = 0, packet_streams_first_video = 1, packet_streams_first_video_not_picture = 2;

// The video codecs FFmpeg here has both a parser and a decoder for: packets
// are cut and timed by them, so a codec without them here could be read
// otherwise than by the user's ffprobe.
bool packets_codec(AVCodecID id) {
    return id == AV_CODEC_ID_H264 || id == AV_CODEC_ID_HEVC || id == AV_CODEC_ID_VVC || id == AV_CODEC_ID_VP9 ||
           id == AV_CODEC_ID_AV1 || id == AV_CODEC_ID_MPEG2VIDEO;
}

// The other codecs whose packets a Matroska or MP4 file's every-stream
// listing may read here: those FFmpeg here has a parser for
// (scripts/build_ffmpeg_decoders.ps1), and those no FFmpeg has one for
// (libavcodec/parsers.c, 9.0.2). Any other is left to ffprobe.
bool listed_codec(AVCodecID id) {
    switch (id) {
    case AV_CODEC_ID_AAC: case AV_CODEC_ID_AAC_LATM: case AV_CODEC_ID_AC3: case AV_CODEC_ID_EAC3:
    case AV_CODEC_ID_DTS: case AV_CODEC_ID_MLP: case AV_CODEC_ID_TRUEHD: case AV_CODEC_ID_FLAC:
    case AV_CODEC_ID_OPUS: case AV_CODEC_ID_VORBIS: case AV_CODEC_ID_MP1: case AV_CODEC_ID_MP2:
    case AV_CODEC_ID_MP3:
    case AV_CODEC_ID_PCM_S16LE: case AV_CODEC_ID_PCM_S16BE: case AV_CODEC_ID_PCM_S24LE:
    case AV_CODEC_ID_PCM_S24BE: case AV_CODEC_ID_PCM_S32LE: case AV_CODEC_ID_PCM_S32BE:
    case AV_CODEC_ID_PCM_F32LE: case AV_CODEC_ID_PCM_F32BE: case AV_CODEC_ID_PCM_U8:
    case AV_CODEC_ID_SUBRIP: case AV_CODEC_ID_ASS: case AV_CODEC_ID_SSA: case AV_CODEC_ID_WEBVTT:
    case AV_CODEC_ID_MOV_TEXT: case AV_CODEC_ID_HDMV_PGS_SUBTITLE: case AV_CODEC_ID_BIN_DATA:
        return true;
    default:
        return packets_codec(id);
    }
}

// Whether FFmpeg here picks the demuxer the user's ffprobe picked: the one
// it named (`format_name`), or, where not known, one whose files say what
// they are in their first bytes (FFmpeg gives that its highest score).
bool same_demuxer(const char *name, const char *format_name) {
    if (*format_name != '\0') return strcmp(name, format_name) == 0;
    return strcmp(name, "matroska,webm") == 0 || strcmp(name, "mov,mp4,m4a,3gp,3g2,mj2") == 0 ||
           strcmp(name, "mpegts") == 0;
}

// The streams `query` lists, as ffprobe's -select_streams matches them
// once the streams are probed (none for a stream found later), or why the
// listing is left to ffprobe.
std::vector<char> listed_streams(const AVFormatContext *input, const PacketQuery &query, std::string &why) {
    std::vector<char> listed(input->nb_streams, 0);
    for (unsigned i = 0; i < input->nb_streams; i++) {
        const AVStream *stream = input->streams[i];
        const bool video = stream->codecpar->codec_type == AVMEDIA_TYPE_VIDEO;
        const bool picture = (stream->disposition & AV_DISPOSITION_ATTACHED_PIC) != 0;
        if (query.streams == packet_streams_all) {
            listed[i] = 1;
        } else if (video && (query.streams == packet_streams_first_video ||
                             (query.streams == packet_streams_first_video_not_picture && !picture))) {
            listed[i] = 1;
            break;  // `v:0` / `V:0`: the first
        }
    }
    // Matroska and MP4 files give every packet's times; others leave some to
    // the parsers and libavformat's guesses, which may be another FFmpeg's
    // than the user's ffprobe's: after a seek in MPEG-TS, FFmpeg 9.0.2 here
    // gave the first packet half the duration 9.0.1's ffprobe gave it.
    const bool every = query.streams == packet_streams_all;
    const bool indexed = strcmp(input->iformat->name, "matroska,webm") == 0 ||
                         strcmp(input->iformat->name, "mov,mp4,m4a,3gp,3g2,mj2") == 0;
    if ((every || query.has_start) && !indexed) {
        why = std::string(every ? "every stream's packets" : "packets from a seek") +
              " are read here only from Matroska and MP4, not " + input->iformat->name;
        return {};
    }
    bool any = false;
    for (unsigned i = 0; i < input->nb_streams; i++) {
        if (!listed[i]) continue;
        any = true;
        const AVStream *stream = input->streams[i];
        const AVCodecID id = stream->codecpar->codec_id;
        // Cover art's one packet, and a Matroska attachment's none (fonts), pass no parser
        const bool uncut = (stream->disposition & AV_DISPOSITION_ATTACHED_PIC) != 0 ||
                           stream->codecpar->codec_type == AVMEDIA_TYPE_ATTACHMENT;
        if (!(every ? uncut || listed_codec(id) : packets_codec(id))) {
            why = "FFmpeg here might cut the packets of stream " + std::to_string(i) +
                  " otherwise (FFmpeg's codec id " + std::to_string(static_cast<int>(id)) + ")";
            return {};
        }
    }
    if (!any) {
        why = "it has no video stream";
        return {};
    }
    return listed;
}

// Opens `path` for an ffprobe packet listing as fftools/ffprobe.c 9.0.2's
// open_input_file opens it: with scan_all_pmts, the streams probed with
// its codec option, the streams `query` does not list discarded (into
// `listed`). 0 where it is open; NVF_ERROR (why) where ffprobe would fail
// or where FFmpeg here might read the file otherwise than the user's
// ffprobe: another demuxer (same_demuxer), or a stream FFmpeg here has no
// parser for (listed_streams); NVF_ABORTED.
int open_for_listing(KeyframeDecode &k, const char *path, const char *format_name, const PacketQuery &query,
                     StopCall stop, void *context, std::vector<char> &listed, std::string &why) {
    k.input = g_demux.avformat_alloc_context();
    k.packet = g_av.av_packet_alloc();
    if (!k.input || !k.packet) {
        why = "out of memory";
        return NVF_ERROR;
    }
    k.input->interrupt_callback = {stop, context};
    AVDictionary *format_options = nullptr;
    g_av.av_dict_set(&format_options, "scan_all_pmts", "1", 0);
    if (!query.analysed) {
        // They cap the probe below; it still runs, as in ffprobe
        g_av.av_dict_set(&format_options, "probesize", "32", 0);
        g_av.av_dict_set(&format_options, "analyzeduration", "0", 0);
    }
    int result = g_demux.avformat_open_input(&k.input, path, nullptr, &format_options);
    g_av.av_dict_free(&format_options);
    if (result < 0) {
        why = "the file could not be opened: " + av_error(result);
        return result == AVERROR_EXIT || stop(context) ? NVF_ABORTED : NVF_ERROR;
    }
    if (!same_demuxer(k.input->iformat->name, format_name)) {
        why = std::string("FFmpeg here reads it as ") + k.input->iformat->name + ", ffprobe as " +
              (*format_name ? format_name : "another format, perhaps");
        return NVF_ERROR;
    }
    std::vector<AVDictionary *> probe(k.input->nb_streams, nullptr);
    if (query.export_film_grain) {
        for (AVDictionary *&options : probe) g_av.av_dict_set(&options, "export_side_data", "film_grain", 0);
    }
    result = g_demux.avformat_find_stream_info(k.input, probe.data());
    for (AVDictionary *&options : probe) g_av.av_dict_free(&options);
    if (result < 0) {
        why = "its streams could not be probed: " + av_error(result);
        return result == AVERROR_EXIT || stop(context) ? NVF_ABORTED : NVF_ERROR;
    }
    listed = listed_streams(k.input, query, why);
    if (listed.empty()) return NVF_ERROR;
    for (unsigned i = 0; i < k.input->nb_streams; i++) {
        if (!listed[i]) k.input->streams[i]->discard = AVDISCARD_ALL;
    }
    return 0;
}

// read_interval_packets' interval, its names kept: from the first listed
// packet with a time to the interval's end, a count of listed packets or a
// time (microseconds) that the listed packets' times reach, given or
// counted from the first.
struct IntervalWindow {
    const PacketQuery &query;
    int64_t cur_ts;  // the last listed packet's time with one, at first the file's start
    int64_t start = -INT64_MAX, end;
    bool has_start = false, has_end;
    long long frame_count = 0;

    IntervalWindow(const PacketQuery &q, int64_t file_start)
        : query(q), cur_ts(file_start), end(q.end), has_end(q.has_end && !q.end_is_offset) {}

    // Whether a listed packet, of a stream with `time_base`, is within the
    // interval (counted in); false: it is past the end, where the listing
    // stops.
    bool takes(const AVPacket &packet, AVRational time_base) {
        const int64_t pts = packet.pts != AV_NOPTS_VALUE ? packet.pts : packet.dts;
        if (pts != AV_NOPTS_VALUE) cur_ts = g_demux.av_rescale_q(pts, time_base, AV_TIME_BASE_Q);
        if (!has_start && cur_ts != AV_NOPTS_VALUE) {
            start = cur_ts;
            has_start = true;
        }
        if (has_start && !has_end && query.end_is_offset) {
            end = start + query.end;
            has_end = true;
        }
        if (query.end_is_offset && query.end_is_packets) {
            if (frame_count >= query.end) return false;
        } else if (has_end && cur_ts != AV_NOPTS_VALUE && cur_ts >= end) {
            return false;
        }
        frame_count++;
        return true;
    }
};

// The packets an ffprobe command lists (`-show_packets` with `query`'s
// options), read as fftools/ffprobe.c 9.0.2 reads them: opened as
// open_input_file opens the file (open_for_listing), then
// read_interval_packets: the seek to the interval's start (its stream
// picked among those kept), the packets to its end (IntervalWindow), or to
// the end of the file or the first read error, where ffprobe stops too,
// its packets so far listed. NVF_END when read, NVF_ABORTED, or NVF_ERROR
// (why) where ffprobe would fail (it is then asked, for its own error) or
// where FFmpeg here might read the file otherwise than the user's ffprobe
// (open_for_listing). `k` keeps the read's FFmpeg logs to itself, as a
// preview's.
int list_packets(KeyframeDecode &k, const char *path, const char *format_name, const PacketQuery &query,
                 StopCall stop, PacketSink sink, void *context, std::string &why) {
    std::vector<char> listed;
    int result = open_for_listing(k, path, format_name, query, stop, context, listed, why);
    if (result != 0) return result;
    IntervalWindow window(query, k.input->start_time);
    if (query.has_start) {
        result = g_demux.avformat_seek_file(k.input, -1, -INT64_MAX, query.start, INT64_MAX, 0);
        if (result < 0) {
            why = "it could not be sought: " + av_error(result);
            return result == AVERROR_EXIT || stop(context) ? NVF_ABORTED : NVF_ERROR;
        }
    }
    constexpr size_t batch_size = 4096;
    std::vector<PacketFacts> batch;
    batch.reserve(batch_size);
    const auto hand_over = [&] {
        const bool more = sink(context, batch.data(), static_cast<int>(batch.size())) == 0;
        batch.clear();
        return more;
    };
    while (true) {
        if (stop(context)) return NVF_ABORTED;
        result = g_demux.av_read_frame(k.input, k.packet);
        if (result < 0) {
            if (result == AVERROR_EXIT || stop(context)) return NVF_ABORTED;
            break;  // the end, or a read error
        }
        const AVPacket &packet = *k.packet;
        if (static_cast<size_t>(packet.stream_index) < listed.size() && listed[packet.stream_index]) {
            const AVRational time_base = k.input->streams[packet.stream_index]->time_base;
            if (!window.takes(packet, time_base)) break;
            batch.push_back({packet.pts, packet.dts, packet.duration, packet.pos, packet.size,
                             packet.flags & (AV_PKT_FLAG_KEY | AV_PKT_FLAG_DISCARD | AV_PKT_FLAG_CORRUPT),
                             packet.stream_index, time_base.num, time_base.den, packet.side_data_elems});
        }
        g_av.av_packet_unref(k.packet);
        if (batch.size() == batch_size && !hand_over()) return NVF_ABORTED;
    }
    if (!batch.empty() && !hand_over()) return NVF_ABORTED;
    return NVF_END;
}
