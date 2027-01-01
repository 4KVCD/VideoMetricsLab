// In-process packet listing matching `ffprobe -show_packets` (`nvf_list_packets`).
//
// Included by `software_frames.cpp` only (`libraries.h` uses anonymous-namespace globals).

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

// Video codecs for which our bundled FFmpeg has both a parser and a decoder, ensuring identical packetization to ffprobe.
bool packets_codec(AVCodecID id) {
    return id == AV_CODEC_ID_H264 || id == AV_CODEC_ID_HEVC || id == AV_CODEC_ID_VVC || id == AV_CODEC_ID_VP9 ||
           id == AV_CODEC_ID_AV1 || id == AV_CODEC_ID_MPEG2VIDEO || id == AV_CODEC_ID_VC1 || id == AV_CODEC_ID_WMV3;
}

// Additional audio/subtitle/data codecs safe for all-stream MKV/MP4 listing (either parser-backed in
// `scripts/build_ffmpeg_decoders.ps1` or parserless in FFmpeg 9.0.2). Others fall back to ffprobe.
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

// Returns true if our demuxer matches `format_name` (or is an unambiguous container when `format_name` is empty).
bool same_demuxer(const char *name, const char *format_name) {
    if (*format_name != '\0') return strcmp(name, format_name) == 0;
    return strcmp(name, "matroska,webm") == 0 || strcmp(name, "mov,mp4,m4a,3gp,3g2,mj2") == 0 ||
           strcmp(name, "mpegts") == 0 || strcmp(name, "asf") == 0;
}

// Builds a per-stream inclusion mask matching `ffprobe -select_streams` for `query`, or returns empty with `why`.
std::vector<char> listed_streams(const AVFormatContext *input, const PacketQuery &query, std::string &why) {
    std::vector<char> listed(input->nb_streams, 0);
    for (unsigned i = 0; i < input->nb_streams; i++) {
        const AVStream *stream = input->streams[i];
        const bool video = stream->codecpar->codec_type == AVMEDIA_TYPE_VIDEO;
        const bool picture = (stream->disposition & AV_DISPOSITION_ATTACHED_PIC) != 0;
        if (query.streams == PacketStreams::all) {
            listed[i] = 1;
        } else if (video && (query.streams == PacketStreams::first_video ||
                             (query.streams == PacketStreams::first_video_not_picture && !picture))) {
            listed[i] = 1;
            break;  // `v:0` / `V:0`: stop after the first matching video stream.
        }
    }
    // Only Matroska and MP4 carry exact timestamps on every packet; non-indexed containers (e.g. MPEG-TS)
    // rely on parser heuristics that can differ between FFmpeg versions on seeks or multi-stream reads.
    const bool every = query.streams == PacketStreams::all;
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
        // Attached pictures and Matroska attachments (e.g. fonts) bypass codec parsers.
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

// Opens `path` matching `ffprobe.c`'s `open_input_file` (with `scan_all_pmts` and stream filtering into `listed`).
// Returns 0 on success, `NVF_ABORTED`, or `NVF_ERROR` (with `why`) to fall back to the user's ffprobe.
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
        // Cap probe depth when `query.analysed` is false (matching ffprobe's fast-probe flags).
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

// Tracks ffprobe's `-read_intervals` end condition (packet count or timestamp limit from start or offset).
struct IntervalWindow {
    const PacketQuery &query;
    int64_t cur_ts;  // Timestamp (us) of the last timed listed packet, initialized to file start time.
    int64_t start = -INT64_MAX, end;
    bool has_start = false, has_end;
    long long frame_count = 0;

    IntervalWindow(const PacketQuery &q, int64_t file_start)
        : query(q), cur_ts(file_start), end(q.end), has_end(q.has_end && !q.end_is_offset) {}

    // Returns true if `packet` falls within the requested interval (updating counters), or false to stop reading.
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

// Lists packets matching `ffprobe -show_packets` (`read_interval_packets`), streaming batches of 4096 to `sink`.
// Returns `NVF_END` on completion, `NVF_ABORTED`, or `NVF_ERROR` (falling back to ffprobe).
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
            break;  // EOF or read error (ffprobe stops and keeps packets read so far).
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
