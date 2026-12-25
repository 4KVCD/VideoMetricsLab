#include "native_probe.h"

#include <array>

#include <cmath>
#include <cstring>

#include "ffmpeg_api.h"
#include "vml/platform/system.h"
#include "vml/video.h"

namespace vml::app {

const std::string& probe_decoder_whitelist() {
    // Function-local static initializes thread-safely on first call.
    static const std::string whitelist = [] {
        std::string names;
        void* iterator = nullptr;
        while (const AVCodec* codec = av_codec_iterate(&iterator)) {
            if (av_codec_is_decoder(codec) == 0 || std::strcmp(codec->name, "vvc") == 0) {
                continue;
            }
            if (!names.empty()) {
                names += ',';
            }
            names += codec->name;
        }
        return names;
    }();
    return whitelist;
}

// Packet probing can discover tracks or change which one FFmpeg selects.
// Only reuse import timing when the header already identifies a unique video.
static bool video_header_ready(const AVFormatContext& format, const VideoInfo& video) {
    if ((format.ctx_flags & AVFMTCTX_NOHEADER) != 0 || video.fps <= 0 || video.is_variable_frame_rate() ||
        video.soft_pulldown || video.format_name != format.iformat->name || !video.file_start_seconds ||
        !std::isfinite(*video.file_start_seconds) || std::abs(*video.file_start_seconds) >= 9e9) {
        return false;
    }
    const AVStream* stream = nullptr;
    for (unsigned i = 0; i < format.nb_streams; ++i) {
        const AVStream* track = format.streams[i];
        if (track->codecpar->codec_type == AVMEDIA_TYPE_UNKNOWN) {
            return false;
        }
        if (track->codecpar->codec_type == AVMEDIA_TYPE_VIDEO) {
            if (stream != nullptr || (track->disposition & AV_DISPOSITION_ATTACHED_PIC) != 0) {
                return false;
            }
            stream = track;
        }
    }
    if (stream == nullptr || stream->time_base.num <= 0 || stream->time_base.den <= 0) {
        return false;
    }
    const AVCodecParameters& par = *stream->codecpar;
    const AVRational rate = stream->avg_frame_rate.num > 0 ? stream->avg_frame_rate : stream->r_frame_rate;
    if (par.width <= 0 || par.height <= 0 || par.width != video.width || par.height != video.height ||
        video.codec_name != avcodec_get_name(par.codec_id) || rate.den <= 0 || av_q2d(rate) != video.fps) {
        return false;
    }
    // AVC and HEVC need parameter sets before the first packet. VP9 and
    // ProRes carry their decoding parameters in the pictures themselves.
    switch (par.codec_id) {
    case AV_CODEC_ID_H264:
    case AV_CODEC_ID_HEVC:
        return par.extradata && par.extradata_size > (par.codec_id == AV_CODEC_ID_H264 ? 7 : 23) &&
               par.extradata[0] == 1;
    case AV_CODEC_ID_AV1:
        return par.extradata && par.extradata_size > 4 && par.extradata[0] == 0x81;
    case AV_CODEC_ID_VP9:
    case AV_CODEC_ID_PRORES:
        return true;
    default:
        return false;
    }
}

MediaOpening open_media(AVFormatContext*& format, const std::filesystem::path& path, const AVIOInterruptCB& interrupt,
                        const VideoInfo* video) {
    using Step = MediaOpening::Step;
    format = avformat_alloc_context();
    if (format == nullptr) {
        return {Step::out_of_memory, AVERROR(ENOMEM)};
    }
    // Owned by `format` and freed on avformat_close_input() / failed open.
    format->codec_whitelist = av_strdup(probe_decoder_whitelist().c_str());
    if (format->codec_whitelist == nullptr) {
        return {Step::out_of_memory, AVERROR(ENOMEM)};
    }
    format->interrupt_callback = interrupt;
    if (const int error = avformat_open_input(&format, platform::path_text(path).c_str(), nullptr, nullptr); error < 0) {
        return {Step::not_opened, error};
    }
    if (video && video->path == path && video_header_ready(*format, *video)) {
        return {Step::from_header, 0};
    }
    // A transport stream still needs track discovery, but playback already
    // knows the duration. Avoid the extra seeks and reads at the end of the file.
    if (video && video->path == path && video->format_name == "mpegts" && video->duration > 0 &&
        video->file_start_seconds && std::strcmp(format->iformat->name, "mpegts") == 0) {
        format->skip_estimate_duration_from_pts = 1;
    }
    if (const int error = avformat_find_stream_info(format, nullptr); error < 0) {
        return {Step::not_probed, error};
    }
    return {};
}

void read_only(AVFormatContext& format, int stream) {
    for (unsigned index = 0; index < format.nb_streams; ++index) {
        if (static_cast<int>(index) != stream) {
            format.streams[index]->discard = AVDISCARD_ALL;
        }
    }
}

QString av_error_text(int code) {
    std::array<char, AV_ERROR_MAX_STRING_SIZE> text{};
    av_strerror(code, text.data(), text.size());
    return QString::fromUtf8(text.data());
}

}  // namespace vml::app
