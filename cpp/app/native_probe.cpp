#include "native_probe.h"

#include <cstring>

#include "ffmpeg_api.h"
#include "vml/platform/system.h"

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

MediaOpening open_media(AVFormatContext*& format, const std::filesystem::path& path, const AVIOInterruptCB& interrupt) {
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

}  // namespace vml::app
