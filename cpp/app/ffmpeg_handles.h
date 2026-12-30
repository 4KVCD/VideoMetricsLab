// Ownership of objects allocated by FFmpeg. Keep calls in the deleter bodies
// so creating an empty handle never resolves a delay-loaded or weak symbol.
#pragma once

#include <memory>

#include "ffmpeg_api.h"

namespace vml::app {

struct ReleaseMedia {
    void operator()(AVFormatContext* input) const { avformat_close_input(&input); }
    void operator()(AVCodecContext* codec) const { avcodec_free_context(&codec); }
    void operator()(AVCodecParserContext* parser) const { av_parser_close(parser); }
    void operator()(AVPacket* packet) const { av_packet_free(&packet); }
    void operator()(AVFrame* frame) const { av_frame_free(&frame); }
    void operator()(SwsContext* scaler) const { sws_free_context(&scaler); }
    void operator()(SwrContext* resampler) const { swr_free(&resampler); }
};

using OwnedInput = std::unique_ptr<AVFormatContext, ReleaseMedia>;
using OwnedCodec = std::unique_ptr<AVCodecContext, ReleaseMedia>;
using OwnedParser = std::unique_ptr<AVCodecParserContext, ReleaseMedia>;
using OwnedPacket = std::unique_ptr<AVPacket, ReleaseMedia>;
using OwnedFrame = std::unique_ptr<AVFrame, ReleaseMedia>;
using OwnedScaler = std::unique_ptr<SwsContext, ReleaseMedia>;
using OwnedResampler = std::unique_ptr<SwrContext, ReleaseMedia>;

}  // namespace vml::app
