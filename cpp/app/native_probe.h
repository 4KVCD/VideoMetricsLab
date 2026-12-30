// Shared libavformat open/probe helper for native playback (video, audio, and
// keyframe indexing). Excludes FFmpeg's built-in "vvc" decoder from the probe
// whitelist because FFmpeg 9.0.2 crashes on 4:0:0 VVC with chroma AFGS1 grain
// (VML uses libvvdec instead; container + VVC parser supply stream metadata).
#pragma once

#include <QString>

#include <filesystem>
#include <string>

#include "ffmpeg_handles.h"

namespace vml {
struct VideoInfo;
}

namespace vml::app {

// Comma-separated list of all bundled FFmpeg decoders except "vvc" (requires
// load_ffmpeg_libraries() first).
const std::string& probe_decoder_whitelist();

// Result of open_media(), indicating which step failed (if any) and its AVERROR.
struct MediaOpening {
    enum class Step { out_of_memory, not_opened, not_probed, opened, from_header };

    Step step = Step::opened;
    int error = 0;
    explicit operator bool() const { return step == Step::opened || step == Step::from_header; }
};

// Open without decoding or probing. Frame type inspection only needs the
// demuxer, and must not start a decoder on a stream it has not identified.
MediaOpening open_container(OwnedInput& input, const std::filesystem::path& path, const AVIOInterruptCB& interrupt);

// Open and probe. Only the video player passes metadata for a header-only open.
MediaOpening open_media(OwnedInput& input, const std::filesystem::path& path, const AVIOInterruptCB& interrupt,
                        const VideoInfo* video = nullptr);

// Initialize an unopened decoder with the stream parameters and packet clock.
OwnedCodec codec_for_stream(const AVCodec* decoder, const AVStream& stream);

// Discard packets from every stream except `stream`.
void read_only(AVFormatContext& format, int stream);

// Format an FFmpeg AVERROR code as a human-readable UTF-8 string.
QString av_error_text(int code);

}  // namespace vml::app
