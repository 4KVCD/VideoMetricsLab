// Shared libavformat open/probe helper for native playback (video, audio, and
// keyframe indexing). Excludes FFmpeg's built-in "vvc" decoder from the probe
// whitelist because FFmpeg 9.0.2 crashes on 4:0:0 VVC with chroma AFGS1 grain
// (VML uses libvvdec instead; container + VVC parser supply stream metadata).
#pragma once

#include <QString>

#include <filesystem>
#include <string>

struct AVFormatContext;
struct AVIOInterruptCB;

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

// Open and probe `path` into `format` with `interrupt` installed. Caller owns
// `format` and must close it with avformat_close_input(). Only the video
// player passes import metadata to allow a header-only open.
MediaOpening open_media(AVFormatContext*& format, const std::filesystem::path& path, const AVIOInterruptCB& interrupt,
                        const VideoInfo* video = nullptr);

// Discard packets from every stream except `stream`.
void read_only(AVFormatContext& format, int stream);

// Format an FFmpeg AVERROR code as a human-readable UTF-8 string.
QString av_error_text(int code);

}  // namespace vml::app
