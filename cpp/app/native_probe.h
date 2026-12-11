// How Video Compare's native playback opens a file, for its pictures, its
// sound and its keyframes alike, and probes it (avformat_find_stream_info,
// which decodes a few pictures of each stream with the codec's default
// decoder): never with FFmpeg's own VVC decoder. The app decodes VVC with
// VVdeC (FFmpeg's decoder "libvvdec"), and FFmpeg's own crashes on a 4:0:0
// video whose AFGS1 film grain set has chroma (FFmpeg 9.0.2: it adds the
// chroma grain into planes a monochrome picture has not). The probe then
// decodes no VVC picture: the time base, frame rates and start time, all the
// app reads from the probe, come from the container and the VVC parser.
#pragma once

#include <filesystem>
#include <string>

struct AVFormatContext;
struct AVIOInterruptCB;

namespace vml::app {

// Every decoder of the bundled FFmpeg but FFmpeg's own "vvc", comma-separated
// (an AVFormatContext's codec_whitelist). Made once; the bundled libraries
// must be loaded first (load_ffmpeg_libraries).
const std::string& probe_decoder_whitelist();

// How far open_media came, and FFmpeg's error where it stopped.
struct MediaOpening {
    enum class Step { out_of_memory, not_opened, not_probed, opened };

    Step step = Step::opened;
    int error = 0;
    explicit operator bool() const { return step == Step::opened; }
};

// Opens the file at `path` as `format` and probes it; its reading stops, from
// now on, when `interrupt` says so (a file on a slow share would otherwise
// hold what reads it). `format` is the caller's to close, opened or not
// (avformat_close_input).
MediaOpening open_media(AVFormatContext*& format, const std::filesystem::path& path, const AVIOInterruptCB& interrupt);

// Only `stream` of the file is read.
void read_only(AVFormatContext& format, int stream);

}  // namespace vml::app
