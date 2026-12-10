// What Video Compare's playback is doing: facts from its players and decoders
// (native_pool, native_decoder, playback_worker, video_compare_view), and the
// texts the panel shows for them, made here alone.
#pragma once

#include <QString>
#include <QStringList>

#include <optional>
#include <variant>

#include "vml/native_playback.h"
#include "vml/video_playback.h"

namespace vml::app {

namespace playback {

// How the native player decodes a video, known with the first frame of each
// way of decoding.
struct NativeDecoding {
    // What is done with the film grain the video asks for; not_shown: VVdeC,
    // which adds it, is missing.
    enum class Grain { none, added, left_out, not_shown };

    int width = 0;
    int height = 0;
    bool ten_bit = false;
    QString memory;              // where its frames are ("D3D11Memory")
    std::optional<QString> gpu;  // FFmpeg's name of the GPU's decoder ("d3d11va"); nothing: decoded in software
    QString decoder;             // the decoder's own ("h264", "libdav1d")
    Grain grain = Grain::none;
    NativeShading shading = NativeShading::none;

    bool operator==(const NativeDecoding&) const = default;
};

// How FFmpeg playback decodes a video, known with its first frame.
struct FfmpegDecoding {
    PlaybackProcessing way = PlaybackProcessing::cpu;
    QString failed_before;  // why the way tried before it failed, in a line; empty: none was

    bool operator==(const FfmpegDecoding&) const = default;
};

// The decoders running, of those that may.
struct Streams {
    int running = 0;
    int limit = 0;

    bool operator==(const Streams&) const = default;
};

// Why there is no sound.
struct NoSound {
    enum class Kind {
        no_track,           // none in the reference, or none FFmpeg decodes
        preroll_timed_out,  // not ready to play in time: it may be when tried again
        other,
    };

    Kind kind = Kind::other;
    QString why;  // in English

    bool operator==(const NoSound&) const = default;
};
inline NoSound no_audio_track() {
    return {NoSound::Kind::no_track, QStringLiteral("the reference has no audio track VideoMetricsLab plays")};
}

// Nothing decodes (or not yet).
struct Idle {
    bool playing = false;

    bool operator==(const Idle&) const = default;
};

struct CannotPlay {
    QString why;

    bool operator==(const CannotPlay&) const = default;
};

// The native player plays.
struct Native {
    bool playing = false;
    Streams streams;
    bool locked = false;  // the pair due is the one on screen; else it buffers
    QString player;       // "FFmpeg D3D11"
    QString presenter;    // "Direct3D 11"
    std::optional<NoSound> no_sound;
    // Once a frame of each came. A decoder stopped and started again keeps
    // what it was until its first frame.
    std::optional<NativeDecoding> source;
    std::optional<NativeDecoding> test;

    bool operator==(const Native&) const = default;
};

// FFmpeg playback starts.
struct FfmpegStarting {
    bool playing = false;
    QString native_problem;  // why the native player does not play; empty: there is none here

    bool operator==(const FfmpegStarting&) const = default;
};

// FFmpeg playback plays.
struct Ffmpeg {
    bool playing = false;
    Streams streams;
    std::optional<FfmpegDecoding> test;  // the test video's; nothing until its first frame
    bool instead_of_native = false;      // an SDR preview then
    bool grain_not_shown = false;        // only the native player adds the grain it is scored with
    std::optional<NoSound> no_sound;

    bool operator==(const Ffmpeg&) const = default;
};

// FFmpeg playback has no pair of frames to show.
struct Buffering {
    bool operator==(const Buffering&) const = default;
};

// FFmpeg playback could not play a video.
struct Failed {
    // The test video, by its number from 1: the view counts those it plays, the
    // panel all its tab's. Nothing: the pair shown.
    std::optional<int> video;
    QString error;

    bool operator==(const Failed&) const = default;
};

// Played to the end.
struct Ended {
    bool operator==(const Ended&) const = default;
};

}  // namespace playback

using PlaybackStatus = std::variant<playback::Idle, playback::CannotPlay, playback::Native, playback::FfmpegStarting,
                                    playback::Ffmpeg, playback::Buffering, playback::Failed, playback::Ended>;

// Every detail of it, translated, a line each: Advanced info.
QStringList playback_details(const PlaybackStatus& status);

// It in short, translated: the frame line's. Playing or paused, how each
// video is decoded and, while sound is wanted, why there is none; or what
// failed.
QString playback_line(const PlaybackStatus& status, bool sound_wanted);

}  // namespace vml::app
