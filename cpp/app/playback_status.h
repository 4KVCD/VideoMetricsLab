// Structured playback status types reported by Video Compare's players and
// decoders, plus formatters for the status line and Advanced info panel.
#pragma once

#include <QString>
#include <QStringList>

#include <optional>
#include <variant>

#include "vml/native_playback.h"
#include "vml/video_playback.h"

namespace vml::app {

namespace playback {

// Native decoder configuration reported on the first decoded frame.
struct NativeDecoding {
    // Film grain disposition (not_shown when VVdeC is unavailable to synthesize it).
    enum class Grain { none, added, left_out, not_shown };

    int width = 0;
    int height = 0;
    QString pixel_format = QStringLiteral("NV12");
    QString memory;              // Surface type, e.g. "D3D11Memory" or "IOSurface".
    std::optional<QString> gpu;  // Hardware backend ("d3d11va"/"videotoolbox"), or nullopt for software.
    QString decoder;             // Decoder name (e.g. "h264", "libdav1d", "splot").
    Grain grain = Grain::none;
    NativeShading shading = NativeShading::none;

    bool operator==(const NativeDecoding&) const = default;
};

// FFmpeg fallback decoder status reported on the first decoded frame.
struct FfmpegDecoding {
    PlaybackProcessing way = PlaybackProcessing::cpu;
    QString failed_before;  // Brief error from an earlier failed mode, if any.

    bool operator==(const FfmpegDecoding&) const = default;
};

// Active vs. maximum concurrent decoder count.
struct Streams {
    int running = 0;
    int limit = 0;

    bool operator==(const Streams&) const = default;
};

// Reason audio playback is unavailable.
struct NoSound {
    enum class Kind {
        no_track,           // No playable audio stream in the reference.
        preroll_timed_out,  // Timed out prerolling; retried on next seek/Play.
        other,
    };

    Kind kind = Kind::other;
    QString why;  // English reason text.

    bool operator==(const NoSound&) const = default;
};
inline NoSound no_audio_track() {
    return {NoSound::Kind::no_track, QStringLiteral("the reference has no audio track VideoMetricsLab plays")};
}

struct Idle {
    bool playing = false;

    bool operator==(const Idle&) const = default;
};

struct CannotPlay {
    QString why;

    bool operator==(const CannotPlay&) const = default;
};

// Active native GPU playback state.
struct Native {
    bool playing = false;
    Streams streams;
    bool locked = false;  // True when target pair is displayed; false while buffering.
    QString player;       // e.g. "FFmpeg D3D11"
    QString presenter;    // e.g. "Direct3D 11" or "Metal"
    std::optional<NoSound> no_sound;
    std::optional<NativeDecoding> source;
    std::optional<NativeDecoding> test;
    bool software_output = false;

    bool operator==(const Native&) const = default;
};

// FFmpeg fallback playback initializing.
struct FfmpegStarting {
    bool playing = false;
    QString native_problem;  // Why native playback was skipped/failed, if applicable.

    bool operator==(const FfmpegStarting&) const = default;
};

// Active FFmpeg fallback playback state.
struct Ffmpeg {
    bool playing = false;
    Streams streams;
    std::optional<FfmpegDecoding> test;
    bool instead_of_native = false;  // Falling back from native (SDR preview).
    bool grain_not_shown = false;    // Film grain is only synthesized in native playback.
    std::optional<NoSound> no_sound;

    bool operator==(const Ffmpeg&) const = default;
};

struct Buffering {
    bool operator==(const Buffering&) const = default;
};

// Playback error for a specific 1-based video index (or the active pair if nullopt).
struct Failed {
    std::optional<int> video;
    QString error;

    bool operator==(const Failed&) const = default;
};

struct Ended {
    bool operator==(const Ended&) const = default;
};

}  // namespace playback

using PlaybackStatus = std::variant<playback::Idle, playback::CannotPlay, playback::Native, playback::FfmpegStarting,
                                    playback::Ffmpeg, playback::Buffering, playback::Failed, playback::Ended>;

// Full multi-line localized status details for Advanced info.
QStringList playback_details(const PlaybackStatus& status);

// Compact single-line localized status for the Video Compare frame bar.
QString playback_line(const PlaybackStatus& status, bool sound_wanted);

}  // namespace vml::app
