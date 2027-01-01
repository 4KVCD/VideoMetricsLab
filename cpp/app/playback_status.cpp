#include "playback_status.h"

#include <utility>

#include "i18n.h"
#include "window_helpers.h"

namespace vml::app {

namespace {

using namespace playback;

// Build detail strings in English first, then translate via tr_message()
// (dynamic FFmpeg error messages arrive in English).

QString playing_or_paused(bool playing) { return playing ? QStringLiteral("Playing") : QStringLiteral("Paused"); }

QString counted(const Streams& streams) {
    return QStringLiteral("%1/%2 streams").arg(streams.running).arg(streams.limit);
}

QStringList no_sound_parts(const NoSound& none) { return {QStringLiteral("audio unavailable"), none.why}; }

// `side`: "source" or "test".
QStringList decoding_parts(const NativeDecoding& decoding, const QString& side, bool software_output) {
    QStringList parts{
        QString::fromUtf8("%1\xC3\x97%2 %3")
            .arg(decoding.width)
            .arg(decoding.height)
            .arg(decoding.pixel_format),
        QStringLiteral("memory:") + decoding.memory,
        decoding.gpu ? QStringLiteral("%1 GPU: %2 %3").arg(side, *decoding.gpu, decoding.decoder)
                     : QStringLiteral("%1 software: %2").arg(side, decoding.decoder)};
    switch (decoding.grain) {
        case NativeDecoding::Grain::none: break;
        case NativeDecoding::Grain::added: parts.append(QString::fromUtf8(N_("film grain added"))); break;
        case NativeDecoding::Grain::left_out: parts.append(QString::fromUtf8(N_("film grain left out"))); break;
        case NativeDecoding::Grain::not_shown:
            parts.append(QString::fromUtf8(N_("film grain not shown (no VVdeC)")));
            break;
    }
    switch (decoding.shading) {
        case NativeShading::none: break;
        case NativeShading::sdr:
            if (!software_output) parts.append(QString::fromUtf8("GPU HDR\xE2\x86\x92SDR"));
            parts.append(QString::fromUtf8("fixed Reinhard 1000\xE2\x86\x92" "100 nit"));
            break;
        case NativeShading::hdr:
            parts.append(QString::fromUtf8("GPU colors \xE2\x86\x92 PQ BT.2020, HDR kept"));
            break;
    }
    return parts;
}

QString describe_processing(PlaybackProcessing processing) {
    switch (processing) {
        case PlaybackProcessing::interop: return QStringLiteral("GPU decode + GPU tone mapping/RGB");
        case PlaybackProcessing::transfer:
            return QStringLiteral("hardware decode + GPU tone mapping/RGB (host transfer)");
        case PlaybackProcessing::software: return QStringLiteral("software decode + GPU tone mapping/RGB");
        case PlaybackProcessing::cpu: return QStringLiteral("CPU fallback (GPU processing unavailable)");
    }
    return {};
}

QStringList parts_of(const Native& native) {
    QStringList parts{playing_or_paused(native.playing), native.player, counted(native.streams)};
    if (!native.locked) parts.append(QStringLiteral("Buffering locked pair"));
    else if (!native.software_output) parts.append(QStringLiteral("Frame-locked GPU pair"));
    parts += native.no_sound ? no_sound_parts(*native.no_sound) : QStringList{QStringLiteral("source soundtrack")};
    parts.append(native.presenter);
    if (native.source) {
        parts += decoding_parts(*native.source, QStringLiteral("source"), native.software_output);
    }
    if (native.test) {
        parts += decoding_parts(*native.test, QStringLiteral("test"), native.software_output);
    }
    return parts;
}

QStringList parts_of(const FfmpegStarting& starting) {
    QStringList parts{playing_or_paused(starting.playing), QStringLiteral("Preparing source/current/adjacent videos"),
                      QStringLiteral("GPU tone mapping and RGB")};
    if (!starting.native_problem.isEmpty()) {
        parts.append(QStringLiteral("native fallback: ") + starting.native_problem);
    }
    return parts;
}

QStringList parts_of(const Ffmpeg& ffmpeg) {
    QStringList parts{playing_or_paused(ffmpeg.playing), counted(ffmpeg.streams),
                      ffmpeg.test ? describe_processing(ffmpeg.test->way) : QStringLiteral("GPU processing starting")};
    if (ffmpeg.test && !ffmpeg.test->failed_before.isEmpty()) {
        parts.append(QStringLiteral("retry: ") + ffmpeg.test->failed_before);
    }
    if (ffmpeg.instead_of_native) {
        parts.append(QStringLiteral("SDR preview (native playback unavailable)"));
    }
    if (ffmpeg.grain_not_shown) {
        parts.append(QString::fromUtf8(N_("film grain not shown (FFmpeg playback)")));
    }
    if (ffmpeg.no_sound) {
        parts += no_sound_parts(*ffmpeg.no_sound);
    }
    return parts;
}

QStringList parts_of(const Idle& idle) { return {playing_or_paused(idle.playing)}; }

QStringList parts_of(const CannotPlay& cannot) { return {cannot.why}; }

QStringList parts_of(const Buffering& /*buffering*/) {
    return {QStringLiteral("Buffering the selected video; adjacent videos are preparing in the background")};
}

QStringList parts_of(const Failed& failed) {
    return {failed.video ? QStringLiteral("Video %1 could not play: ").arg(*failed.video) + failed.error
                         : QStringLiteral("Selected video failed: ") + failed.error};
}

QStringList parts_of(const Ended& /*ended*/) { return {QStringLiteral("Playback ended")}; }

// Compact no-sound label for the status bar (full reason appears in Advanced info).
QString no_sound_text(const NoSound& none) {
    return none.kind == NoSound::Kind::no_track ? app::tr("No audio track")
                                                : app::tr("No sound: {reason}", {{"reason", tr_message(none.why)}});
}

}  // namespace

QStringList playback_details(const PlaybackStatus& status) {
    QStringList lines = std::visit([](const auto& now) { return parts_of(now); }, status);
    for (QString& line : lines) {
        line = tr_message(line);
    }
    return lines;
}

QString playback_line(const PlaybackStatus& status, bool sound_wanted) {
    // Combine playing/error state, concise GPU/CPU decode tags, and optional no-sound note.
    const QString doing = std::visit(
        [](const auto& now) {
            if constexpr (requires { now.playing; }) {
                return playing_or_paused(now.playing);
            } else {
                return parts_of(now).front();
            }
        },
        status);
    QStringList parts{tr_message(doing)};
    std::optional<NoSound> no_sound;
    if (const Native* native = std::get_if<Native>(&status)) {
        for (const auto& [shown, decoding] : {std::pair(N_("Source"), &native->source), std::pair(N_("Test"), &native->test)}) {
            if (*decoding) {
                parts.append(app::tr("{side}: {mode} decode",
                                     {{"side", app::tr(shown)}, {"mode", (*decoding)->gpu ? "GPU" : "CPU"}}));
            }
        }
        no_sound = native->no_sound;
    } else if (const Ffmpeg* ffmpeg = std::get_if<Ffmpeg>(&status)) {
        no_sound = ffmpeg->no_sound;
    }
    if (no_sound && sound_wanted) {
        parts.append(no_sound_text(*no_sound));
    }
    return parts.join(QString::fromUtf8(" \xC2\xB7 "));
}

}  // namespace vml::app
