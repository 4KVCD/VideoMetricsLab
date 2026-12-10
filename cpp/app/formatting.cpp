#include "formatting.h"

#include <cmath>
#include <format>

#include <QStringList>

#include "i18n.h"
#include "window_helpers.h"
#include "vml/film_grain_detect.h"
#include "vml/film_grain_scoring.h"
#include "vml/number_format.h"
#include "vml/time_format.h"

namespace vml::app {

QString media_info_string(const VideoInfo& info) {
    const QString rate = info.frame_rate_unknown() ? tr("unknown frame rate")
                                                   : QString::fromStdString(std::format("{:.2f}fps", info.fps));
    QString text = QString::fromStdString(std::format("{}x{}, ", info.width, info.height)) + rate + ", " +
                   QString::fromStdString(info.codec_name);
    const FilmGrainScoring grain = effective_film_grain(info);
    if (grain.scoring != GrainScoring::none) {
        text += ", " + (grain.scoring == GrainScoring::with ? tr("film grain") : tr("film grain left out"));
    }
    return text;
}

QString length_string(const VideoInfo& info) {
    // From its first frame, as lengths are compared (durations_match): a
    // Matroska video's duration counts from the file's zero.
    return info.frame_rate_unknown() ? QString() : QString::fromStdString(format_hms(info.length_seconds(), 1));
}

QString length_difference_string(double seconds) {
    // Under a minute as it is shown, to the millisecond: 59.9996 s is 1:00.
    return std::round(seconds * 1000) < 60'000 ? QString::fromStdString(std::format("{:.3f} s", seconds))
                                                : QString::fromStdString(format_hms(seconds, 3));
}

QString film_grain_note(const VideoInfo& info) {
    const FilmGrainScoring grain = effective_film_grain(info);
    if (grain.scoring == GrainScoring::none) {
        return {};
    }
    QStringList kinds;
    for (const std::string& name : film_grain_names(grain.kinds)) {
        kinds.append(name == "h274"           ? QStringLiteral("H.274")
                     : name == "h274 model 1" ? tr("H.274 model 1")
                     : name == "afgs1"        ? QStringLiteral("AFGS1")
                     : name == "av1"          ? QStringLiteral("AV1")
                     : name == "av2"          ? QStringLiteral("AV2")
                                              : QString::fromStdString(name));
    }
    const QString listed = kinds.join(", ");
    if (!grain.why_without.empty()) {
        return tr("Film grain ({kinds}) left out: {why}",
                  {{"kinds", listed}, {"why", tr_message(QString::fromStdString(grain.why_without))}});
    }
    return grain.scoring == GrainScoring::with
               ? tr("Film grain ({kinds}): the scores are made with it, as viewers see the video", {{"kinds", listed}})
               : tr("Film grain ({kinds}): the scores are made without it, from the coded pictures",
                    {{"kinds", listed}});
}

QString bitrate_string(const VideoInfo& info) {
    if (info.bit_rate == 0) {
        return not_computed;
    }
    const QString approximate =
        info.bit_rate_whole_file || info.bit_rate_estimated ? QStringLiteral("≈") : QString();
    if (info.bit_rate >= 1'000'000) {
        return approximate + tr("{rate:.1f} Mb/s", {{"rate", static_cast<double>(info.bit_rate) / 1'000'000.0}});
    }
    // Python's floor division: bitrates are never negative.
    return approximate + tr("{rate} kb/s", {{"rate", info.bit_rate / 1000}});
}

QString bitrate_note(const VideoInfo& info) {
    if (info.bit_rate != 0 && info.bit_rate_whole_file) {
        return tr("The whole file's bitrate, soundtrack included: the file does not record the video's own.");
    }
    if (info.bit_rate != 0 && info.bit_rate_estimated) {
        return tr("An estimate: the file's bitrate minus its audio, subtitles, attachments (fonts) and the "
                  "container's own bytes, as the file does not record the video's own.");
    }
    return {};
}

QString preset_label(const CvvdpPreset& preset) {
    const QString name = QString::fromStdString(preset.name);
    return preset.builtin ? tr(name) : name;
}

QString automatic_cvvdp_label() { return tr("Automatic (SDR or HDR, as the reference is)"); }

QString display_description(const CvvdpDisplay& display) {
    // The resolution as CvvdpDisplay::describe() writes it: a whole number
    // as one, a hand-edited fraction ("3840.5") as it is.
    const auto resolution = [](double value) {
        return value == std::floor(value) ? std::to_string(static_cast<long long>(value)) : python_repr(value);
    };
    return tr("{diagonal:g}\" {width}x{height} {range}, {nits:g} nits, {lux:g} lux, {distance:.2f} m "
              "({heights:.1f} x screen height)",
              {{"diagonal", display.diagonal_inches},
               {"width", resolution(display.width)},
               {"height", resolution(display.height)},
               {"range", display.hdr ? "HDR" : "SDR"},
               {"nits", display.peak_luminance},
               {"lux", display.ambient_lux},
               {"distance", display.viewing_distance_m},
               {"heights", display.distance_in_heights()}});
}

QString infinite_frames_text(const MetricDefinition& metric, long long infinite, long long count) {
    return tr("{infinite} of {count} frames scored infinity: {metric} found no difference from the reference in "
              "them. The mean counts them as frames without error.",
              {{"infinite", infinite},
               {"count", count},
               {"metric", qt_text(metric.short_label)}});
}

}  // namespace vml::app
