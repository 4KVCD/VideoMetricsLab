// UI formatting helpers for video probe info, bitrates, durations, CVVDP presets, and score notes.
#pragma once

#include <QString>

#include "vml/cvvdp.h"
#include "vml/metrics.h"
#include "vml/video.h"

namespace vml::app {

// Placeholder when a value does not exist (distinct from 0).
inline const QString not_computed = QStringLiteral("N/A");

// One-line Media info summary (e.g. "1920x1080, 23.98fps, hevc, film grain").
QString media_info_string(const VideoInfo& info);

// Video length as h:mm:ss.t, or empty if frame rate is unknown.
QString length_string(const VideoInfo& info);

// Duration difference to millisecond precision: "0.040 s" under 1 minute, else "h:mm:ss.mmm".
QString length_difference_string(double seconds);

// Tooltip describing detected film grain kinds and whether grain is applied during scoring.
QString film_grain_note(const VideoInfo& info);

// Human-readable bitrate (Mb/s >= 1M, else kb/s), prefixed with "≈" if estimated or whole-file.
QString bitrate_string(const VideoInfo& info);

// Tooltip explaining approximate/whole-file bitrate values, or empty if exact video bitrate.
QString bitrate_note(const VideoInfo& info);

// Display label for a CVVDP preset (translates built-ins, preserves user names verbatim).
QString preset_label(const CvvdpPreset& preset);

// Display label for the automatic SDR/HDR CVVDP display choice.
QString automatic_cvvdp_label();

// Localized one-line display description for tooltips (CvvdpDisplay::describe() is English for logs).
QString display_description(const CvvdpDisplay& display);

// Tooltip explaining infinite frame scores (XPSNR / PSNR-HVS-M) and how they contribute to the mean.
QString infinite_frames_text(const MetricDefinition& metric, long long infinite, long long count);

}  // namespace vml::app
