// How probe results and scores are rendered as text and colour in the table
// (the Python app's vmaf_app/ui/formatting.py): data in, something to show
// out, so the wording and thresholds are in one place.
#pragma once

#include <QString>

#include "vml/cvvdp.h"
#include "vml/metrics.h"
#include "vml/video.h"

namespace vml::app {

// Shown wherever a value genuinely doesn't exist, as opposed to being 0.
inline const QString not_computed = QStringLiteral("N/A");

// The one-line summary shown in the Media info column: "1920x1080, 23.98fps,
// hevc", and "film grain" or "film grain left out" for a video whose stream
// asks for film grain, as it is scored (film_grain_scoring.h).
QString media_info_string(const VideoInfo& info);

// How long the video lasts, h:mm:ss; nothing where its frame rate is not known.
QString length_string(const VideoInfo& info);

// How much two lengths differ (`seconds`, at or above 0), to the
// millisecond: "0.040 s" under a minute, where a frame's difference and ten
// seconds' must look different, else "1:59:55.000".
QString length_difference_string(double seconds);

// The video's film grain for the Media info tooltip: its kinds, and whether
// it is scored with it, or why it is left out where that is no choice. Empty
// for a video with none, or not read.
QString film_grain_note(const VideoInfo& info);

// Bitrate at a human scale: Mb/s once it is over a megabit, else kb/s; "≈"
// when it is not the video's own: the file's minus its audio's, or the whole
// file's, the soundtrack included (bitrate_note).
QString bitrate_string(const VideoInfo& info);

// The Bitrate cell's tooltip: what the figure is when it is not the video's
// own.
QString bitrate_note(const VideoInfo& info);

// A CVVDP preset's name as shown: a built-in one's translated, the user's own
// as they wrote it. The name itself stays the identifier.
QString preset_label(const CvvdpPreset& preset);

// The CVVDP display choice that follows the reference (automatic_cvvdp_preset),
// as the Settings and Options lists show it.
QString automatic_cvvdp_label();

// A display in one line, for tooltips, in the window's language (the Python
// app's display_description): '30" 3840x2160 SDR, 200 nits, 250 lux, 0.75 m
// (2.0 x screen height)'. CvvdpDisplay::describe() gives it in English, for
// the log.
QString display_description(const CvvdpDisplay& display);

// A mean's tooltip where `infinite` of its `count` frames scored infinity
// (XPSNR, PSNR-HVS-M and its planes): what that says of them, and how the
// mean takes them. Not that they are identical to the reference: XPSNR reads
// the luma alone, a plane's score that plane alone, and PSNR-HVS-M leaves out
// what it takes for masked.
QString infinite_frames_text(const MetricDefinition& metric, long long infinite, long long count);

}  // namespace vml::app
