// Internal types and inline helpers shared across frame_compare_*.cpp translation units.
#pragma once

#include <QAbstractSpinBox>
#include <QComboBox>
#include <QLineEdit>
#include <QString>
#include <QWidget>

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "frame_view.h"
#include "known_black_bars.h"
#include "vml/app_log.h"
#include "vml/frame_extract.h"
#include "vml/still_pairs.h"

namespace vml::app {

// Background still-frame extraction job.
struct FrameExtractJob {
    int generation;
    std::string ffmpeg;
    FrameComparison comparison;
    long long frame;
    std::vector<FrameSide> sides;
    PreviewColorSettings colors;
};

// Background black-bar detection job for a pair's uncached sides.
struct CropDetectJob {
    std::string ffmpeg;
    VideoInfo source;
    VideoInfo distorted;
    KnownBlackBars::OfFile known_source;
    KnownBlackBars::OfFile known_distorted;
    bool test_full_frame;
};

// Background PNG still-pair export job (always HDR->SDR 8-bit PNG at `size`).
struct StillSaveJob {
    std::string ffmpeg;
    FrameComparison comparison;
    std::vector<StillPair> pairs;
    std::filesystem::path folder;
    StillSize size = StillSize::compared;
    PreviewColorMode mode;
    std::string metric_score;  // Optional worst-frame label for single-pair exports
};

namespace frame_compare_parts {

// How long the tab can remain hidden before hideEvent releases all held
// resources (decoders, frames, presenter, audio, cached stills, and the GPU
// device). When shown again, playback resumes from the same frame and the
// device is recreated off the UI thread (pre-warmed on hover via prepare_playback).
inline constexpr int release_after_ms = 30'000;

// Logs tab hide/show transitions with elapsed hidden duration so reloads after
// release_after_ms can be distinguished from other reloads.
inline void log_off_screen(const std::string& what, std::optional<qint64> off_screen_ms = std::nullopt) {
    std::string line = "Video Compare: " + what;
    if (off_screen_ms) {
        line += " (off screen " + QString::number(static_cast<double>(*off_screen_ms) / 1000.0, 'f', 1).toStdString() +
                " s)";
    }
    app_log::write(app_log::Level::info, "vml.playback", line);
}

// Returns true when focus is in an editable text, spin, or combo widget that
// should keep typing and cursor-navigation keys.
inline bool takes_typing(const QWidget* focus) {
    return qobject_cast<const QLineEdit*>(focus) != nullptr ||
           qobject_cast<const QAbstractSpinBox*>(focus) != nullptr ||
           qobject_cast<const QComboBox*>(focus) != nullptr;
}

}  // namespace frame_compare_parts

}  // namespace vml::app
