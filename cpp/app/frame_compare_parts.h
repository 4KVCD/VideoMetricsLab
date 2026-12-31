// Small inline helpers shared across frame_compare_*.cpp translation units.
#pragma once

#include <QAbstractSpinBox>
#include <QComboBox>
#include <QLineEdit>
#include <QString>
#include <QWidget>

#include <optional>
#include <string>

#include "vml/app_log.h"

namespace vml::app::frame_compare_parts {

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

}  // namespace vml::app::frame_compare_parts
