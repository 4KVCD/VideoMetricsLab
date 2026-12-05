// Small helpers the window and its panels share: paths and text as the
// window shows them, and what the GPU check found (vship_available).
#pragma once

#include <QRect>
#include <QString>

#include <chrono>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

#include "vml/export_csv.h"
#include "vml/platform/system.h"
#include "vml/vship.h"

namespace vml::app {

inline QString qt_text(std::string_view text) {
    return QString::fromUtf8(text.data(), static_cast<qsizetype>(text.size()));
}

// Why Video Compare plays no sound for a reference without an audio track
// (or with none FFmpeg decodes), in native playback's words
// (native_soundtrack.cpp) and FFmpeg playback's (video_compare_view.cpp).
// The frame line says just "No audio track"; Advanced info says it in full.
inline constexpr std::string_view no_audio_track_reason = "the reference has no audio track VideoMetricsLab plays";

// A steady clock in seconds: for the differences between two readings.
inline double seconds_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// `window` inside `room` (a screen's available area): made smaller first
// where it is larger, then moved in as little as it takes. Inside already,
// unchanged.
inline QRect fit_inside(const QRect& window, const QRect& room) {
    QRect fitted(window.topLeft(), window.size().boundedTo(room.size()));
    if (fitted.right() > room.right()) {
        fitted.moveRight(room.right());
    }
    if (fitted.bottom() > room.bottom()) {
        fitted.moveBottom(room.bottom());
    }
    if (fitted.left() < room.left()) {
        fitted.moveLeft(room.left());
    }
    if (fitted.top() < room.top()) {
        fitted.moveTop(room.top());
    }
    return fitted;
}

inline QString text_of(const std::filesystem::path& path) { return QString::fromStdString(platform::path_text(path)); }

inline QString name_of(const std::filesystem::path& path) { return text_of(path.filename()); }

// `text` fit for a file name a person reads (file_name_of: what Windows
// refuses made "_"). A label a saved run was given may hold any of it; a
// video's own name keeps its spaces and brackets.
inline QString file_safe(const QString& text) { return QString::fromStdString(file_name_of(text.toStdString())); }

// A file name for a Save dialog to suggest: `stem` file_safe, then `suffix`.
inline QString suggested_file_name(const QString& stem, const QString& suffix) { return file_safe(stem) + suffix; }

// A path as the window takes it from a dialog, a drop or the reference box:
// with the system's separators, as Python's Path gives it.
inline std::filesystem::path path_of(const QString& text) {
    return platform::path_from_text(text.toStdString()).make_preferred();
}

// A folder as typed or pasted into a box (Settings' Export folder):
// trimmed, the quotes of Explorer's "Copy as path" taken off, and a
// relative one taken in `base` (the folder used while the box is blank),
// never in whatever folder the app was started in; with the system's
// separators, "." and ".." worked out. Nothing typed: empty.
inline QString typed_folder(const QString& typed, const std::filesystem::path& base) {
    QString text = typed.trimmed();
    while (text.startsWith(QLatin1Char('"'))) {
        text.remove(0, 1);
    }
    while (text.endsWith(QLatin1Char('"'))) {
        text.chop(1);
    }
    text = text.trimmed();
    if (text.isEmpty()) {
        return {};
    }
    const std::filesystem::path folder = path_of(text);
    return text_of((folder.is_absolute() ? folder : base / folder).lexically_normal());
}

// Whether two paths name the same file as Python's Path compares them: on
// Windows, whatever the case of their letters.
inline bool same_path(const std::filesystem::path& a, const std::filesystem::path& b) {
#ifdef _WIN32
    return QString::compare(text_of(std::filesystem::path(a).make_preferred()),
                            text_of(std::filesystem::path(b).make_preferred()), Qt::CaseInsensitive) == 0;
#else
    return a == b;
#endif
}

// A path as same_path compares it: two paths are same_path when their keys
// are equal, so a set of keys finds a path among many at once.
inline QString same_path_key(const std::filesystem::path& path) {
#ifdef _WIN32
    return text_of(std::filesystem::path(path).make_preferred()).toCaseFolded();
#else
    return text_of(path);
#endif
}

// Whether two paths name the same file once resolved (the Python app's
// Path.resolve() ==): a saved result records a path as it was given,
// relative or absolute, with either slash, in any case on Windows.
inline bool same_file(const std::filesystem::path& a, const std::filesystem::path& b) {
    const auto resolved = [](const std::filesystem::path& path) {
        std::error_code error;
        const std::filesystem::path absolute = std::filesystem::absolute(path, error);
        const std::filesystem::path canonical = std::filesystem::weakly_canonical(error ? path : absolute, error);
        return error ? absolute : canonical;
    };
    return same_path(resolved(a), resolved(b));
}

// Whether a GPU that Vship's `build` can use is here (SSIMULACRA2 and
// Butteraugli set to the GPU, and CVVDP, run on it), as the last GPU check of
// that build to finish found. The window never waits for a check: the app's
// default build's starts with the app and takes seconds, the other's starts
// with the first run that needs it, and a run checks again after a failed
// one. Until the first has finished, a GPU is taken to be there, and the rows
// are brought up to date when it finishes (MainWindow::refresh_metric_cells);
// a run waits for it, off the window's thread
// (MainWindow::wait_for_gpu_checks).
inline bool vship_available(VshipBuild build) {
    const auto known = known_vship_device(build);
    return !known || known->first.has_value();
}

}  // namespace vml::app
