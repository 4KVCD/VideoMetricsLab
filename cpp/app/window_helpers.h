// Small helpers the window and its panels share: paths and text as the
// window shows them, and what the GPU check found (vship_available).
#pragma once

#include <QRect>
#include <QString>

#include <cctype>
#include <chrono>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

#include "vml/export_csv.h"
#include "vml/platform/system.h"
#include "vml/settings.h"
#include "vml/vship.h"

namespace vml::app {

inline QString qt_text(std::string_view text) {
    return QString::fromUtf8(text.data(), static_cast<qsizetype>(text.size()));
}

// Why Video Compare plays no sound for a reference without an audio track
// (or with none FFmpeg decodes), in native playback's words
// (native_soundtrack.cpp) and FFmpeg playback's (video_compare_view.cpp).
// The frame line says just "No audio track"; Advanced info says it in full
// (playback_status.cpp).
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

// A folder in the one form Settings keeps a folder in, however it came
// (typed, pasted, a dialog's answer, Locate's): the system's separators,
// repeated ones, "." and ".." worked out, and no separator at its end but a
// root's ("C:\", "/"): a Browse and a Locate of the same folder give the
// same text. A separator after a name ending in a space stays, or the
// setting's reader (folder_setting_text) would trim the name. Lexical only:
// a link in it is kept, never resolved. A Windows device path (\\?\C:\) is
// kept as it is: dropping its separator would name the volume itself.
inline std::filesystem::path normal_folder(const std::filesystem::path& folder) {
    if (platform::is_device_path(platform::path_text(folder))) {
        return folder;
    }
    std::filesystem::path normal = folder.lexically_normal();
    if (normal.has_relative_path() && !normal.has_filename()) {  // "C:\ffmpeg\bin\"; lexically_normal keeps it
        std::filesystem::path parent = normal.parent_path();
        const std::string name = platform::path_text(parent.filename());
        if (name.empty() || !std::isspace(static_cast<unsigned char>(name.back()))) {
            normal = std::move(parent);
        }
    }
    return normal;
}

namespace detail {

inline QString typed_folder_in(const QString& typed, const std::filesystem::path* base) {
    const std::string text = folder_setting_text(typed.toStdString());
    if (text.empty() || platform::is_device_path(text)) {  // as typed, its slashes too
        return QString::fromStdString(text);
    }
    const std::filesystem::path folder = path_of(QString::fromStdString(text));
    return text_of(normal_folder(base != nullptr && !folder.is_absolute() ? *base / folder : folder));
}

}  // namespace detail

// A folder as typed, pasted or picked into one of Settings' folder boxes, as
// it is kept: folder_setting_text's (trimmed; on Windows, the quotes of
// Explorer's "Copy as path" off), in normal_folder's form. A relative one is
// taken in `base`, the folder used while the box is blank (the Export
// folder's), never in whatever folder the app was started in. Nothing typed:
// empty.
inline QString typed_folder(const QString& typed, const std::filesystem::path& base) {
    return detail::typed_folder_in(typed, &base);
}

// The same for a box with no such folder (FFmpeg's, the saved results'): a
// relative folder stays relative.
inline QString typed_folder(const QString& typed) { return detail::typed_folder_in(typed, nullptr); }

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
