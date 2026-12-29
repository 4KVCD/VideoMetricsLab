// Shared UI helpers for path/string conversions, window clamping, and cached
// Vship GPU availability checks.
#pragma once

#include <QRect>
#include <QString>
#include <QStringView>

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

// Monotonic steady clock in seconds (for elapsed-time intervals).
inline double seconds_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Clamps `window` to fit inside `room` (shrinking first if larger, then shifting).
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

// Sanitizes `text` into a readable filename (replacing OS-forbidden characters with '_').
inline QString file_safe(const QString& text) { return QString::fromStdString(file_name_of(text.toStdString())); }

// Builds a suggested Save dialog filename from a sanitized `stem` and `suffix`.
inline QString suggested_file_name(const QString& stem, const QString& suffix) { return file_safe(stem) + suffix; }

// Converts UI text into a filesystem path with native separators.
inline std::filesystem::path path_of(const QString& text) {
    return platform::path_from_text(text.toStdString()).make_preferred();
}

// Lexically normalizes a folder path for Settings storage: native separators,
// collapsed `.`/`..`, and trailing separator stripped (except roots like "C:\"
// or "/", device paths like "\\?\C:\", or names ending in whitespace whose
// trailing slash protects them from trimming). Does not resolve symlinks.
inline std::filesystem::path normal_folder(const std::filesystem::path& folder) {
    if (platform::is_device_path(platform::path_text(folder))) {
        return folder;
    }
    std::filesystem::path normal = folder.lexically_normal();
    if (normal.has_relative_path() && !normal.has_filename()) {  // strip trailing slash from e.g. "C:\ffmpeg\bin\"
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
    if (text.empty() || platform::is_device_path(text)) {  // keep device paths verbatim
        return QString::fromStdString(text);
    }
    const std::filesystem::path folder = path_of(QString::fromStdString(text));
    return text_of(normal_folder(base != nullptr && !folder.is_absolute() ? *base / folder : folder));
}

}  // namespace detail

// Cleans and normalizes user-entered folder text (stripping surrounding quotes
// on Windows) and resolves relative paths against `base`.
inline QString typed_folder(const QString& typed, const std::filesystem::path& base) {
    return detail::typed_folder_in(typed, &base);
}

// Same as above, preserving relative paths as relative.
inline QString typed_folder(const QString& typed) { return detail::typed_folder_in(typed, nullptr); }

// Lexical path equality (case-insensitive with preferred separators on Windows).
inline bool same_path(const std::filesystem::path& a, const std::filesystem::path& b) {
#ifdef _WIN32
    // The usual native paths can be compared directly, including mixed case.
    if (a.native() == b.native()) return true;
    const QStringView left(a.native()), right(b.native());
    if (!left.contains(u'/') && !right.contains(u'/') && left.isValidUtf16() && right.isValidUtf16()) {
        return left.compare(right, Qt::CaseInsensitive) == 0;
    }
    return QString::compare(text_of(std::filesystem::path(a).make_preferred()),
                            text_of(std::filesystem::path(b).make_preferred()), Qt::CaseInsensitive) == 0;
#else
    return a == b;
#endif
}

// Lexical key for repeated lookups. Keep native bytes on POSIX, including non-UTF-8 names.
inline std::filesystem::path::string_type same_path_key(const std::filesystem::path& path) {
#ifdef _WIN32
    return QString::fromStdWString(std::filesystem::path(path).make_preferred().native()).toCaseFolded().toStdWString();
#else
    // libc++ preserves repeated separators in generic_string(), unlike path equality.
    const auto& bytes = path.native();
    if (bytes.find("//") == std::string::npos) return bytes;
    std::string key;
    key.reserve(bytes.size());
    for (char ch : bytes) {
        if (ch != '/' || key.empty() || key.back() != '/') key.push_back(ch);
    }
    return key;
#endif
}

// Resolves both paths (absolute + weakly_canonical) before comparing via same_path().
inline bool same_file(const std::filesystem::path& a, const std::filesystem::path& b) {
    if (a.native() == b.native()) return true;
    const auto resolved = [](const std::filesystem::path& path) {
        std::error_code error;
        const std::filesystem::path absolute = std::filesystem::absolute(path, error);
        const std::filesystem::path canonical = std::filesystem::weakly_canonical(error ? path : absolute, error);
        return error ? absolute : canonical;
    };
    return same_path(resolved(a), resolved(b));
}

// Non-blocking check for whether `build` has a usable GPU based on the latest
// completed async probe (known_vship_device). Assumes available until the first
// probe finishes; MainWindow refreshes metric cells when probing completes.
inline bool vship_available(VshipBuild build) {
    const auto known = known_vship_device(build);
    return !known || known->first.has_value();
}

}  // namespace vml::app
