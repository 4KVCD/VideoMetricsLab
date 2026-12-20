// Cross-platform path conversion, file metadata, PATH lookup, and disk I/O helpers.
#pragma once

#include <chrono>
#include <compare>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>

namespace vml::platform {

// Returns the user's home directory (USERPROFILE or HOMEDRIVE+HOMEPATH on Windows; HOME on POSIX).
std::filesystem::path home_directory();

// Returns true if `path` is currently locked by another process without delete
// sharing on Windows (e.g. an open std::ifstream), preventing atomic replacement.
// Returns false for read-only/inaccessible/missing files and always on POSIX.
bool open_elsewhere(const std::filesystem::path& path);

// Flushes written data for `file` to durable storage (FlushFileBuffers on
// Windows, F_FULLFSYNC/fsync on macOS, fsync on Linux). Returns an empty
// error_code on success; use disk_failed() to distinguish real I/O failures.
std::error_code flush_to_disk(const std::filesystem::path& file);

// Returns true if a flush_to_disk() error indicates a real storage failure
// (disk full, quota exceeded, I/O error, or removed device) rather than a
// filesystem or network volume that simply does not support flushing.
bool disk_failed(const std::error_code& error);

// Returns platform executable filename ("ffmpeg.exe" on Windows, "ffmpeg" on POSIX).
std::string executable_name(std::string_view name);

// Returns platform shared library filename ("libvmaf.dll", "libvmaf.so", or "libvmaf.dylib").
std::string shared_library_name(std::string_view name);

// Searches PATH directories for executable `name` (applying PATHEXT on Windows;
// intentionally skips the current directory so an untrusted local binary is not
// picked up). Returns std::nullopt if not found.
std::optional<std::filesystem::path> find_on_path(std::string_view name);

// Converts a filesystem file_time_type to system_clock::time_point deterministically
// (avoiding two-clock jitter so index timestamp comparisons stay exact).
std::chrono::system_clock::time_point system_time(std::filesystem::file_time_type time);

// Returns true on platforms where file dialogs should preserve symlink paths
// instead of resolving targets (macOS and Linux). False on Windows so .lnk
// shortcuts still resolve (junction paths are preserved by Windows automatically).
bool file_pickers_keep_links();

// Returns a file's last-modification time in nanoseconds since the Unix epoch
// (following symlinks), or std::nullopt if unreadable.
std::optional<long long> modified_ns(const std::filesystem::path& file);

// File size and modification timestamp used to detect in-place file replacement.
struct FileStamp {
    std::uintmax_t size = 0;
    long long modified_ns = 0;
    auto operator<=>(const FileStamp&) const = default;
};
// Returns the FileStamp for `file`, or std::nullopt if unreadable.
std::optional<FileStamp> file_stamp(const std::filesystem::path& file);
// Returns an in-memory cache key combining path, size, and mtime (not persisted;
// saved scores use file_identity() instead).
std::string file_key(const std::filesystem::path& file);

// Returns true if `path` resides on a network volume (UNC share or mapped
// remote drive on Windows; non-MNT_LOCAL volume on macOS). Used to disable
// SQLite WAL mode on network filesystems (saved_index.cpp).
bool on_network_drive(const std::filesystem::path& path);

// Reads an entire file in a single allocation/read (4x faster than stream
// iterators for 20 MB 4K stills: ~15 ms vs ~64 ms). Returns std::nullopt on error.
std::optional<std::string> read_file(const std::filesystem::path& path);

// Normalizes a filename for OS-native equality comparison: case-folded on
// Windows, NFC-composed on macOS, unchanged on Linux.
std::string name_as_compared(std::string_view name);

// Normalizes Unicode text to NFC on macOS (where APFS/HFS+ return NFD
// decomposed names); unchanged on Windows/Linux or for invalid UTF-8.
std::string composed_as_typed(std::string_view name);

// Converts between std::filesystem::path and UTF-8 strings.
std::string path_text(const std::filesystem::path& path);
std::filesystem::path path_from_text(std::string_view utf8);

// Strips surrounding double quotes pasted from Windows Explorer's "Copy as path"
// (no-op on POSIX, where quotes are valid filename characters).
std::string_view pasted_path(std::string_view text);
// Returns true if `text` starts with a Windows device prefix (\\?\, \\.\, or \??\ with
// either slash). Always false on POSIX.
bool is_device_path(std::string_view text);

// Resolves `path` against the current working directory without resolving
// symlinks or collapsing ".." (so relative paths stored in context.json remain
// valid when loaded from another directory). Returns `path` unchanged on error.
std::filesystem::path absolute_path(const std::filesystem::path& path);

// Converts an existing path for C libraries that open files via narrow fopen()
// (such as libvmaf): uses the active ANSI code page on Windows, falling back to
// the 8.3 short path for unrepresentable characters; returns std::nullopt if
// neither works. Returns path.string() on POSIX.
std::optional<std::string> fopen_path(const std::filesystem::path& path);

// Opens `path` in binary read mode (supporting Unicode paths and >2 GB offsets)
// and seeks to `offset`. Returns nullptr on failure.
std::FILE* open_for_reading(const std::filesystem::path& path, std::int64_t offset = 0);

}  // namespace vml::platform
