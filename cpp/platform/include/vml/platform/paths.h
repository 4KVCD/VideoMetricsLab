// Paths and files: their text, the folders and programs the system names, and
// what it says of a file.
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

// The user's home folder, as Python's Path.home() finds it: USERPROFILE on
// Windows, HOME elsewhere.
std::filesystem::path home_directory();

// Whether the file `path` is open elsewhere in a way that keeps it from
// being replaced (Windows: opened without leave to delete it, as
// std::ifstream opens a file), so that it may be once closed. False for a
// file read-only, one not the user's to change, or none there; and on other
// systems, which replace a file open elsewhere.
bool open_elsewhere(const std::filesystem::path& path);

// Waits until what was written to `file` is on the disk itself, where a power
// cut leaves it, not only in the system's memory. Why it may not be there
// (disk_failed says which kind of reason); none once it is.
std::error_code flush_to_disk(const std::filesystem::path& file);

// Whether `error`, flush_to_disk's, says that the disk could not take the
// file: it is full or over the user's quota, writing to it failed, or it is
// gone. Any other is a system or a drive (a network's, a virtual one) that
// does not flush when asked: the file is written as well as it can be there.
bool disk_failed(const std::error_code& error);

// A program's file name on this system: "ffmpeg.exe" on Windows, "ffmpeg"
// elsewhere.
std::string executable_name(std::string_view name);

// A shared library's file name on this system: "libvmaf.dll" on Windows,
// "libvmaf.so" on Linux, "libvmaf.dylib" on macOS, for "libvmaf".
std::string shared_library_name(std::string_view name);

// The program `name` as Python's shutil.which finds it: in the current
// folder and then each folder on the PATH on Windows (with PATHEXT's
// extensions), on the PATH elsewhere. Nothing when it is not found.
std::optional<std::filesystem::path> find_on_path(std::string_view name);

// A file's time (last_write_time's) on the system clock, converted exactly:
// the same file time always gives the same system time, as an index that
// compares a file's time with the one it recorded needs.
std::chrono::system_clock::time_point system_time(std::filesystem::file_time_type time);

// Whether a file picker is told to keep a path picked through a link as
// picked: macOS's panel (and Qt's own on Linux) otherwise gives the file the
// link points to. Not on Windows, where being told would make a picked .lnk
// shortcut come back as the shortcut itself, and a path through a junction
// is kept as picked anyway.
bool file_pickers_keep_links();

// When a file was last written, in nanoseconds since 1970 (Python's
// st_mtime_ns), a symbolic link's being the file's it leads to; nothing when
// it cannot be read.
std::optional<long long> modified_ns(const std::filesystem::path& file);

// A file as it is now: what tells it from another put in its place under the
// same name.
struct FileStamp {
    std::uintmax_t size = 0;
    long long modified_ns = 0;
    auto operator<=>(const FileStamp&) const = default;
};
// `file`'s, or nothing when it cannot be read.
std::optional<FileStamp> file_stamp(const std::filesystem::path& file);
// The key of what the app keeps of `file` while it runs: its path and stamp
// (never saved: the saved scores have file_identity).
std::string file_key(const std::filesystem::path& file);

// Whether `path` is on a network drive (a mapped drive or a share's
// \\server\share path on Windows; a volume macOS does not call local):
// SQLite's write-ahead log needs memory shared on one computer, and is not
// used there (saved_index.cpp). False where it cannot be told.
bool on_network_drive(const std::filesystem::path& path);

// The whole of a file, in one read, as Python's read_bytes() reads it, or
// nothing when it cannot be read. Read byte by byte through a stream, a 20 MB
// picture of a 4K frame took 64 ms rather than 15.
std::optional<std::string> read_file(const std::filesystem::path& path);

// A file name in the form the system compares names in: on Windows, whose
// file systems ignore case, in lower case (every language's letters); on
// macOS, whose file systems ignore how an accent is written, composed (NFC).
// Elsewhere, as it is.
std::string name_as_compared(std::string_view name);

// A name in the form a person types it: on macOS, whose file systems keep or
// give names decomposed (NFD: "e" and its accent apart), composed (NFC);
// elsewhere, as it is. Text that is not UTF-8 is kept as it is.
std::string composed_as_typed(std::string_view name);

// A path as UTF-8 text, and back; the app keeps paths as UTF-8.
std::string path_text(const std::filesystem::path& path);
std::filesystem::path path_from_text(std::string_view utf8);

// A path pasted from the file manager, without the quotes Windows Explorer's
// "Copy as path" puts around it (a pair; no Windows name holds a quote).
// Elsewhere a quote is a name's own: `text` as it is.
std::string_view pasted_path(std::string_view text);
// Whether `text` is a Windows device path (\\?\, \\.\ or \??\ at its start,
// with either slash), which Windows takes as it is written. Never elsewhere.
bool is_device_path(std::string_view text);

// `path` made absolute, from the working folder, as the window gives its
// videos: a video's path is recorded and read again from other folders (the
// saved scores' context.json, which the window's Saved Results reads). Links
// are not followed and ".." is kept, as Python's path.absolute() keeps them.
// `path` as it is where it cannot be made absolute.
std::filesystem::path absolute_path(const std::filesystem::path& path);

// An existing file's path as a library that opens files with fopen() needs
// it (libvmaf): on Windows in the ANSI code page, or, for a name with
// letters the code page lacks, as its short 8.3 path, where the drive keeps
// those; nothing when neither names it. Elsewhere, the path itself.
std::optional<std::string> fopen_path(const std::filesystem::path& path);

// Opens a file to read its bytes with the C library (fread), any name it
// has, from byte `offset` on (past 2 GB too); nothing when it cannot be
// opened or has no such byte.
std::FILE* open_for_reading(const std::filesystem::path& path, std::int64_t offset = 0);

}  // namespace vml::platform
