// Atomic/durable file writes, PID-tagged temporary files/folders, and cleanup
// of leftovers from crashed processes (or legacy un-tagged items older than 7 days).
#pragma once

#include <array>
#include <filesystem>
#include <functional>
#include <optional>
#include <ostream>
#include <string>
#include <string_view>
#include <system_error>

namespace vml {

// All temporary file/folder name prefixes created by VideoMetricsLab.
inline constexpr std::array<std::string_view, 10> temp_prefixes{
    "videometricslab-perceptual-",  // CPU SSIMULACRA2/Butteraugli frames
    "vml-isolated-",                // isolated child process directory
    "vmaf_run_",                    // FFmpeg runs
    "vmaf_gpu_run_",
    "vmaf_cpu_run_",
    "vmaf_xpsnr_run_",
    "vmaf_resample_",
    "vml-vship-pts-",  // FFmpeg frame timestamps for Vship
    "vml-vmaf-v1-",    // libvmaf feature list
    "vml-keyframes-",  // FFmpeg keyframe listing (`vml-cli inspect`)
};

// Atomically writes `path` via a sibling temp file + rename (creating parent
// directories). Retries up to ~3 s if the target is open for reading on Windows.
// Symlinks, multi-hardlinked files, devices, and pipes are written in place.
// Throws std::runtime_error on failure.
void write_file_whole(const std::filesystem::path& path, const std::function<void(std::ostream&)>& write);

// Renames `from` to `to`, retrying up to ~3 s if a file is open elsewhere.
// Returns an empty error_code on success.
std::error_code rename_when_closed(const std::filesystem::path& from, const std::filesystem::path& to);

// Polls up to ~3 s until `path` is no longer open elsewhere; returns true if closed.
bool wait_until_closed(const std::filesystem::path& path);

// Overload of write_file_whole() writing raw `bytes`.
void write_file_whole(const std::filesystem::path& path, std::string_view bytes);

// Durable variant of write_file_whole() (flushes to disk before rename) for
// irreplaceable files such as saved scores. Logs once and falls back to
// write_file_whole() on drives that do not support flush.
void write_file_durably(const std::filesystem::path& path, std::string_view bytes);

// Durable, user-private (0600) atomic replacement for settings.json. Follows
// symlinks to replace their target cleanly and breaks hard links. Re-invokes
// `contents()` on each rename retry so concurrent edits are preserved.
void replace_private_file(const std::filesystem::path& path, const std::function<std::string()>& contents);

// Prepends `<name><pid>-` so remove_leftovers() can detect dead owners.
std::string temp_prefix(std::string_view name);

// Deletes app-owned temp files/folders in `folder` whose owning PID is no longer
// alive (or legacy un-tagged entries older than 7 days), ignoring locked items.
// Returns the number of items removed.
int remove_leftovers(const std::filesystem::path& folder);

// Creates a randomly named directory in the system temp dir with `temp_prefix(prefix)`,
// or nullopt after 100 failed attempts.
std::optional<std::filesystem::path> make_temp_folder(std::string_view prefix);

// Creates a randomly named empty file in `folder` with `temp_prefix(prefix)` and `suffix`,
// or nullopt after 100 failed attempts.
std::optional<std::filesystem::path> make_temp_file(const std::filesystem::path& folder, std::string_view prefix,
                                                    std::string_view suffix);

// RAII temporary directory deleted recursively on destruction.
class TempFolder {
public:
    // Creates a temp directory via make_temp_folder(), or throws `Error(failure)`.
    template <typename Error>
    static TempFolder make(std::string_view prefix, const std::string& failure) {
        std::optional<std::filesystem::path> made = make_temp_folder(prefix);
        if (!made) {
            throw Error(failure);
        }
        return TempFolder(std::move(*made));
    }
    ~TempFolder();
    TempFolder(const TempFolder&) = delete;
    TempFolder& operator=(const TempFolder&) = delete;
    const std::filesystem::path& path() const { return path_; }

private:
    explicit TempFolder(std::filesystem::path path) : path_(std::move(path)) {}
    std::filesystem::path path_;
};

// RAII temporary file deleted on destruction.
class TempFile {
public:
    // Creates a temp file via make_temp_file(), or throws `Error(failure)`.
    template <typename Error>
    static TempFile make(const std::filesystem::path& folder, std::string_view prefix, std::string_view suffix,
                         const std::string& failure) {
        std::optional<std::filesystem::path> made = make_temp_file(folder, prefix, suffix);
        if (!made) {
            throw Error(failure);
        }
        return TempFile(std::move(*made));
    }
    ~TempFile();
    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;
    const std::filesystem::path& path() const { return path_; }

private:
    explicit TempFile(std::filesystem::path path) : path_(std::move(path)) {}
    std::filesystem::path path_;
};

}  // namespace vml
