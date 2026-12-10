// The app's temporary files and folders, and the removal of those that runs
// left behind (the Python app's temp_files).
//
// A run removes its temporary files as it ends, however it ends. A program
// that is itself ended outright (End task, a crash, a power cut) cannot, and
// the pictures of SSIMULACRA2 and Butteraugli on the CPU alone can take more
// than a gigabyte. So each name is one of the app's prefixes, then the id of
// the process that made it (temp_prefix), and the next run removes those
// whose process no longer runs (remove_leftovers). The Python app (v2.0 and
// before) named them the same way, so either removes what the other left. Names without a process
// id were made by earlier versions: they are removed once nothing has
// changed them for a week, as Windows' Disk Cleanup removes temporary files.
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

// The start of every temporary file or folder name the app uses.
inline constexpr std::array<std::string_view, 10> temp_prefixes{
    "videometricslab-perceptual-",  // the pictures of SSIMULACRA2 and Butteraugli on the CPU
    "vml-isolated-",                // a process of its own's folder
    "vmaf_run_",                    // FFmpeg's runs
    "vmaf_gpu_run_",
    "vmaf_cpu_run_",
    "vmaf_xpsnr_run_",
    "vmaf_resample_",
    "vml-vship-pts-",  // FFmpeg's frame timestamps for Vship
    "vml-vmaf-v1-",    // libvmaf's list of features
    "vml-keyframes-",  // FFmpeg's listing of a video's first keyframes (vml-cli inspect)
};

// Writes the file `path` through a temporary file beside it, renamed over it
// once whole: a full disk or a crash leaves what was there. `write` writes to
// the temporary file. Throws std::runtime_error saying why, as Python's OSError
// does.
// A file open for reading elsewhere is replaced once it is closed: the rename
// is tried again for about 3 seconds (Windows refuses it until then). One
// refused for another reason (read-only, or no leave to change it) fails at
// once.
// Folders missing on the way to `path` are made. A `path` a rename would not
// replace as it is (a symbolic link, a file with other hard links, a device
// such as NUL, a pipe) is written in place instead, as an ordinary write: a
// failure there can leave part of the file.
// The files the app and the command line write (results, exports, saved
// scores, stills) go through here, what cannot be had again through
// write_file_durably; the log is written as it goes.
void write_file_whole(const std::filesystem::path& path, const std::function<void(std::ostream&)>& write);

// Renames the file or folder `from` to `to`, where nothing is. One open for
// reading elsewhere (a folder: a file in it) is renamed once it is closed:
// tried again for about 3 seconds, as write_file_whole does. Why it could not
// be renamed, or none once it is.
std::error_code rename_when_closed(const std::filesystem::path& from, const std::filesystem::path& to);

// Waits, as rename_when_closed does, while the file `path` is open elsewhere
// (platform::open_elsewhere). Whether it is not any more.
bool wait_until_closed(const std::filesystem::path& path);

// write_file_whole of `bytes` as they are.
void write_file_whole(const std::filesystem::path& path, std::string_view bytes);

// The same for what cannot be had again (a saved score): `bytes` are on the
// disk before they take `path`'s name, so that a power cut too leaves the old
// file or the new one. Without it the name can reach the disk first, and the
// file is then empty. A link, written in place, is on the disk once this
// returns, but a power cut before then can leave part of it. Throws where the
// disk could not take them (platform::disk_failed); a drive that does not
// flush when asked is written to as write_file_whole does, which the log says
// once. Waits for the disk: not where the window waits.
void write_file_durably(const std::filesystem::path& path, std::string_view bytes);

// write_file_durably for settings.json, which can hold keys: the file is the
// user's alone (0600), from before anything is in it. And which must never be
// left cut off or empty: no link is written through. A symbolic link stays
// one, the file it leads to replaced by a temporary file beside that one; a
// file with other hard links becomes one of its own, the other names keeping
// what they held. `contents` gives the bytes, again before each new try of a
// rename refused while the file is open elsewhere: what they are made from
// may have changed meanwhile.
void replace_private_file(const std::filesystem::path& path, const std::function<std::string()>& contents);

// `name`, one of temp_prefixes, followed by this process's id and a dash:
// the start of a temporary file or folder name whose owner remove_leftovers
// can find.
std::string temp_prefix(std::string_view name);

// Removes the app's temporary files and folders in `folder` whose process no
// longer runs, and those without a process id that nothing has changed for a
// week. Leaves everything else, and anything it cannot remove (a file still
// open). Returns how many it removed.
int remove_leftovers(const std::filesystem::path& folder);

// A new folder in the system's temporary folder, named temp_prefix(prefix)
// and a random number; nothing if none could be made in 100 tries.
std::optional<std::filesystem::path> make_temp_folder(std::string_view prefix);

// A new, empty file in `folder`, named temp_prefix(prefix), a random number
// and `suffix`; nothing if none could be made in 100 tries.
std::optional<std::filesystem::path> make_temp_file(const std::filesystem::path& folder, std::string_view prefix,
                                                    std::string_view suffix);

// A temporary folder that is deleted, with everything in it, when this is.
class TempFolder {
public:
    // Makes the folder (make_temp_folder), or throws Error(failure).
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

// A temporary file that is deleted when this is.
class TempFile {
public:
    // Makes the file (make_temp_file), or throws Error(failure).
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
