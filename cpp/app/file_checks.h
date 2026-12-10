#pragma once

// What Video Compare knows of the files it shows: whether each is there, and
// its identity for remembering its black bars. Read from the disk the first
// time a file is asked about, then given from what was read, and read again
// off the window's thread once that is refresh_seconds old. A file on a
// network share that a run is reading can take 100-300 ms to answer, and
// the tab asks about both of a pair's files as it is shown and hidden, and at
// every frame played: each of those asks would stop the window that long.

#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>

namespace vml::app {

class FileChecks {
public:
    // A file as read from the disk.
    struct Facts {
        bool found = false;
        // Its resolved path, size and time (platform::file_key); for one not
        // found, its path. Black bars are remembered by it, so that a file
        // replaced under the same name has its own found.
        std::string identity;
        bool operator==(const Facts&) const = default;
    };

    // How long what was read of a file is given before it is read again.
    static constexpr double refresh_seconds = 2.0;

    // Reads a file's facts; any thread.
    using Read = std::function<Facts(const std::filesystem::path&)>;
    // Has a file read again off the window's thread, then calls read_done
    // on the window's thread, with its facts or with none (not read: the
    // read was cancelled).
    using Reread = std::function<void(const std::filesystem::path&)>;
    using Clock = std::function<double()>;

    explicit FileChecks(Reread reread, Read read = read_from_disk, Clock clock = {});

    // `path`'s facts: what was read of it, or, for a file not known to be
    // there, read now. One read over refresh_seconds ago is read again
    // (reread); meanwhile it is given as it was. The window's thread only.
    Facts facts(const std::filesystem::path& path);

    // A reread's end; the window's thread only. A file found missing is
    // forgotten, so the next ask looks for it at once.
    void read_done(const std::filesystem::path& path, const std::optional<Facts>& facts);

    // Whether `path` is known to be there, without asking the disk.
    bool known_found(const std::filesystem::path& path) const { return known_.contains(path); }
    // For a file not known to be there: has it looked for off the window's
    // thread (reread), once until read_done; found, the next ask gives it
    // without a read on the window's thread. A file known to be there is
    // left as it is. So that a file put back is seen while nothing asks.
    void look_again(const std::filesystem::path& path);

    static Facts read_from_disk(const std::filesystem::path& path);

private:
    struct Known {
        Facts facts;
        double read_at = 0;
        bool rereading = false;
    };
    void remember(const std::filesystem::path& path, const Facts& facts);

    Reread reread_;
    Read read_;
    Clock clock_;
    std::map<std::filesystem::path, Known> known_;
    std::set<std::filesystem::path> looking_;  // look_again's, until read_done
};

}  // namespace vml::app
