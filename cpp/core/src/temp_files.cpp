#include "vml/temp_files.h"
#include "temp_files_parts.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <climits>
#include <fstream>
#include <random>
#include <stdexcept>
#include <system_error>
#include <thread>

#include "vml/app_log.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"

namespace vml {

namespace {

// How long a name without a process id is kept untouched before it goes.
constexpr std::chrono::hours kept_without_owner{7 * 24};

// How many random names are tried before making a temporary file or folder
// is given up.
constexpr int name_attempts = 100;

// A file open for reading elsewhere (std::ifstream's, here or in another
// process: vml-cli, a lookup, the Saved Results tab) cannot be replaced on
// Windows until it is closed. A read takes moments: the rename is tried
// again, waiting a little longer each time, about 3 seconds in all.
constexpr int replace_attempts = 12;

// Whether a file directly in the folder `path` is open elsewhere, without
// leave to delete it. False where `path` is no folder.
[[maybe_unused]] bool holds_an_open_file(const std::filesystem::path& path) {
    std::error_code error;
    std::filesystem::directory_iterator entry(path, error);
    for (; !error && entry != std::filesystem::directory_iterator(); entry.increment(error)) {
        if (platform::open_elsewhere(entry->path())) {
            return true;
        }
    }
    return false;
}

// Whether renaming or replacing `path` was refused because it is open
// elsewhere, or a file in it where it is a folder (and so may be renamed once
// that is closed), not for good.
bool refused_while_open([[maybe_unused]] const std::error_code& error,
                        [[maybe_unused]] const std::filesystem::path& path) {
#ifdef _WIN32
    if (error.category() != std::system_category()) {
        return false;
    }
    constexpr int access_denied = 5;
    constexpr int sharing_violation = 32;
    constexpr int lock_violation = 33;
    // Access denied is what a file open for reading elsewhere gives (opened
    // without leave to delete it, as std::ifstream opens it), and also a
    // file read-only or not the user's to change, which waiting would not
    // help: told apart by the file (#221's review).
    return error.value() == sharing_violation || error.value() == lock_violation ||
           (error.value() == access_denied && (platform::open_elsewhere(path) || holds_an_open_file(path)));
#else
    return false;
#endif
}

void sleep_to_replace(int attempt) {
    std::this_thread::sleep_for(std::chrono::milliseconds(std::min(10 << attempt, 500)));
}

// Renames `from` to `to`, again (after `wait`) while it is refused because
// `held`, the one of the two that others may be reading, is open elsewhere.
std::error_code rename_again_while_open(const std::filesystem::path& from, const std::filesystem::path& to,
                                        const std::filesystem::path& held,
                                        const std::function<void(int attempt)>& wait) {
    std::error_code error;
    for (int attempt = 0;; ++attempt) {
        error.clear();
        std::filesystem::rename(from, to, error);
        if (!error || !refused_while_open(error, held) || attempt + 1 == replace_attempts) {
            return error;
        }
        wait(attempt);
    }
}

// What a temporary file or folder's name says of its owner.
enum class Owner { none, unknown, process };

struct NameOwner {
    Owner owner = Owner::none;
    long long process = -1;  // with Owner::process; -1 for an id too large for any process
};

// The owner of the temporary file or folder `name`: none for a name that is
// not the app's, unknown for one of the app's names without a process id.
NameOwner owner_of(std::string_view name) {
    for (const std::string_view known : temp_prefixes) {
        if (!name.starts_with(known)) {
            continue;
        }
        const std::string_view rest = name.substr(known.size());
        const std::size_t digits = rest.find_first_not_of("0123456789");
        if (digits == 0 || digits == std::string_view::npos || rest[digits] != '-') {
            return {Owner::unknown};
        }
        long long process = -1;
        const auto [end, error] = std::from_chars(rest.data(), rest.data() + digits, process);
        return {Owner::process, error == std::errc() ? process : -1};
    }
    return {Owner::none};
}

// Whether the process that made a temporary file or folder still runs.
bool owner_running(long long process) {
    if (process == platform::process_id()) {
        return true;
    }
    return process >= 0 && process <= INT_MAX && platform::process_running(static_cast<int>(process));
}

}  // namespace

std::string temp_prefix(std::string_view name) {
    return std::string(name) + std::to_string(platform::process_id()) + "-";
}

int remove_leftovers(const std::filesystem::path& folder) {
    std::error_code error;
    std::filesystem::directory_iterator entry(folder, error);
    const auto now = std::filesystem::file_time_type::clock::now();
    int removed = 0;
    for (; !error && entry != std::filesystem::directory_iterator(); entry.increment(error)) {
        const NameOwner name = owner_of(platform::path_text(entry->path().filename()));
        if (name.owner == Owner::none || (name.owner == Owner::process && owner_running(name.process))) {
            continue;
        }
        if (name.owner == Owner::unknown) {
            std::error_code unread;
            const auto changed = std::filesystem::last_write_time(entry->path(), unread);
            if (unread || now - changed < kept_without_owner) {
                continue;
            }
        }
        std::error_code failed;
        std::filesystem::remove_all(entry->path(), failed);
        if (!failed) {
            ++removed;
        }
    }
    return removed;
}

bool written_in_place(std::filesystem::file_type type, const std::error_code& error, std::uintmax_t links) {
    if (type == std::filesystem::file_type::not_found) {
        return false;  // a new file (libstdc++ also sets `error` for it)
    }
    if (type == std::filesystem::file_type::regular && !error) {
        return links > 1;
    }
    return true;
}

namespace {

// Writes `bytes` as they are.
std::function<void(std::ostream&)> writer_of(std::string_view bytes) {
    return [bytes](std::ostream& out) { out.write(bytes.data(), static_cast<std::streamsize>(bytes.size())); };
}

}  // namespace

void write_file_whole(const std::filesystem::path& path, const std::function<void(std::ostream&)>& write) {
    write_file_whole(path, write, sleep_to_replace);
}

void write_file_whole(const std::filesystem::path& path, std::string_view bytes) {
    write_file_whole(path, writer_of(bytes));
}

namespace {

// Makes the folders missing on the way to `path`, or throws saying why.
void make_parent_folders(const std::filesystem::path& path) {
    if (!path.has_parent_path()) {
        return;
    }
    std::error_code error;
    std::filesystem::create_directories(path.parent_path(), error);
    if (error) {
        throw std::runtime_error(python_os_error(error, path.parent_path()));
    }
}

// Whether `path` is written in place (written_in_place, from what is there).
bool in_place(const std::filesystem::path& path) {
    std::error_code error;
    const std::filesystem::file_type type = std::filesystem::symlink_status(path, error).type();
    std::uintmax_t links = 1;
    if (type == std::filesystem::file_type::regular && !error) {
        std::error_code uncounted;  // read as one link
        const std::uintmax_t counted = std::filesystem::hard_link_count(path, uncounted);
        links = uncounted ? 1 : counted;
    }
    return written_in_place(type, error, links);
}

// Writes `write`'s bytes straight into `path`: why it could not, none when written.
std::error_code write_to(const std::filesystem::path& path, const std::function<void(std::ostream&)>& write) {
    errno = 0;
    std::ofstream file(path, std::ios::binary);
    const int opened = errno;
    if (file) {
        write(file);
    }
    file.close();  // the last of it may fail only now
    if (file) {
        return {};
    }
    return {opened != 0 ? opened : (errno != 0 ? errno : EIO), std::generic_category()};
}

// write_to, then has the disk take the bytes with `flush` (none: not asked).
// One that does not flush when asked is said in the log, once while the
// program runs, and is no failure.
std::error_code write_and_flush(const std::filesystem::path& path, const std::function<void(std::ostream&)>& write,
                                const FlushFile& flush) {
    if (const std::error_code unwritten = write_to(path, write)) {
        return unwritten;
    }
    const std::error_code unflushed = flush ? flush(path) : std::error_code();
    if (!unflushed || platform::disk_failed(unflushed)) {
        return unflushed;
    }
    static std::atomic_flag said;
    if (!said.test_and_set()) {
        app_log::write(app_log::Level::warning, "vml.temp_files",
                       "The drive could not be asked to write a saved file out at once, so a power cut just after a "
                       "save may lose it: " +
                           python_os_error(unflushed, path));
    }
    return {};
}

// write_file_whole, with `wait` called before each new try of the rename; with
// `flush`, as write_file_durably.
void write_and_rename(const std::filesystem::path& path, const std::function<void(std::ostream&)>& write,
                      const std::function<void(int attempt)>& wait, const FlushFile& flush) {
    if (in_place(path)) {
        if (const std::error_code unwritten = write_and_flush(path, write, flush)) {
            throw std::runtime_error(python_os_error(unwritten, path));
        }
        return;
    }
    std::random_device random;
    const std::filesystem::path temp =
        path.parent_path() /
        platform::path_from_text("." + platform::path_text(path.filename()) + "." + std::to_string(random()) + ".tmp");
    const auto failed = [&temp, &path](const std::error_code& why) {
        std::error_code ignored;
        std::filesystem::remove(temp, ignored);
        return std::runtime_error(python_os_error(why, path));
    };
    std::error_code unwritten = write_and_flush(temp, write, flush);
    if (unwritten == std::errc::no_such_file_or_directory || unwritten == std::errc::not_a_directory) {
        // Made only now: they are mostly there, and looking costs 1 to 2 ms a file on Windows.
        make_parent_folders(path);
        unwritten = write_and_flush(temp, write, flush);
    }
    if (unwritten) {
        throw failed(unwritten);
    }
    if (const std::error_code refused = rename_again_while_open(temp, path, path, wait)) {
        throw failed(refused);
    }
}

}  // namespace

void write_file_whole(const std::filesystem::path& path, const std::function<void(std::ostream&)>& write,
                      const std::function<void(int attempt)>& wait) {
    write_and_rename(path, write, wait, {});
}

void write_file_durably(const std::filesystem::path& path, std::string_view bytes) {
    write_file_durably(path, bytes, platform::flush_to_disk);
}

void write_file_durably(const std::filesystem::path& path, std::string_view bytes, const FlushFile& flush) {
    write_and_rename(path, writer_of(bytes), sleep_to_replace, flush);
}

std::error_code rename_when_closed(const std::filesystem::path& from, const std::filesystem::path& to,
                                   const std::function<void(int attempt)>& wait) {
    return rename_again_while_open(from, to, from, wait);
}

std::error_code rename_when_closed(const std::filesystem::path& from, const std::filesystem::path& to) {
    return rename_when_closed(from, to, sleep_to_replace);
}

bool wait_until_closed(const std::filesystem::path& path, const std::function<void(int attempt)>& wait) {
    for (int attempt = 0; platform::open_elsewhere(path); ++attempt) {
        if (attempt + 1 == replace_attempts) {
            return false;
        }
        wait(attempt);
    }
    return true;
}

bool wait_until_closed(const std::filesystem::path& path) { return wait_until_closed(path, sleep_to_replace); }

std::optional<std::filesystem::path> make_temp_folder(std::string_view prefix) {
    std::random_device random;
    for (int attempt = 0; attempt < name_attempts; ++attempt) {
        const std::filesystem::path candidate =
            std::filesystem::temp_directory_path() / (temp_prefix(prefix) + std::to_string(random()));
        std::error_code error;
        if (std::filesystem::create_directory(candidate, error)) {
            return candidate;
        }
    }
    return std::nullopt;
}

std::optional<std::filesystem::path> make_temp_file(const std::filesystem::path& folder, std::string_view prefix,
                                                    std::string_view suffix) {
    std::random_device random;
    for (int attempt = 0; attempt < name_attempts; ++attempt) {
        const std::filesystem::path candidate =
            folder / platform::path_from_text(temp_prefix(prefix) + std::to_string(random()) + std::string(suffix));
        std::error_code error;
        if (!std::filesystem::exists(candidate, error) && std::ofstream(candidate, std::ios::binary)) {
            return candidate;
        }
    }
    return std::nullopt;
}

TempFolder::~TempFolder() {
    std::error_code ignored;
    std::filesystem::remove_all(path_, ignored);
}

TempFile::~TempFile() {
    std::error_code ignored;
    std::filesystem::remove(path_, ignored);
}

}  // namespace vml
