#include "vml/saved_index.h"

#include <sqlite3.h>

#include <algorithm>
#include <chrono>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "metric_cache_parts.h"
#include "saved_context.h"
#include "saved_identity.h"
#include "vml/app_log.h"
#include "vml/metric_cache.h"
#include "vml/platform/system.h"

namespace vml {

namespace {

// SQLite PRAGMA user_version schema version; bumps trigger an automatic rebuild from disk.
// v2: per-folder change counters (folder_state); v3: store recipe for any JSON-object
// context.json; v4: exclude identity.json from comparison saved timestamp.
constexpr int index_form = 4;

constexpr const char* schema = R"(
CREATE TABLE comparison(
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    readable INTEGER NOT NULL,
    label TEXT NOT NULL,
    source TEXT NOT NULL,
    distorted TEXT NOT NULL,
    source_identity TEXT NOT NULL,
    source_sampled TEXT NOT NULL,
    saved INTEGER NOT NULL,
    bytes INTEGER NOT NULL
);
CREATE TABLE record(
    comparison INTEGER PRIMARY KEY REFERENCES comparison(id) ON DELETE CASCADE,
    recipe TEXT NOT NULL,
    identity TEXT NOT NULL
);
CREATE TABLE score(
    comparison INTEGER NOT NULL REFERENCES comparison(id) ON DELETE CASCADE,
    file TEXT NOT NULL,
    key TEXT NOT NULL,
    saved INTEGER NOT NULL,
    bytes INTEGER NOT NULL,
    PRIMARY KEY(comparison, file)
) WITHOUT ROWID;
CREATE TABLE folder_state(
    name TEXT PRIMARY KEY,
    stamp INTEGER NOT NULL,
    open INTEGER NOT NULL,
    since INTEGER NOT NULL
) WITHOUT ROWID;
)";

// folder_state tracks concurrent edits: `stamp` increments on every changing()/changed()
// so a concurrent scan won't overwrite newer writes; `open` counts in-flight writes
// (re-read on every listing until cleared or `since` is older than stale_mark, i.e. crash).
// Listings scan disk outside the write lock to avoid blocking saves on slow network shares,
// while changed() reads under the write lock so the final writer always wins.
constexpr auto stale_mark = std::chrono::hours(24);

// Total busy-wait budget per listing/write operation across SQLite busy handler and open retries.
constexpr auto wait_budget = std::chrono::seconds(30);

// Shorter busy-wait budget for read-only lookups (records()): fall back to direct file reads quickly.
constexpr auto lookup_wait = std::chrono::seconds(2);

// Transaction batch size during initial indexing so progress persists on cancel and writers aren't starved.
constexpr std::size_t batch = 500;

struct SqliteError : std::runtime_error {
    int code;
    SqliteError(sqlite3* db, int result)
        : std::runtime_error(db ? sqlite3_errmsg(db) : sqlite3_errstr(result)), code(result) {}
};

void check(sqlite3* db, int result) {
    if (result != SQLITE_OK && result != SQLITE_ROW && result != SQLITE_DONE) {
        throw SqliteError(db, result);
    }
}

void exec(sqlite3* db, const char* sql) { check(db, sqlite3_exec(db, sql, nullptr, nullptr, nullptr)); }

// RAII wrapper for a sqlite3_stmt.
class Statement {
public:
    Statement(sqlite3* db, const char* sql) : db_(db) { check(db, sqlite3_prepare_v2(db, sql, -1, &statement_, nullptr)); }
    ~Statement() { sqlite3_finalize(statement_); }
    Statement(const Statement&) = delete;
    Statement& operator=(const Statement&) = delete;

    Statement& bind(int index, const std::string& text) {
        check(db_, sqlite3_bind_text(statement_, index, text.data(), static_cast<int>(text.size()), SQLITE_TRANSIENT));
        return *this;
    }
    Statement& bind(int index, std::int64_t number) {
        check(db_, sqlite3_bind_int64(statement_, index, number));
        return *this;
    }
    // Steps the statement; returns true if a row is available.
    bool step() {
        const int result = sqlite3_step(statement_);
        check(db_, result);
        return result == SQLITE_ROW;
    }
    void run() {
        step();
        reset();
    }
    // Resets and clears bindings for reuse.
    void reset() {
        sqlite3_reset(statement_);
        sqlite3_clear_bindings(statement_);
    }
    std::string text(int column) const {
        const auto* bytes = reinterpret_cast<const char*>(sqlite3_column_text(statement_, column));
        return bytes ? std::string(bytes, static_cast<std::size_t>(sqlite3_column_bytes(statement_, column)))
                     : std::string();
    }
    std::int64_t number(int column) const { return sqlite3_column_int64(statement_, column); }

private:
    sqlite3* db_;
    sqlite3_stmt* statement_ = nullptr;
};

// RAII IMMEDIATE write transaction (acquires write lock upfront to avoid deadlocks).
class Transaction {
public:
    explicit Transaction(sqlite3* db) : db_(db) { exec(db, "BEGIN IMMEDIATE"); }
    ~Transaction() {
        if (!done_) {
            sqlite3_exec(db_, "ROLLBACK", nullptr, nullptr, nullptr);
        }
    }
    Transaction(const Transaction&) = delete;
    Transaction& operator=(const Transaction&) = delete;
    void commit() {
        exec(db_, "COMMIT");
        done_ = true;
    }

private:
    sqlite3* db_;
    bool done_ = false;
};

std::int64_t us_of(std::chrono::system_clock::time_point time) {
    return std::chrono::duration_cast<std::chrono::microseconds>(time.time_since_epoch()).count();
}

std::chrono::system_clock::time_point time_of(std::int64_t us) {
    return std::chrono::system_clock::time_point(
        std::chrono::duration_cast<std::chrono::system_clock::duration>(std::chrono::microseconds(us)));
}

// Folder contents scanned from disk for insertion into the index.
struct ReadFolder {
    IndexedComparison comparison;
    std::string recipe;
    std::string identity;
    // False if any file/stat failed transiently (e.g. antivirus/backup lock);
    // incomplete reads are not committed so the next listing retries them.
    bool complete = true;
};

// Scans `folder` for indexing; returns nullopt if context.json is absent.
std::optional<ReadFolder> read_folder(const std::filesystem::path& folder) {
    std::error_code error;
    if (!std::filesystem::is_regular_file(folder / "context.json", error)) {
        if (error && error != std::errc::no_such_file_or_directory) {
            ReadFolder unread;
            unread.complete = false;  // stat error: cannot tell whether context.json exists
            return unread;
        }
        return std::nullopt;
    }
    ReadFolder read;
    IndexedComparison& comparison = read.comparison;
    bool unread = false;
    comparison.name = platform::path_text(folder.filename());
    // Gather file sizes, timestamps, and score files matching list_saved_comparisons().
    std::filesystem::directory_iterator file(folder, error);
    for (; !error && file != std::filesystem::directory_iterator(); file.increment(error)) {
        std::error_code not_known;
        if (!file->is_regular_file(not_known)) {
            unread = unread || not_known;
            continue;
        }
        const std::uintmax_t bytes = file->file_size(not_known);
        comparison.bytes += not_known ? 0 : bytes;
        unread = unread || not_known;
        not_known.clear();
        const std::filesystem::file_time_type written = file->last_write_time(not_known);
        unread = unread || not_known;
        const auto when = not_known ? std::chrono::system_clock::time_point() : platform::system_time(written);
        const std::string name = platform::path_text(file->path().filename());
        if (dates_saved_comparison(name)) {
            comparison.saved = std::max(comparison.saved, when);
        }
        if (std::optional<std::string> key = cache_parts::score_file_key(name)) {
            comparison.scores.push_back({name, std::move(*key), when, bytes});
        }
    }
    unread = unread || error;  // directory iteration stopped early
    const std::optional<nlohmann::json> json = cache_parts::read_json(folder / "context.json", unread);
    const std::optional<std::pair<ComparisonResult, std::string>> context =
        json ? cache_parts::comparison_of(*json) : std::nullopt;
    comparison.readable = context.has_value();
    if (context) {
        comparison.label = context->second;
        comparison.source = platform::path_text(context->first.source);
        comparison.distorted = platform::path_text(context->first.distorted);
    }
    // Record recipe for any JSON-object context.json (matching metric_cache_lookup).
    if (json && json->is_object()) {
        read.recipe = json->value("recipe", nlohmann::json()).dump();
    }
    if (const auto identity = cache_parts::SavedIdentity::read_file(folder, unread)) {
        const cache_parts::SavedVideo reference = identity->video(cache_parts::VideoSide::reference);
        comparison.source_identity = reference.path;
        comparison.source_sampled = reference.sampled;
        read.identity = identity->index_text();
    }
    read.complete = !unread;
    return read;
}

// Tracks cumulative busy-wait time across SQLite lock retries for one short-lived DB handle
// (opened per operation and closed immediately so cache folders are never held locked).
struct Waits {
    std::chrono::steady_clock::duration budget = wait_budget;
    std::chrono::steady_clock::duration waited{};
    // Sleeps for `pause` if within budget; returns false if budget would be exceeded.
    bool wait(std::chrono::milliseconds pause) {
        if (waited + pause > budget) {
            return false;
        }
        const auto start = std::chrono::steady_clock::now();
        std::this_thread::sleep_for(pause);
        waited += std::chrono::steady_clock::now() - start;  // measure actual sleep duration
        return true;
    }
};

// SQLite busy callback using stepped backoff within `Waits::budget`.
int wait_for_lock(void* waits, int count) {
    static constexpr int steps_ms[] = {1, 2, 5, 10, 15, 20, 25, 25, 25, 50, 50, 100};
    const int step = count < static_cast<int>(std::size(steps_ms)) ? steps_ms[count] : 100;
    return static_cast<Waits*>(waits)->wait(std::chrono::milliseconds(step)) ? 1 : 0;
}

struct Index {
    sqlite3* db = nullptr;
    Waits waits;
    Index() = default;
    Index(const Index&) = delete;
    Index& operator=(const Index&) = delete;
    ~Index() { sqlite3_close_v2(db); }
};

void remove_files(const std::filesystem::path& file) {
    for (const char* end : {"", "-wal", "-shm", "-journal"}) {
        std::error_code ignored;
        std::filesystem::remove(platform::path_from_text(platform::path_text(file) + end), ignored);
    }
}

// Stale-index marker files: created as an empty file when an index write fails so the
// next listing rescans all folders. Each listing renames it to a unique `.reading.<pid>-<rand>`
// marker so concurrent failures or listings don't clobber each other's markers.
constexpr std::string_view stale_name = "saved_results.stale";
constexpr std::string_view reading_prefix = "saved_results.stale.reading";  // matches legacy fixed name too

std::filesystem::path stale_marker(const std::filesystem::path& base) {
    return base / platform::path_from_text(std::string(stale_name));
}

std::filesystem::path own_reading_marker(const std::filesystem::path& base) {
    std::random_device random;
    return base / platform::path_from_text(std::string(reading_prefix) + "." + std::to_string(platform::process_id()) +
                                           "-" + std::to_string(random()));
}

// Lists any in-progress or leftover `.reading.*` markers in `base`.
std::vector<std::filesystem::path> reading_markers(const std::filesystem::path& base) {
    std::vector<std::filesystem::path> found;
    std::error_code error;
    for (std::filesystem::directory_iterator entry(base, error);
         !error && entry != std::filesystem::directory_iterator(); entry.increment(error)) {
        if (platform::path_text(entry->path().filename()).starts_with(reading_prefix)) {
            found.push_back(entry->path());
        }
    }
    return found;
}

// Returns true if any stale or reading marker exists in `base` (or `base` is unreadable).
bool marked_stale(const std::filesystem::path& base) {
    std::error_code error;
    for (std::filesystem::directory_iterator entry(base, error);
         !error && entry != std::filesystem::directory_iterator(); entry.increment(error)) {
        const std::string name = platform::path_text(entry->path().filename());
        if (name == stale_name || name.starts_with(reading_prefix)) {
            return true;
        }
    }
    return static_cast<bool>(error);
}

// Drops a stale marker beside an existing index when an update fails, forcing a full
// rescan on the next listing (no-op if no index file exists yet).
void stale(const std::filesystem::path& base) {
    std::error_code error;
    if (!std::filesystem::exists(saved_index::file(base), error)) {
        return;
    }
    std::ofstream(stale_marker(base), std::ios::binary | std::ios::app);
    app_log::write(app_log::Level::warning, "vml.saved_index",
                   "A change could not be written to the saved results' index; the next listing reads every folder");
}

// Returns true if the SQLite file header indicates WAL journal mode (bytes 18/19 == 2).
bool in_wal_mode(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    char header[20] = {};
    return file.read(header, sizeof header) && (header[18] == 2 || header[19] == 2);
}

// Opens or initializes the SQLite index database. Always uses DELETE rollback journal
// mode (not WAL) because WAL requires shared memory and breaks when a cache is accessed
// concurrently from local + network-share machines (#286). Refuses WAL databases on
// network drives and converts legacy local WAL databases back to DELETE mode.
sqlite3* open_database(const std::filesystem::path& base, Waits& waits) {
    const std::filesystem::path path = saved_index::file(base);
    const bool wal = in_wal_mode(path);
    if (wal && platform::on_network_drive(path)) {
        throw std::runtime_error("the index keeps a write-ahead log, which cannot be used over the network");
    }
    sqlite3* db = nullptr;
    const int opened = sqlite3_open_v2(platform::path_text(path).c_str(), &db,
                                       SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX, nullptr);
    std::unique_ptr<sqlite3, int (*)(sqlite3*)> owned(db, sqlite3_close_v2);
    check(db, opened);
    sqlite3_busy_handler(db, wait_for_lock, &waits);
    if (wal) {
        // Convert legacy local WAL database to rollback journal mode.
        exec(db, "PRAGMA journal_mode=DELETE");
    }
    // FULL sync ensures changing() marks hit disk before folder edits begin.
    exec(db, "PRAGMA synchronous=FULL");
    exec(db, "PRAGMA foreign_keys=ON");
    const auto form = [db] {
        Statement version(db, "PRAGMA user_version");
        return version.step() ? version.number(0) : 0;
    };
    const std::int64_t found = form();
    // Refuse read-only DBs so listings don't serve stale data while writes silently fail.
    if (sqlite3_db_readonly(db, "main") == 1) {
        throw std::runtime_error("the index file cannot be written");
    }
    if (found != index_form) {
        Transaction transaction(db);
        const std::int64_t now = form();  // re-check under lock in case another process migrated it
        if (now != index_form) {
            if (now > index_form) {
                throw std::runtime_error("the index is of a newer version of VideoMetricsLab");
            }
            exec(db, "DROP TABLE IF EXISTS score; DROP TABLE IF EXISTS record; DROP TABLE IF EXISTS comparison; "
                     "DROP TABLE IF EXISTS pending; DROP TABLE IF EXISTS folder_state;");
            exec(db, schema);
            exec(db, ("PRAGMA user_version=" + std::to_string(index_form)).c_str());
        }
        transaction.commit();
    }
    return owned.release();
}

// Opens the index for `base` (creating it if `create`), returning nullptr on failure.
std::unique_ptr<Index> index_of(const std::filesystem::path& base, bool create,
                                std::chrono::steady_clock::duration budget = wait_budget) {
    std::error_code error;
    const std::filesystem::file_status status = std::filesystem::status(saved_index::file(base), error);
    if (!create && !std::filesystem::exists(status)) {
        return nullptr;
    }
    // Bail out immediately on read-only index files instead of burning the SQLite busy timeout.
    if (std::filesystem::exists(status) &&
        (status.permissions() & std::filesystem::perms::owner_write) == std::filesystem::perms::none) {
        app_log::write(app_log::Level::warning, "vml.saved_index",
                       "The saved results' index cannot be used; the folders are read: the index file is read-only");
        return nullptr;
    }
    auto index = std::make_unique<Index>();
    index->waits.budget = budget;
    int busy = 0;
    for (int attempt = 0; attempt < 2 && !index->db; ++attempt) {
        try {
            index->db = open_database(base, index->waits);
        } catch (const SqliteError& failed) {
            // Retry transient SQLITE_BUSY during open (e.g. journal mode switch) within budget.
            if (failed.code == SQLITE_BUSY && ++busy <= 5 &&
                index->waits.wait(std::chrono::milliseconds(100 * busy))) {
                --attempt;
                continue;
            }
            // Recreate a corrupt index once (all data is reconstructible from disk folders).
            if (attempt == 0 && (failed.code == SQLITE_CORRUPT || failed.code == SQLITE_NOTADB)) {
                app_log::write(app_log::Level::warning, "vml.saved_index",
                               std::string("The saved results' index was damaged and is made again: ") + failed.what());
                remove_files(saved_index::file(base));
                continue;
            }
            app_log::write(app_log::Level::warning, "vml.saved_index",
                           std::string("The saved results' index cannot be used; the folders are read: ") +
                               failed.what());
            return nullptr;
        } catch (const std::exception& failed) {
            app_log::write(app_log::Level::warning, "vml.saved_index",
                           std::string("The saved results' index cannot be used; the folders are read: ") +
                               failed.what());
            return nullptr;
        }
    }
    return index->db ? std::move(index) : nullptr;
}

constexpr auto delete_comparison = "DELETE FROM comparison WHERE name = ?1";

// Prepare once per scan or update. Statement::run resets bindings between folders.
class FolderWriter {
public:
    explicit FolderWriter(sqlite3* db) : db_(db) {}

    void replace(const std::string& name, const std::optional<ReadFolder>& read) {
        remove_.bind(1, name).run();
        if (!read) return;
        const auto& row = read->comparison;
        add_.bind(1, name)
            .bind(2, std::int64_t{row.readable})
            .bind(3, row.label)
            .bind(4, row.source)
            .bind(5, row.distorted)
            .bind(6, row.source_identity)
            .bind(7, row.source_sampled)
            .bind(8, us_of(row.saved))
            .bind(9, static_cast<std::int64_t>(row.bytes))
            .run();
        // Keep the large recipe and identity JSON out of the UI listing.
        const std::int64_t id = sqlite3_last_insert_rowid(db_);
        record_.bind(1, id).bind(2, read->recipe).bind(3, read->identity).run();
        for (const auto& file : row.scores) {
            score_.bind(1, id)
                .bind(2, file.file)
                .bind(3, file.key)
                .bind(4, us_of(file.saved))
                .bind(5, static_cast<std::int64_t>(file.bytes))
                .run();
        }
    }

private:
    sqlite3* db_;
    Statement remove_{db_, delete_comparison};
    Statement add_{db_, "INSERT INTO comparison(name, readable, label, source, distorted, source_identity, "
                        "source_sampled, saved, bytes) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)"};
    Statement record_{db_, "INSERT INTO record(comparison, recipe, identity) VALUES (?1, ?2, ?3)"};
    Statement score_{db_, "INSERT INTO score(comparison, file, key, saved, bytes) VALUES (?1, ?2, ?3, ?4, ?5)"};
};

// Folders currently marked with open > 0 in folder_state.
struct OpenMarks {
    std::unordered_set<std::string> all;
    std::vector<std::string> stale;  // marks older than stale_mark (crashed writes) or incomplete reads
};

OpenMarks read_open_marks(sqlite3* db, std::int64_t stale_before) {
    OpenMarks marks;
    Statement rows(db, "SELECT name, since FROM folder_state WHERE open > 0");
    while (rows.step()) {
        std::string name = rows.text(0);
        if (rows.number(1) < stale_before) {
            marks.stale.push_back(name);
        }
        marks.all.insert(std::move(name));
    }
    return marks;
}

// Lists all non-hidden comparison subdirectory names under `root`, or nullopt on I/O error.
std::optional<std::set<std::string>> list_folder_names(const std::filesystem::path& root) {
    std::set<std::string> folders;
    std::error_code error;
    std::filesystem::directory_iterator entry(root, error);
    for (; !error && entry != std::filesystem::directory_iterator(); entry.increment(error)) {
        std::error_code unread;
        if (!entry->is_directory(unread)) {
            continue;
        }
        std::string name = platform::path_text(entry->path().filename());
        if (!name.starts_with('.')) {  // ignore staging directories (.deleted, .replaced)
            folders.insert(std::move(name));
        }
    }
    if (error) {
        return std::nullopt;
    }
    return folders;
}

// Returns all folder names currently present in the comparison table.
std::set<std::string> indexed_names(sqlite3* db) {
    std::set<std::string> indexed;
    Statement rows(db, "SELECT name FROM comparison");
    while (rows.step()) {
        indexed.insert(rows.text(0));
    }
    return indexed;
}

// The directory and index sets, and any stale marks, outlive the scan.
using FolderNames = std::vector<std::reference_wrapper<const std::string>>;

// Claims any stale marker under a unique `.reading.*` filename so a full rescan runs;
// removes claimed and pre-existing reading markers only when finished() is called.
class StaleReading {
public:
    explicit StaleReading(const std::filesystem::path& base) : noted_(reading_markers(base)) {
        std::error_code marked;
        if (std::filesystem::exists(stale_marker(base), marked)) {
            own_ = own_reading_marker(base);
            std::filesystem::rename(stale_marker(base), own_, marked);
            if (marked) {
                own_.clear();  // rename failed: leave marker for the next listing
            }
        }
        // Rescan if we claimed a marker, found pre-existing reading markers, or a new marker appeared.
        everything_ = !own_.empty() || !noted_.empty() || std::filesystem::exists(stale_marker(base), marked);
    }
    StaleReading(const StaleReading&) = delete;
    StaleReading& operator=(const StaleReading&) = delete;

    // True if a full rescan of all folders is required.
    bool everything() const { return everything_; }

    // Deletes all markers covered by this completed full rescan.
    void finished() const {
        std::error_code ignored;
        for (const std::filesystem::path& reading : noted_) {
            std::filesystem::remove(reading, ignored);
        }
        if (!own_.empty()) {
            std::filesystem::remove(own_, ignored);
        }
    }

private:
    std::vector<std::filesystem::path> noted_;  // pre-existing reading markers
    std::filesystem::path own_;                 // marker claimed by this rescan, if any
    bool everything_ = false;
};

// Removes deleted folders from the index under the write lock, skipping any with an
// active (non-stale) write in progress or that reappeared on disk.
void drop_gone(sqlite3* db, const std::filesystem::path& root, const FolderNames& gone,
               std::int64_t stale_before) {
    if (gone.empty()) {
        return;
    }
    Transaction transaction(db);
    // Active write: open > 0 and started within stale_mark (stale/crashed marks don't block drops).
    Statement changing(db, "SELECT 1 FROM folder_state WHERE name = ?1 AND open > 0 AND since >= ?2");
    Statement remove(db, delete_comparison);
    Statement forget(db, "DELETE FROM folder_state WHERE name = ?1");
    for (const std::string& name : gone) {
        const bool going_on = changing.bind(1, name).bind(2, stale_before).step();
        changing.reset();
        std::error_code unknown;
        // Skip if actively changing, recreated, or unreachable (e.g. dropped network share).
        if (going_on || std::filesystem::exists(root / platform::path_from_text(name), unknown) || unknown) {
            continue;
        }
        remove.bind(1, name).run();
        forget.bind(1, name).run();
    }
    transaction.commit();
}

// Batches disk reads and commits them to the index in chunks of `batch` folders.
// Captures each folder's folder_state stamp before reading and skips committing if
// the stamp changed meanwhile so concurrent writes are never clobbered.
class FolderReads {
public:
    // `count`: total folders scheduled to be read.
    FolderReads(sqlite3* db, const std::filesystem::path& root, const std::set<std::string>& indexed,
                const OpenMarks& marks, std::int64_t stale_before, std::size_t count)
        : db_(db),
          root_(root),
          indexed_(indexed),
          marks_(marks),
          stale_before_(stale_before),
          many_(count > batch),
          current_(db, "SELECT stamp FROM folder_state WHERE name = ?1"),
          // Clear stale/crashed open marks once successfully re-read (unless a newer write began).
          settle_(db, "UPDATE folder_state SET open = 0 WHERE name = ?1 AND open > 0 AND since < ?2"),
          // Mark incomplete reads with since = 0 so the next listing retries them.
          unread_(db,
                  "INSERT INTO folder_state(name, stamp, open, since) VALUES (?1, 1, 1, 0) ON CONFLICT(name) "
                  "DO UPDATE SET stamp = stamp + 1, open = max(open, 1), "
                  "since = CASE WHEN open > 0 THEN since ELSE 0 END") {
        read_.reserve(std::min(count, static_cast<std::size_t>(batch)));
        // Bulk-load stamps upfront for large scans (~10% faster at 20,000 folders).
        if (many_) {
            stamps_.reserve(count);
            Statement rows(db, "SELECT name, stamp FROM folder_state");
            while (rows.step()) {
                stamps_.emplace(rows.text(0), rows.number(1));
            }
        }
    }

    // Scans `name` from disk and flushes when the batch fills.
    void read(const std::string& name) {
        std::int64_t stamp = 0;
        if (!many_) {
            stamp = stamp_now(name);
        } else if (const auto found = stamps_.find(name); found != stamps_.end()) {
            stamp = found->second;
        }
        read_.push_back({name, stamp, read_folder(root_ / platform::path_from_text(name))});
        if (read_.size() >= batch) {
            flush();
        }
    }

    // Commits all buffered folder reads in one transaction.
    void flush() {
        if (read_.empty()) {
            return;
        }
        Transaction transaction(db_);
        for (const auto& [name, stamp, folder] : read_) {
            write(name, stamp, folder);
        }
        transaction.commit();
        read_.clear();
    }

private:
    struct Read {
        const std::string& name;  // Owned by the directory set until all batches finish.
        std::int64_t stamp;  // folder_state stamp captured before reading disk
        std::optional<ReadFolder> folder;
    };

    std::int64_t stamp_now(const std::string& name) {
        const std::int64_t stamp = current_.bind(1, name).step() ? current_.number(0) : 0;
        current_.reset();
        return stamp;
    }

    // Commits one folder inside flush()'s transaction.
    void write(const std::string& name, std::int64_t stamp, const std::optional<ReadFolder>& folder) {
        if (stamp_now(name) != stamp) {
            return;  // concurrent write happened since we read disk: skip
        }
        // Skip inserting a brand-new folder that was deleted between disk read and commit.
        std::error_code unknown;
        if (folder && stamp == 0 && !std::filesystem::exists(root_ / platform::path_from_text(name), unknown) &&
            !unknown) {
            return;
        }
        const bool marked = marks_.all.contains(name);
        if (folder && (!folder->complete || unknown)) {
            // Incomplete read: preserve existing row and mark unread so next listing retries.
            if (indexed_.contains(name) && !marked) {
                unread_.bind(1, name).run();
            }
            return;
        }
        writer_.replace(name, folder);
        if (marked) {
            settle_.bind(1, name).bind(2, stale_before_).run();
        }
    }

    sqlite3* db_;
    const std::filesystem::path& root_;
    const std::set<std::string>& indexed_;
    const OpenMarks& marks_;
    std::int64_t stale_before_;
    bool many_;  // true when stamps_ was bulk-loaded upfront
    FolderWriter writer_{db_};
    Statement current_;
    Statement settle_;
    Statement unread_;
    std::unordered_map<std::string, std::int64_t> stamps_;
    std::vector<Read> read_;  // buffered reads awaiting flush()
};

// Reconciles the SQLite index with `base/v2/` using a single directory-name listing
// (app/CLI writes update the index directly via changed(); per-folder stat on NTFS
// would add ~210 ms at 20k folders). Drops missing folders safely and indexes new or
// open-marked folders in batches. Returns false if cancelled via `stopped`.
bool bring_up_to_date(Index& index, const std::filesystem::path& base, const std::function<bool()>& stopped) {
    sqlite3* db = index.db;
    const std::filesystem::path root = base / cache_parts::format_folder;
    const std::int64_t stale_before = us_of(std::chrono::system_clock::now() - stale_mark);
    const OpenMarks marks = read_open_marks(db, stale_before);
    const std::optional<std::set<std::string>> folders = list_folder_names(root);
    if (!folders) {
        // Unreadable v2/ (e.g. dropped network share): keep index intact rather than wiping it.
        return true;
    }
    const std::set<std::string> indexed = indexed_names(db);
    const StaleReading stale_reading(base);
    // Both name sets are sorted. Match them once without per-folder queries.
    FolderNames gone, to_read;
    auto current = indexed.begin();
    for (const auto& name : *folders) {
        while (current != indexed.end() && *current < name) gone.emplace_back(*current++);
        const bool known = current != indexed.end() && *current == name;
        if (!known || stale_reading.everything() || marks.all.contains(name)) to_read.emplace_back(name);
        if (known) ++current;
    }
    for (; current != indexed.end(); ++current) gone.emplace_back(*current);
    // A crashed writer can leave a stale mark without a comparison row.
    for (const auto& name : marks.stale) {
        if (!folders->contains(name) && !indexed.contains(name)) gone.emplace_back(name);
    }
    drop_gone(db, root, gone, stale_before);
    if (!to_read.empty()) {
        FolderReads reads(db, root, indexed, marks, stale_before, to_read.size());
        for (const std::string& name : to_read) {
            if (stopped && stopped()) {
                reads.flush();
                return false;  // Preserve stale markers for the next listing.
            }
            reads.read(name);
        }
        reads.flush();
    }
    stale_reading.finished();
    if (to_read.size() > batch) {
        app_log::write(app_log::Level::info, "vml.saved_index",
                       "Read " + std::to_string(to_read.size()) + " saved comparisons into the index");
    }
    return true;
}

std::vector<IndexedComparison> all_rows(sqlite3* db) {
    std::vector<IndexedComparison> list;
    std::unordered_map<std::int64_t, std::size_t> place;
    {
        Statement rows(db,
                       "SELECT name, readable, label, source, distorted, source_identity, source_sampled, saved, "
                       "bytes, id FROM comparison ORDER BY saved DESC, name");
        while (rows.step()) {
            IndexedComparison comparison;
            comparison.name = rows.text(0);
            comparison.readable = rows.number(1) != 0;
            comparison.label = rows.text(2);
            comparison.source = rows.text(3);
            comparison.distorted = rows.text(4);
            comparison.source_identity = rows.text(5);
            comparison.source_sampled = rows.text(6);
            comparison.saved = time_of(rows.number(7));
            comparison.bytes = static_cast<std::uintmax_t>(rows.number(8));
            place.emplace(rows.number(9), list.size());
            list.push_back(std::move(comparison));
        }
    }
    Statement rows(db, "SELECT comparison, file, key, saved, bytes FROM score");
    while (rows.step()) {
        if (const auto found = place.find(rows.number(0)); found != place.end()) {
            list[found->second].scores.push_back(
                {rows.text(1), rows.text(2), time_of(rows.number(3)), static_cast<std::uintmax_t>(rows.number(4))});
        }
    }
    return list;
}

void warn(const std::exception& failed) {
    app_log::write(app_log::Level::warning, "vml.saved_index",
                   std::string("The saved results' index could not be read or written: ") + failed.what());
}

// Deletes the index file if `failed` is SQLITE_CORRUPT/SQLITE_NOTADB (detected mid-query)
// so the next listing rebuilds it cleanly; otherwise logs a warning and returns false.
bool deleted_as_damaged(const std::exception& failed, const std::filesystem::path& base,
                        std::unique_ptr<Index>& index) {
    const auto* sqlite = dynamic_cast<const SqliteError*>(&failed);
    const int code = sqlite ? sqlite->code & 0xff : 0;
    if (code != SQLITE_CORRUPT && code != SQLITE_NOTADB) {
        warn(failed);
        return false;
    }
    app_log::write(app_log::Level::warning, "vml.saved_index",
                   std::string("The saved results' index was damaged and is made again: ") + failed.what());
    index.reset();  // close DB handle before unlinking files on Windows
    remove_files(saved_index::file(base));
    return true;
}

// Runs `work` on the index for `folders`'s cache base; falls back to a stale marker
// (or deletes a corrupt DB) if the index cannot be updated.
template <typename Work>
void change_index(const std::vector<std::filesystem::path>& folders, Work work) {
    if (folders.empty()) {
        return;
    }
    const std::filesystem::path base = folders.front().parent_path().parent_path();
    std::unique_ptr<Index> index = index_of(base, false);
    if (!index) {
        stale(base);  // no-op if index doesn't exist yet; otherwise marks stale for next listing
        return;
    }
    try {
        work(*index);
    } catch (const std::exception& failed) {
        if (!deleted_as_damaged(failed, base, index)) {  // corrupt DB deleted -> next listing rebuilds
            stale(base);
        }
    }
}

}  // namespace

namespace saved_index {

std::filesystem::path file(const std::filesystem::path& base) { return base / "saved_results.sqlite"; }

std::optional<std::vector<IndexedComparison>> comparisons(const std::filesystem::path& base,
                                                          const std::function<bool()>& stopped) {
    std::error_code error;
    if (!std::filesystem::is_directory(base / cache_parts::format_folder, error)) {
        // Broken symlink/junction (e.g. unplugged drive) or stat error: keep index intact.
        std::error_code unknown;
        const std::filesystem::file_status link =
            std::filesystem::symlink_status(base / cache_parts::format_folder, unknown);
        if (error || unknown || std::filesystem::exists(link)) {
            return std::vector<IndexedComparison>{};
        }
        // v2/ genuinely absent (cache empty/cleared): clear existing index without creating one.
        if (std::unique_ptr<Index> index = index_of(base, false)) {
            try {
                Transaction transaction(index->db);
                exec(index->db, "DELETE FROM comparison; DELETE FROM folder_state WHERE open = 0;");
                transaction.commit();
            } catch (const std::exception& failed) {
                deleted_as_damaged(failed, base, index);
            }
        }
        return std::vector<IndexedComparison>{};
    }
    // Retry once if corruption is discovered mid-query and the index is deleted.
    for (int attempt = 0; attempt < 2; ++attempt) {
        std::unique_ptr<Index> index = index_of(base, true);
        if (!index) {
            return std::nullopt;
        }
        try {
            if (!bring_up_to_date(*index, base, stopped)) {
                return std::nullopt;
            }
            return all_rows(index->db);
        } catch (const std::exception& failed) {
            if (!deleted_as_damaged(failed, base, index)) {
                return std::nullopt;
            }
        }
    }
    return std::nullopt;
}

void changing(const std::filesystem::path& folder) { changing(std::vector<std::filesystem::path>{folder}); }

void changing(const std::vector<std::filesystem::path>& folders) {
    change_index(folders, [&folders](Index& index) {
        Transaction transaction(index.db);
        Statement mark(index.db,
                       "INSERT INTO folder_state(name, stamp, open, since) VALUES (?1, 1, 1, ?2) ON CONFLICT(name) "
                       "DO UPDATE SET stamp = stamp + 1, open = open + 1, since = ?2");
        const std::int64_t now = us_of(std::chrono::system_clock::now());
        for (const std::filesystem::path& folder : folders) {
            mark.bind(1, platform::path_text(folder.filename())).bind(2, now).run();
        }
        transaction.commit();
    });
}

void changed(const std::filesystem::path& folder) { changed(std::vector<std::filesystem::path>{folder}); }

void changed(const std::vector<std::filesystem::path>& folders) {
    change_index(folders, [&folders](Index& index) {
        // Read folders under the write lock so concurrent edits serialize cleanly.
        Transaction transaction(index.db);
        FolderWriter writer(index.db);
        Statement told(index.db,
                       "INSERT INTO folder_state(name, stamp, open, since) VALUES (?1, 1, 0, 0) ON CONFLICT(name) "
                       "DO UPDATE SET stamp = stamp + 1, open = max(open - 1, 0)");
        // Incomplete read (locked file): keep existing row and leave marked (since = 0)
        // so the next listing retries once unlocked.
        Statement unread(index.db,
                         "INSERT INTO folder_state(name, stamp, open, since) VALUES (?1, 1, 1, 0) ON CONFLICT(name) "
                         "DO UPDATE SET stamp = stamp + 1, open = CASE WHEN open > 1 THEN open - 1 ELSE 1 END, "
                         "since = CASE WHEN open > 1 THEN since ELSE 0 END");
        Statement forget(index.db, "DELETE FROM folder_state WHERE name = ?1 AND open = 0");
        for (const std::filesystem::path& folder : folders) {
            const std::string name = platform::path_text(folder.filename());
            const std::optional<ReadFolder> read = read_folder(folder);
            if (read && !read->complete) {
                unread.bind(1, name).run();
                continue;
            }
            writer.replace(name, read);
            told.bind(1, name).run();
            // Drop folder_state for deleted folders once no concurrent edits remain.
            std::error_code unknown;
            if (!read && !std::filesystem::exists(folder, unknown) && !unknown) {
                forget.bind(1, name).run();
            }
        }
        transaction.commit();
    });
}

std::optional<std::vector<IndexedRecord>> records(const std::filesystem::path& base,
                                                  const std::vector<std::string>& names, const CancelToken& cancel) {
    // Skip the index if a stale marker is present (rows may lag disk until next listing).
    if (marked_stale(base)) {
        return std::nullopt;
    }
    std::unique_ptr<Index> index = index_of(base, false, lookup_wait);
    if (!index) {
        return std::nullopt;
    }
    try {
        // Read-only snapshot query (no bring_up_to_date write lock): returns only settled rows
        // (open == 0); callers fall back to disk for unindexed or currently-editing folders.
        exec(index->db, "BEGIN");
        struct Done {
            sqlite3* db;
            ~Done() { sqlite3_exec(db, "COMMIT", nullptr, nullptr, nullptr); }
        } done{index->db};
        std::vector<IndexedRecord> found;
        const std::string select =
            "SELECT comparison.name, record.recipe, record.identity, comparison.source, comparison.distorted "
            "FROM comparison JOIN record ON "
            "record.comparison = comparison.id LEFT JOIN folder_state ON folder_state.name = comparison.name "
            "WHERE coalesce(folder_state.open, 0) = 0";
        if (names.size() > 64) {
            // Bulk scan for large lookup batches (e.g. first lookup of a session).
            const std::set<std::string> wanted(names.begin(), names.end());
            Statement rows(index->db, select.c_str());
            while (!cancel.cancelled() && rows.step()) {
                if (std::string name = rows.text(0); wanted.contains(name)) {
                    found.push_back({std::move(name), rows.text(1), rows.text(2), rows.text(3), rows.text(4)});
                }
            }
        } else {
            Statement row(index->db, (select + " AND comparison.name = ?1").c_str());
            for (const std::string& name : names) {
                if (row.bind(1, name).step()) {
                    found.push_back({name, row.text(1), row.text(2), row.text(3), row.text(4)});
                }
                row.reset();
            }
        }
        return found;
    } catch (const std::exception& failed) {
        deleted_as_damaged(failed, base, index);  // corrupt DB deleted for next listing to rebuild
        return std::nullopt;
    }
}

std::optional<int> rebuild(const std::filesystem::path& base, const std::function<bool()>& stopped) {
    // Clear indexed rows (preserving open folder_state marks) then rescan via comparisons().
    if (std::unique_ptr<Index> index = index_of(base, false)) {
        try {
            Transaction transaction(index->db);
            exec(index->db, "DELETE FROM comparison;");
            transaction.commit();
        } catch (const std::exception& failed) {
            if (!deleted_as_damaged(failed, base, index)) {
                return std::nullopt;
            }
        }
    }
    const std::optional<std::vector<IndexedComparison>> all = comparisons(base, stopped);
    if (!all) {
        return std::nullopt;
    }
    return static_cast<int>(all->size());
}
}  // namespace saved_index

}  // namespace vml
