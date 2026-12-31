// SQLite connection, schema migration, RAII wrappers, folder scanner, and
// stale-marker utilities for saved_index (saved_index_db.h).
#include "saved_index_db.h"

#include <algorithm>
#include <fstream>
#include <iterator>
#include <random>
#include <system_error>
#include <thread>
#include <utility>

#include "metric_cache_parts.h"
#include "saved_context.h"
#include "saved_identity.h"
#include "vml/app_log.h"
#include "vml/metric_cache.h"
#include "vml/platform/system.h"

namespace vml::saved_index_parts {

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

// SQLite busy callback using stepped backoff within `Waits::budget`.
int wait_for_lock(void* waits, int count) {
    static constexpr int steps_ms[] = {1, 2, 5, 10, 15, 20, 25, 25, 25, 50, 50, 100};
    const int step = count < static_cast<int>(std::size(steps_ms)) ? steps_ms[count] : 100;
    return static_cast<Waits*>(waits)->wait(std::chrono::milliseconds(step)) ? 1 : 0;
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

}  // namespace

void check(sqlite3* db, int result) {
    if (result != SQLITE_OK && result != SQLITE_ROW && result != SQLITE_DONE) {
        throw SqliteError(db, result);
    }
}

void exec(sqlite3* db, const char* sql) { check(db, sqlite3_exec(db, sql, nullptr, nullptr, nullptr)); }

// ------------------------------------------------------------ Statement

Statement::Statement(sqlite3* db, const char* sql) : db_(db) {
    check(db, sqlite3_prepare_v2(db, sql, -1, &statement_, nullptr));
}

Statement::~Statement() { sqlite3_finalize(statement_); }

Statement& Statement::bind(int index, const std::string& text) {
    check(db_, sqlite3_bind_text(statement_, index, text.data(), static_cast<int>(text.size()), SQLITE_TRANSIENT));
    return *this;
}

Statement& Statement::bind(int index, std::int64_t number) {
    check(db_, sqlite3_bind_int64(statement_, index, number));
    return *this;
}

bool Statement::step() {
    const int result = sqlite3_step(statement_);
    check(db_, result);
    return result == SQLITE_ROW;
}

void Statement::run() {
    step();
    reset();
}

void Statement::reset() {
    sqlite3_reset(statement_);
    sqlite3_clear_bindings(statement_);
}

std::string Statement::text(int column) const {
    const auto* bytes = reinterpret_cast<const char*>(sqlite3_column_text(statement_, column));
    return bytes ? std::string(bytes, static_cast<std::size_t>(sqlite3_column_bytes(statement_, column)))
                 : std::string();
}

std::int64_t Statement::number(int column) const { return sqlite3_column_int64(statement_, column); }

// ------------------------------------------------------------ Transaction

Transaction::Transaction(sqlite3* db) : db_(db) { exec(db, "BEGIN IMMEDIATE"); }

Transaction::~Transaction() {
    if (!done_) {
        sqlite3_exec(db_, "ROLLBACK", nullptr, nullptr, nullptr);
    }
}

void Transaction::commit() {
    exec(db_, "COMMIT");
    done_ = true;
}

// ------------------------------------------------------------ Time & disk scan

std::int64_t us_of(std::chrono::system_clock::time_point time) {
    return std::chrono::duration_cast<std::chrono::microseconds>(time.time_since_epoch()).count();
}

std::chrono::system_clock::time_point time_of(std::int64_t us) {
    return std::chrono::system_clock::time_point(
        std::chrono::duration_cast<std::chrono::system_clock::duration>(std::chrono::microseconds(us)));
}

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

// ------------------------------------------------------------ Waits & markers

bool Waits::wait(std::chrono::milliseconds pause) {
    if (waited + pause > budget) {
        return false;
    }
    const auto start = std::chrono::steady_clock::now();
    std::this_thread::sleep_for(pause);
    waited += std::chrono::steady_clock::now() - start;  // measure actual sleep duration
    return true;
}

void remove_files(const std::filesystem::path& file) {
    for (const char* end : {"", "-wal", "-shm", "-journal"}) {
        std::error_code ignored;
        std::filesystem::remove(platform::path_from_text(platform::path_text(file) + end), ignored);
    }
}

std::filesystem::path stale_marker(const std::filesystem::path& base) {
    return base / platform::path_from_text(std::string(stale_name));
}

std::filesystem::path own_reading_marker(const std::filesystem::path& base) {
    std::random_device random;
    return base / platform::path_from_text(std::string(reading_prefix) + "." + std::to_string(platform::process_id()) +
                                           "-" + std::to_string(random()));
}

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

void stale(const std::filesystem::path& base) {
    std::error_code error;
    if (!std::filesystem::exists(saved_index::file(base), error)) {
        return;
    }
    std::ofstream(stale_marker(base), std::ios::binary | std::ios::app);
    app_log::write(app_log::Level::warning, "vml.saved_index",
                   "A change could not be written to the saved results' index; the next listing reads every folder");
}

// ------------------------------------------------------------ Opening & writing

std::unique_ptr<Index> index_of(const std::filesystem::path& base, bool create,
                                std::chrono::steady_clock::duration budget) {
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

FolderWriter::FolderWriter(sqlite3* db)
    : db_(db),
      remove_(db_, delete_comparison),
      add_(db_, "INSERT INTO comparison(name, readable, label, source, distorted, source_identity, "
                "source_sampled, saved, bytes) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)"),
      record_(db_, "INSERT INTO record(comparison, recipe, identity) VALUES (?1, ?2, ?3)"),
      score_(db_, "INSERT INTO score(comparison, file, key, saved, bytes) VALUES (?1, ?2, ?3, ?4, ?5)") {}

void FolderWriter::replace(const std::string& name, const std::optional<ReadFolder>& read) {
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

void warn(const std::exception& failed) {
    app_log::write(app_log::Level::warning, "vml.saved_index",
                   std::string("The saved results' index could not be read or written: ") + failed.what());
}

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

}  // namespace vml::saved_index_parts
