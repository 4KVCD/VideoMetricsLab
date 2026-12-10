#include "vml/saved_index.h"

#include <sqlite3.h>

#include <algorithm>
#include <chrono>
#include <fstream>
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

// The form of the index's tables (PRAGMA user_version): raised with every
// change to them. An index of an older form is made again from the folders:
// it holds nothing they do not. 2: each folder's changes counted
// (folder_state), not only marked. 3: a recipe kept for every context.json
// that is a JSON object, as the lookups read it, not only for those the
// app reads (record). 4: a comparison's saved time leaves identity.json out
// (dates_saved_comparison).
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

// What folder_state keeps of each folder that was changed: `stamp` counts
// every changing() and changed(), so that a listing which read the folder
// in between knows its reading is older and does not write it (the change's
// own changed() writes the newer one). `open` counts the changes begun and
// not yet told to the index (changing() without changed(): one going on, or
// cut short by a crash): the folder is read again at every listing until
// they are, or until `since` (when the last began) is a day old.
//
// A listing reads the folders outside the write lock (a first reading of a
// large cache on a network share takes minutes, and every save would wait
// for it); changed() reads its folder under it, so that of two changes of
// one folder the last told writes the newest reading.
constexpr auto stale_mark = std::chrono::hours(24);

// How long one use of the index (a listing, a change) waits in all for
// other processes' locks before giving up (the folders are then read, or
// the change left to the marker): a first reading of a large cache writes
// for a few seconds at a time. In all: SQLite's waits at each statement and
// the retries at opening (index_of) draw on it together; each its own 30 s
// made one listing under a held lock take 243 s.
constexpr auto wait_budget = std::chrono::seconds(30);

// The same for a lookup (records), which only reads: a writer's lock does
// not stop it, only a commit's or a stuck process's exclusive one, and the
// files can answer instead. Waiting the 30 s held up a row's saved scores
// that long (the second Fable pass on #285 item 3).
constexpr auto lookup_wait = std::chrono::seconds(2);

// How many comparisons a first reading writes in one transaction: what was
// read is kept should it be stopped, and other processes get their turn.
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

// A prepared statement, finalized when it goes.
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
    // Whether a row came.
    bool step() {
        const int result = sqlite3_step(statement_);
        check(db_, result);
        return result == SQLITE_ROW;
    }
    void run() {
        step();
        reset();
    }
    // Ready to run again, with new values bound.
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

// A transaction that writes (taking the write lock at once, so that two
// processes never both read and then both wait to write), rolled back
// unless committed.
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

// A comparison's folder as read for the index.
struct ReadFolder {
    IndexedComparison comparison;
    std::string recipe;
    std::string identity;
    // Every file of it read: where one there could not be (held open by
    // another program: an antivirus scan, a backup, OneDrive), what was read
    // is not written, and the folder is read again at the next listing.
    // Written, it stood for good: a comparison left out, a reference that
    // any file at its path passed for.
    bool complete = true;
};

// The comparison in `folder`; nothing where it has no context.json (not a
// comparison, or gone).
std::optional<ReadFolder> read_folder(const std::filesystem::path& folder) {
    std::error_code error;
    if (!std::filesystem::is_regular_file(folder / "context.json", error)) {
        if (error && error != std::errc::no_such_file_or_directory) {
            ReadFolder unread;
            unread.complete = false;  // not known whether it is there
            return unread;
        }
        return std::nullopt;
    }
    ReadFolder read;
    IndexedComparison& comparison = read.comparison;
    bool unread = false;
    comparison.name = platform::path_text(folder.filename());
    // As list_saved_comparisons and cache_summary read a folder: its files'
    // sizes and times from the directory's entries, its scores by name.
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
    unread = unread || error;  // its files not listed to the end
    const std::optional<nlohmann::json> json = cache_parts::read_json(folder / "context.json", unread);
    const std::optional<std::pair<ComparisonResult, std::string>> context =
        json ? saved_comparison(*json) : std::nullopt;
    comparison.readable = context.has_value();
    if (context) {
        comparison.label = context->second;
        comparison.source = platform::path_text(context->first.source);
        comparison.distorted = platform::path_text(context->first.distorted);
    }
    // As the lookups read it (metric_cache.cpp's read_comparison): from any
    // context.json that is a JSON object, whether or not the app reads it.
    if (json && json->is_object()) {
        read.recipe = json->value("recipe", nlohmann::json()).dump();
    }
    if (const std::optional<nlohmann::json> identity = cache_parts::read_json(folder / "identity.json", unread);
        identity && identity->is_object()) {
        comparison.source_identity = cache_parts::text_at(*identity, "source", "path");
        comparison.source_sampled = cache_parts::text_at(*identity, "source", "sampled");
        read.identity = identity->dump();
    }
    read.complete = !unread;
    return read;
}

// An index's database, open for one use: each listing and each change
// opens it and closes it after (0.2 ms on a RAM drive; 4 ms with a write on
// an SSD, the log written back on closing), so that no file of it stays
// open while nothing uses it (a cache folder deleted or moved, a test's
// folder).
// What one use of the index has waited for other processes' locks so far.
struct Waits {
    std::chrono::steady_clock::duration budget = wait_budget;
    std::chrono::steady_clock::duration waited{};
    // Waits `pause` if the budget allows: whether it did.
    bool wait(std::chrono::milliseconds pause) {
        if (waited + pause > budget) {
            return false;
        }
        const auto start = std::chrono::steady_clock::now();
        std::this_thread::sleep_for(pause);
        waited += std::chrono::steady_clock::now() - start;  // a sleep can last longer than asked
        return true;
    }
};

// SQLite's busy handler: as its own busy timeout waits (short steps first),
// within the use's budget.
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

// The marker beside the index that a change could not be written to it:
// the next listing that can use the index reads every folder (then removes
// it). An empty file, which can be made where the index's journal cannot
// (a disk all but full). While a listing reads them, it renames the marker
// to a reading marker of its own (`.reading.<process>-<random>`): a change
// that fails meanwhile makes a new marker, which a listing reading at the
// same time takes under its own name. With one shared name, each listing
// removed the other's, and one stopped half-way lost the failed change.
constexpr std::string_view stale_name = "saved_results.stale";
constexpr std::string_view reading_prefix = "saved_results.stale.reading";  // the fixed name of before too

std::filesystem::path stale_marker(const std::filesystem::path& base) {
    return base / platform::path_from_text(std::string(stale_name));
}

std::filesystem::path own_reading_marker(const std::filesystem::path& base) {
    std::random_device random;
    return base / platform::path_from_text(std::string(reading_prefix) + "." + std::to_string(platform::process_id()) +
                                           "-" + std::to_string(random()));
}

// The reading markers beside the index: of listings going on, or stopped
// before they read every folder.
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

// Whether a change the index could not take may not be read in yet: its
// marker, or a listing's reading marker, is there (or `base` can't be read).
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

// A change of the folders under `base` that the index could not take (it
// could not be opened or written: read-only, held open by another program,
// the disk full): left for the next listing, which reads every folder.
// Where there is no index, there is nothing to tell: its first listing reads
// every folder anyway.
void stale(const std::filesystem::path& base) {
    std::error_code error;
    if (!std::filesystem::exists(saved_index::file(base), error)) {
        return;
    }
    std::ofstream(stale_marker(base), std::ios::binary | std::ios::app);
    app_log::write(app_log::Level::warning, "vml.saved_index",
                   "A change could not be written to the saved results' index; the next listing reads every folder");
}

// Whether the database `path` is in write-ahead-log mode (its header's
// bytes 18 and 19 are 2): as an earlier build made it on a local drive.
bool in_wal_mode(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    char header[20] = {};
    return file.read(header, sizeof header) && (header[18] == 2 || header[19] == 2);
}

// Opens the index's database and makes its tables where it has none (or of
// another form). Throws SqliteError.
//
// A rollback journal, wherever the index is used from. A write-ahead log
// needs memory shared by every process that uses the database, which a
// network drive cannot give: the PC that holds a shared cache would use one
// and another PC reaching it over the network could not, and the journal's
// mode, switched at each open, failed opens and writes at once ("database
// is locked", "disk I/O error") and lost changes (the maintainer's check on
// #286). One an earlier build made with a write-ahead log is changed to a
// rollback journal on a local drive; over the network it is not used (the
// folders are read) until then.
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
        // Takes the database to itself for a moment: where another process
        // has it open, it stays as it is this time (still on this PC only).
        exec(db, "PRAGMA journal_mode=DELETE");
    }
    // Every commit on the disk before it returns: changing()'s mark must be
    // there before the change it marks, so that a power loss after the
    // change cannot lose the mark and leave the row out of date for good. A
    // save commits twice; deleting many, twice in all.
    exec(db, "PRAGMA synchronous=FULL");
    exec(db, "PRAGMA foreign_keys=ON");
    const auto form = [db] {
        Statement version(db, "PRAGMA user_version");
        return version.step() ? version.number(0) : 0;
    };
    const std::int64_t found = form();
    // A file this user may read but not write (another user's on a shared
    // folder): SQLite opens it read-only, and every change would be lost from
    // it while listings went on answering from it.
    if (sqlite3_db_readonly(db, "main") == 1) {
        throw std::runtime_error("the index file cannot be written");
    }
    if (found != index_form) {
        Transaction transaction(db);
        const std::int64_t now = form();  // another process may have made it meanwhile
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

// The index of `base` opened; with `create`, made where there is none.
// Nothing where it cannot be used (said in the log).
std::unique_ptr<Index> index_of(const std::filesystem::path& base, bool create,
                                std::chrono::steady_clock::duration budget = wait_budget) {
    std::error_code error;
    const std::filesystem::file_status status = std::filesystem::status(saved_index::file(base), error);
    if (!create && !std::filesystem::exists(status)) {
        return nullptr;
    }
    // Marked read-only (its attribute): not opened, which would wait for
    // SQLite's retries at each listing and each save.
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
            // Another process taking the database to itself as it is opened
            // (changing its journal: SQLite says so at once, without its busy
            // wait), tried again a few times; within the same budget, so a
            // lock held longer (where SQLite has waited already) is not
            // waited for again.
            if (failed.code == SQLITE_BUSY && ++busy <= 5 &&
                index->waits.wait(std::chrono::milliseconds(100 * busy))) {
                --attempt;
                continue;
            }
            // A damaged file: it holds nothing the folders do not, so it is
            // made again (once).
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

// A folder's row as `read` (none: gone, or no comparison). Its folder_state
// is left to the caller.
void write_folder(sqlite3* db, const std::string& name, const std::optional<ReadFolder>& read) {
    Statement remove(db, "DELETE FROM comparison WHERE name = ?1");
    remove.bind(1, name).run();
    if (!read) {
        return;
    }
    const IndexedComparison& comparison = read->comparison;
    Statement add(db,
                  "INSERT INTO comparison(name, readable, label, source, distorted, source_identity, source_sampled, "
                  "saved, bytes) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)");
    add.bind(1, name)
        .bind(2, std::int64_t{comparison.readable})
        .bind(3, comparison.label)
        .bind(4, comparison.source)
        .bind(5, comparison.distorted)
        .bind(6, comparison.source_identity)
        .bind(7, comparison.source_sampled)
        .bind(8, us_of(comparison.saved))
        .bind(9, static_cast<std::int64_t>(comparison.bytes))
        .run();
    // What its context.json and identity.json record of its recipe and
    // files, kept apart: a listing reads none of it.
    const std::int64_t id = sqlite3_last_insert_rowid(db);
    Statement record(db, "INSERT INTO record(comparison, recipe, identity) VALUES (?1, ?2, ?3)");
    record.bind(1, id).bind(2, read->recipe).bind(3, read->identity).run();
    Statement score(db, "INSERT INTO score(comparison, file, key, saved, bytes) VALUES (?1, ?2, ?3, ?4, ?5)");
    for (const IndexedComparison::Score& file : comparison.scores) {
        score.bind(1, id)
            .bind(2, file.file)
            .bind(3, file.key)
            .bind(4, us_of(file.saved))
            .bind(5, static_cast<std::int64_t>(file.bytes))
            .run();
    }
}

// The folders with a change begun and not yet told to the index (open).
struct OpenMarks {
    std::unordered_set<std::string> all;
    std::vector<std::string> stale;  // begun a day ago or more (a crash's), or not read whole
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

// The names of the comparisons' folders under `root`. Nothing where it could
// not be listed to the end.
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
        if (!name.starts_with('.')) {  // .deleted, .replaced: what a delete or a save moved aside
            folders.insert(std::move(name));
        }
    }
    if (error) {
        return std::nullopt;
    }
    return folders;
}

// The names of the comparisons the index has a row of.
std::set<std::string> indexed_names(sqlite3* db) {
    std::set<std::string> indexed;
    Statement rows(db, "SELECT name FROM comparison");
    while (rows.step()) {
        indexed.insert(rows.text(0));
    }
    return indexed;
}

// The folders to drop from the index: those with a row and no folder now.
std::vector<std::string> gone_folders(const std::set<std::string>& indexed, const std::set<std::string>& folders,
                                      const std::vector<std::string>& stale_marks) {
    std::vector<std::string> gone;
    for (const std::string& name : indexed) {
        if (!folders.contains(name)) {
            gone.push_back(name);
        }
    }
    // And a folder marked by no change still going on (a crash's mark, or
    // one not read whole), removed by hand and not indexed: its mark, which
    // nothing else would drop.
    for (const std::string& name : stale_marks) {
        if (!folders.contains(name) && !indexed.contains(name)) {
            gone.push_back(name);
        }
    }
    return gone;
}

// A change the index could not take (stale): every folder read. The marker
// is taken for this reading under its own name; it and the reading markers
// there now (other listings', which it reads every folder after) are removed
// by finished(), once it has read them all. Nothing is removed when it goes
// without (a listing stopped, or an error): its markers stay, for the next
// listing to read every folder for.
class StaleReading {
public:
    explicit StaleReading(const std::filesystem::path& base) : noted_(reading_markers(base)) {
        std::error_code marked;
        if (std::filesystem::exists(stale_marker(base), marked)) {
            own_ = own_reading_marker(base);
            std::filesystem::rename(stale_marker(base), own_, marked);
            if (marked) {
                own_.clear();  // left as it is: the next listing takes it
            }
        }
        // Asked again where it was not taken: a marker left as it is, or
        // made since it was looked for, is read for now too.
        everything_ = !own_.empty() || !noted_.empty() || std::filesystem::exists(stale_marker(base), marked);
    }
    StaleReading(const StaleReading&) = delete;
    StaleReading& operator=(const StaleReading&) = delete;

    // Whether every folder is read.
    bool everything() const { return everything_; }

    // Every folder read: the markers it read them for removed.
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
    std::vector<std::filesystem::path> noted_;  // the reading markers there before
    std::filesystem::path own_;                 // the marker taken for this reading, if any
    bool everything_ = false;
};

// Drops from the index the folders `gone`: only where no change of it is
// going on and it is still gone, under the write lock (a change marks the
// folder there before it makes it again).
void drop_gone(sqlite3* db, const std::filesystem::path& root, const std::vector<std::string>& gone,
               std::int64_t stale_before) {
    if (gone.empty()) {
        return;
    }
    Transaction transaction(db);
    // A change going on: marked, and begun less than a day ago. A mark
    // older (a crash's) or not read whole does not keep a folder gone
    // by hand: its comparison stayed listed for good.
    Statement changing(db, "SELECT 1 FROM folder_state WHERE name = ?1 AND open > 0 AND since >= ?2");
    Statement forget(db, "DELETE FROM folder_state WHERE name = ?1");
    for (const std::string& name : gone) {
        const bool going_on = changing.bind(1, name).bind(2, stale_before).step();
        changing.reset();
        std::error_code unknown;
        // A change of it going on, or saved again meanwhile (its own
        // changed() writes it), or not known (a share dropping out).
        if (going_on || std::filesystem::exists(root / platform::path_from_text(name), unknown) || unknown) {
            continue;
        }
        write_folder(db, name, std::nullopt);
        forget.bind(1, name).run();
    }
    transaction.commit();
}

// The folders a listing reads, written to the index a batch at a time: what
// was read is kept should the listing be stopped, and other processes get
// their turn.
//
// Each folder read has its stamp (folder_state) taken just before it is
// read: its row is written only where the stamp is the same when it is
// written, so that a change made meanwhile, which writes its own, is never
// overwritten by this older reading.
class FolderReads {
public:
    // `count`: how many folders it will read.
    FolderReads(sqlite3* db, const std::filesystem::path& root, const std::set<std::string>& indexed,
                const OpenMarks& marks, std::int64_t stale_before, std::size_t count)
        : db_(db),
          root_(root),
          indexed_(indexed),
          marks_(marks),
          stale_before_(stale_before),
          many_(count > batch),
          current_(db, "SELECT stamp FROM folder_state WHERE name = ?1"),
          // A crash's mark (begun a day ago or more), read now as it was
          // left: settled, unless a change of it has begun since (`since`
          // newer).
          settle_(db, "UPDATE folder_state SET open = 0 WHERE name = ?1 AND open > 0 AND since < ?2"),
          // A folder not read whole, marked as changed() marks one (`since` 0).
          unread_(db,
                  "INSERT INTO folder_state(name, stamp, open, since) VALUES (?1, 1, 1, 0) ON CONFLICT(name) "
                  "DO UPDATE SET stamp = stamp + 1, open = max(open, 1), "
                  "since = CASE WHEN open > 0 THEN since ELSE 0 END") {
        // Many to read (a first reading, every folder for the marker): the
        // stamps all taken at once, before any of them is read (one each
        // took 10% longer at 20,000).
        if (many_) {
            stamps_.reserve(count);
            Statement rows(db, "SELECT name, stamp FROM folder_state");
            while (rows.step()) {
                stamps_.emplace(rows.text(0), rows.number(1));
            }
        }
    }
    FolderReads(const FolderReads&) = delete;
    FolderReads& operator=(const FolderReads&) = delete;

    // Reads the folder `name`; a batch full is written.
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

    // Writes what was read and is not written yet.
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
        std::string name;
        std::int64_t stamp;  // before it was read
        std::optional<ReadFolder> folder;
    };

    std::int64_t stamp_now(const std::string& name) {
        const std::int64_t stamp = current_.bind(1, name).step() ? current_.number(0) : 0;
        current_.reset();
        return stamp;
    }

    // Writes one folder's reading, inside flush()'s transaction.
    void write(const std::string& name, std::int64_t stamp, const std::optional<ReadFolder>& folder) {
        if (stamp_now(name) != stamp) {
            return;  // changed since it was read: that change writes it
        }
        // Deleted since it was read: where it had a row, its stamp has
        // changed (the row forgotten); where it had none, only the
        // folder can tell.
        std::error_code unknown;
        if (folder && stamp == 0 && !std::filesystem::exists(root_ / platform::path_from_text(name), unknown) &&
            !unknown) {
            return;
        }
        const bool marked = marks_.all.contains(name);
        if (folder && (!folder->complete || unknown)) {
            // Not all of it read: its row (if any) as it was, read again
            // next time. A row nothing marks (every folder read for a
            // change the index could not take, whose marker then goes)
            // is marked, or it would stand for good.
            if (indexed_.contains(name) && !marked) {
                unread_.bind(1, name).run();
            }
            return;
        }
        write_folder(db_, name, folder);
        if (marked) {
            settle_.bind(1, name).bind(2, stale_before_).run();
        }
    }

    sqlite3* db_;
    std::filesystem::path root_;
    const std::set<std::string>& indexed_;
    const OpenMarks& marks_;
    std::int64_t stale_before_;
    bool many_;  // its stamps taken at once (stamps_)
    Statement current_;
    Statement settle_;
    Statement unread_;
    std::unordered_map<std::string, std::int64_t> stamps_;
    std::vector<Read> read_;  // read, not written yet
};

// Brings the index in line with the folders under `base`: reads each
// comparison new or with a change not yet told, and drops those gone. One
// listing of the folder of comparisons, of their names only: what changed inside a
// comparison's folder, this app and vml-cli write to the index as they
// change it (saved_index::changed). A folder's time cannot tell: on NTFS,
// a folder's listing gives its subfolders' times as they were when the
// subfolders were made, and asking each subfolder its own took 210 ms for
// 20,000. Whether it got to the end (not stopped).
//
// A folder gone is dropped only where no change of it is going on and it is
// still gone (drop_gone); a folder read is written only where no change of
// it was made meanwhile (FolderReads). Only the folders with a change going
// on are loaded whole: every saved comparison keeps a row, and loading
// 20,000 made each warm listing 11-16 ms slower.
bool bring_up_to_date(Index& index, const std::filesystem::path& base, const std::function<bool()>& stopped) {
    sqlite3* db = index.db;
    const std::filesystem::path root = base / cache_parts::format_folder;
    const std::int64_t stale_before = us_of(std::chrono::system_clock::now() - stale_mark);
    const OpenMarks marks = read_open_marks(db, stale_before);
    const std::optional<std::set<std::string>> folders = list_folder_names(root);
    if (!folders) {
        // v2 not opened (access denied, a share dropping out) or its listing
        // cut short: the index as it is. Taking every folder not listed for
        // deleted dropped them all, to be read again at the next listing
        // (callers find out first whether there is a v2 at all).
        return true;
    }
    const std::set<std::string> indexed = indexed_names(db);
    const std::vector<std::string> gone = gone_folders(indexed, *folders, marks.stale);
    const StaleReading stale_reading(base);
    std::vector<std::string> to_read;
    for (const std::string& name : *folders) {
        if (stale_reading.everything() || !indexed.contains(name) || marks.all.contains(name)) {
            to_read.push_back(name);
        }
    }
    drop_gone(db, root, gone, stale_before);
    FolderReads reads(db, root, indexed, marks, stale_before, to_read.size());
    for (const std::string& name : to_read) {
        if (stopped && stopped()) {
            reads.flush();
            return false;  // the markers left for the next listing
        }
        reads.read(name);
    }
    reads.flush();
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

// What to do with `failed`, thrown while `index` of `base` was used: where
// SQLite found the file damaged (SQLITE_CORRUPT, SQLITE_NOTADB), from any
// statement, the file is deleted, to be made again from the folders (it
// holds nothing they do not), and this says so: opening reads little more
// than the header, so a damaged table was found only here, and every
// listing read the folders from then on. Otherwise it is logged.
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
    index.reset();  // closed first: an open file is not deleted
    remove_files(saved_index::file(base));
    return true;
}

// Tells the index of the comparison folders `folders` (all under one base)
// of a change of them: `work` (given the Index) writes it. Where there is no
// index, or one that cannot be used or written, the change is left for the
// next listing (stale); a damaged one is deleted, to be made again by it.
template <typename Work>
void change_index(const std::vector<std::filesystem::path>& folders, Work work) {
    if (folders.empty()) {
        return;
    }
    const std::filesystem::path base = folders.front().parent_path().parent_path();
    std::unique_ptr<Index> index = index_of(base, false);
    if (!index) {
        stale(base);  // none yet (nothing to do: the first listing reads every folder), or not usable
        return;
    }
    try {
        work(*index);
    } catch (const std::exception& failed) {
        if (!deleted_as_damaged(failed, base, index)) {  // deleted: the next listing reads every folder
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
        // There but not reached (a junction or link whose target is away: an
        // unplugged drive), or not known: nothing listed now, the index kept,
        // as for a listing cut short. Emptied, it read every folder again
        // once they were back.
        std::error_code unknown;
        const std::filesystem::file_status link =
            std::filesystem::symlink_status(base / cache_parts::format_folder, unknown);
        if (error || unknown || std::filesystem::exists(link)) {
            return std::vector<IndexedComparison>{};
        }
        // Nothing saved (or all of it deleted): an index there is emptied,
        // none is made.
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
    // A damaged one found as it is read is made again, once.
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
        // Read under the write lock (folder_state above): another change of
        // the same folder, told before or after, then never leaves an older
        // reading in its place.
        Transaction transaction(index.db);
        Statement told(index.db,
                       "INSERT INTO folder_state(name, stamp, open, since) VALUES (?1, 1, 0, 0) ON CONFLICT(name) "
                       "DO UPDATE SET stamp = stamp + 1, open = max(open - 1, 0)");
        // Not all read (a file held open by another program): the row as it
        // was, and the folder left marked, to be read by the next listing
        // (`since` 0: settled as soon as it is read whole, unless another
        // change of it is still going on, whose own changed() reads it).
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
            write_folder(index.db, name, read);
            told.bind(1, name).run();
            // Gone (a Delete): nothing more of it is kept, unless another
            // change of it is still going on. A listing that read it before
            // does not write its reading back: the folder is gone when it
            // writes (bring_up_to_date).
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
    // A change the index could not take (its marker): any row may be older
    // than its folder until a listing has read every folder again.
    if (marked_stale(base)) {
        return std::nullopt;
    }
    std::unique_ptr<Index> index = index_of(base, false, lookup_wait);
    if (!index) {
        return std::nullopt;
    }
    try {
        // Read only, the index as it is: what the app and vml-cli change
        // they tell it as they change it (changed()), and a folder it does
        // not have yet (made by another program) the caller reads from its
        // files. Bringing it in line first (a listing's work) made a lookup
        // wait behind another process's write. Only rows that stand for
        // their folder now: not those of a folder with a change begun and
        // not yet told (a save going on, one cut short, a file that could
        // not be read), which the caller reads from the files, as the walk
        // does. One read transaction: the rows and the marks seen as of one
        // moment.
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
            // Many (a session's first lookup): one pass over them all.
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
        deleted_as_damaged(failed, base, index);  // made again by the next listing
        return std::nullopt;
    }
}

std::optional<int> rebuild(const std::filesystem::path& base, const std::function<bool()>& stopped) {
    // The rows emptied, the marks of changes not yet told kept; a damaged
    // file deleted, and made again by the listing.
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
