// Saved-results SQLite index reconciliation and public saved_index API.
#include "vml/saved_index.h"
#include "saved_index_db.h"

#include <algorithm>
#include <chrono>
#include <functional>
#include <memory>
#include <set>
#include <string>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "metric_cache_parts.h"
#include "vml/app_log.h"
#include "vml/platform/system.h"

namespace vml {

namespace {

using namespace saved_index_parts;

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
