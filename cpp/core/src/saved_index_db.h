// Internal SQLite handle, RAII statement/transaction wrappers, folder scanner,
// and stale-marker helpers shared by saved_index.cpp and saved_index_db.cpp.
// Private to vml_core.
#pragma once

#include <sqlite3.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "vml/saved_index.h"

namespace vml::saved_index_parts {

// folder_state tracks concurrent edits: `stamp` increments on every changing()/changed()
// so a concurrent scan won't overwrite newer writes; `open` counts in-flight writes
// (re-read on every listing until cleared or `since` is older than stale_mark, i.e. crash).
constexpr auto stale_mark = std::chrono::hours(24);

// Total busy-wait budget per listing/write operation across SQLite busy handler and open retries.
constexpr auto wait_budget = std::chrono::seconds(30);

// Shorter busy-wait budget for read-only lookups (records()): fall back to direct file reads quickly.
constexpr auto lookup_wait = std::chrono::seconds(2);

// Transaction batch size during initial indexing so progress persists on cancel and writers aren't starved.
constexpr std::size_t batch = 500;

constexpr const char* delete_comparison = "DELETE FROM comparison WHERE name = ?1";

// Stale-index marker files: created as an empty file when an index write fails so the
// next listing rescans all folders. Each listing renames it to a unique `.reading.<pid>-<rand>`
// marker so concurrent failures or listings don't clobber each other's markers.
constexpr std::string_view stale_name = "saved_results.stale";
constexpr std::string_view reading_prefix = "saved_results.stale.reading";  // matches legacy fixed name too

struct SqliteError : std::runtime_error {
    int code;
    SqliteError(sqlite3* db, int result)
        : std::runtime_error(db ? sqlite3_errmsg(db) : sqlite3_errstr(result)), code(result) {}
};

void check(sqlite3* db, int result);
void exec(sqlite3* db, const char* sql);

// RAII wrapper for a sqlite3_stmt.
class Statement {
public:
    Statement(sqlite3* db, const char* sql);
    ~Statement();
    Statement(const Statement&) = delete;
    Statement& operator=(const Statement&) = delete;

    Statement& bind(int index, const std::string& text);
    Statement& bind(int index, std::int64_t number);
    bool step();
    void run();
    void reset();
    std::string text(int column) const;
    std::int64_t number(int column) const;

private:
    sqlite3* db_;
    sqlite3_stmt* statement_ = nullptr;
};

// RAII IMMEDIATE write transaction (acquires write lock upfront to avoid deadlocks).
class Transaction {
public:
    explicit Transaction(sqlite3* db);
    ~Transaction();
    Transaction(const Transaction&) = delete;
    Transaction& operator=(const Transaction&) = delete;
    void commit();

private:
    sqlite3* db_;
    bool done_ = false;
};

std::int64_t us_of(std::chrono::system_clock::time_point time);
std::chrono::system_clock::time_point time_of(std::int64_t us);

// Folder contents scanned from disk for insertion into the index.
struct ReadFolder {
    IndexedComparison comparison;
    std::string recipe;
    std::string identity;
    // False if any file/stat failed transiently (e.g. antivirus/backup lock);
    // incomplete reads are not committed so the next listing retries them.
    bool complete = true;
};

std::optional<ReadFolder> read_folder(const std::filesystem::path& folder);

// Tracks cumulative busy-wait time across SQLite lock retries for one short-lived DB handle.
struct Waits {
    std::chrono::steady_clock::duration budget = wait_budget;
    std::chrono::steady_clock::duration waited{};
    bool wait(std::chrono::milliseconds pause);
};

struct Index {
    sqlite3* db = nullptr;
    Waits waits;
    Index() = default;
    Index(const Index&) = delete;
    Index& operator=(const Index&) = delete;
    ~Index() { sqlite3_close_v2(db); }
};

void remove_files(const std::filesystem::path& file);
std::filesystem::path stale_marker(const std::filesystem::path& base);
std::filesystem::path own_reading_marker(const std::filesystem::path& base);
std::vector<std::filesystem::path> reading_markers(const std::filesystem::path& base);
bool marked_stale(const std::filesystem::path& base);
void stale(const std::filesystem::path& base);

std::unique_ptr<Index> index_of(const std::filesystem::path& base, bool create,
                                std::chrono::steady_clock::duration budget = wait_budget);

// Prepare once per scan or update. Statement::run resets bindings between folders.
class FolderWriter {
public:
    explicit FolderWriter(sqlite3* db);
    void replace(const std::string& name, const std::optional<ReadFolder>& read);

private:
    sqlite3* db_;
    Statement remove_;
    Statement add_;
    Statement record_;
    Statement score_;
};

void warn(const std::exception& failed);
bool deleted_as_damaged(const std::exception& failed, const std::filesystem::path& base,
                        std::unique_ptr<Index>& index);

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

}  // namespace vml::saved_index_parts
