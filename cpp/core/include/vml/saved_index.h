// SQLite index for saved results (<base>/saved_results.sqlite). Caches
// comparison metadata, score file listings, and identity/recipe JSON so listing
// Saved Results and looking up moved/renamed files (recipe_directory) avoid
// scanning thousands of folders on every visit.
//
// The comparison folders remain the source of truth; the index can be rebuilt
// from them at any time. Each listing reconciles folder names against disk to
// catch external additions/deletions, while in-app edits bracket updates with
// changing()/changed() so crashes leave affected folders marked for re-reading.
// Uses a rollback journal (not WAL) so multiple processes can share it safely
// over network drives.
#pragma once

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "vml/cancel.h"

namespace vml {

// Comparison metadata stored in the SQLite index.
struct IndexedComparison {
    std::string name;      // folder name under <base>/v2
    bool readable = true;  // true if context.json is readable by this version
    std::string label;
    std::string source;     // reference path from context.json
    std::string distorted;  // test video path from context.json
    // Reference file_identity and sampled hash from identity.json (empty if absent).
    std::string source_identity;
    std::string source_sampled;
    std::chrono::system_clock::time_point saved;  // newest file timestamp
    std::uintmax_t bytes = 0;                     // total size of files in folder
    struct Score {
        std::string file;  // filename within the folder
        std::string key;
        std::chrono::system_clock::time_point saved;
        std::uintmax_t bytes = 0;
    };
    std::vector<Score> scores;  // .npz score files (unordered)
};

// Cached recipe and identity JSON for a comparison, used by recipe_directory()
// to match moved, renamed, or remuxed files without reading every folder.
struct IndexedRecord {
    std::string name;      // folder name under <base>/v2
    std::string recipe;    // JSON text of context.json's "recipe"
    std::string identity;  // full JSON text of identity.json
    // Source and test paths from context.json (empty if unreadable).
    std::string source, distorted;
};

namespace saved_index {

// Returns the SQLite index path for saved results under `base`.
std::filesystem::path file(const std::filesystem::path& base);

// Lists all comparisons under `<base>/v2` (newest first) from the index after
// reconciling with folder names on disk (populating the index on first run).
// Returns nullopt if the index cannot be opened/written (callers fall back to
// scanning folders) or if `stopped` cancels an initial build early (progress
// so far is kept for the next call).
std::optional<std::vector<IndexedComparison>> comparisons(const std::filesystem::path& base,
                                                          const std::function<bool()>& stopped = {});

// Marks `folder` (<base>/v2/<name>) as being modified until changed() is called,
// so concurrent listings skip stale writes and crash recovery re-reads it.
// Bracket every folder mutation with changing() and changed() (or use Change).
void changing(const std::filesystem::path& folder);
// Batch version of changing() for multiple folders in a single transaction.
void changing(const std::vector<std::filesystem::path>& folders);

// Re-reads `folder` into the index (or removes it if deleted) under the write
// lock, clearing the changing marker.
void changed(const std::filesystem::path& folder);
// Batch version of changed() in a single transaction (avoids per-folder commit overhead).
void changed(const std::vector<std::filesystem::path>& folders);

// RAII guard calling changing() on construction and changed() on destruction,
// ensuring folders are re-indexed even if an exception aborts the mutation.
class Change {
public:
    explicit Change(std::filesystem::path folder) : Change(std::vector<std::filesystem::path>{std::move(folder)}) {}
    explicit Change(std::vector<std::filesystem::path> folders) : folders_(std::move(folders)) { changing(folders_); }
    ~Change() {
        try {
            changed(folders_);  // index errors are handled internally via stale marker
        } catch (...) {         // never throw from destructor (e.g. bad_alloc)
        }
    }
    Change(const Change&) = delete;
    Change& operator=(const Change&) = delete;

private:
    std::vector<std::filesystem::path> folders_;
};

// Read-only lookup of cached recipe/identity records for `names` under `base`
// (waits at most 2 s for another process's lock). Omits folders currently marked
// as changing. Returns nullopt if no index exists yet, it is unusable, or it has
// pending unapplied changes (callers fall back to reading disk). Returns partial
// results if `cancel` triggers.
std::optional<std::vector<IndexedRecord>> records(const std::filesystem::path& base,
                                                  const std::vector<std::string>& names, const CancelToken& cancel);

// Rebuilds the index from scratch by scanning every folder under `base`
// (Settings > Rebuild). Returns the number of indexed comparisons, or nullopt
// if the index is unusable or `stopped` cancelled the rebuild.
std::optional<int> rebuild(const std::filesystem::path& base, const std::function<bool()>& stopped = {});

}  // namespace saved_index

}  // namespace vml
