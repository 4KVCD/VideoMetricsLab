// Process-wide cache of saved comparisons' identity.json and context.json metadata
// for rename/move/remux cache lookups (metric_cache_lookup.cpp). Private to vml_core.
#pragma once

#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "saved_identity.h"
#include "vml/cancel.h"

namespace vml::cache_parts {

struct CoverCheck;

// Metadata for one saved comparison folder.
struct RecordedComparison {
    std::filesystem::path folder;
    nlohmann::json recipe;
    SavedVideo reference, test;
    // Legacy entry saved before identity.json existed (before 2026-11-18):
    // holds only its recipe and saved source/distorted paths.
    bool named_by_paths = false;
    std::string saved_source, saved_distorted;
    // Folder mtime when last read (checked by as_read()).
    std::filesystem::file_time_type folder_time{};
    // Non-null when a recorded stream may be cover art; resolved lazily by checked_for_covers().
    std::shared_ptr<CoverCheck> cover_check;
};

// Shared once-only lazy cache for checked_for_covers().
struct CoverCheck {
    std::mutex mutex;
    std::shared_ptr<const RecordedComparison> checked;
};

// Cached directory entry: folder mtime and parsed comparison (null if invalid/unreadable).
struct ReadComparison {
    std::filesystem::file_time_type folder_time;
    std::shared_ptr<const RecordedComparison> recorded;
};

// Snapshot of all valid RecordedComparisons under a cache base.
using RecordedList = std::vector<std::shared_ptr<const RecordedComparison>>;

// Cached directory listing for one cache base directory.
struct Listing {
    // True once the root directory has been fully scanned; folder_time is its mtime then.
    bool listed = false;
    std::optional<std::filesystem::file_time_type> folder_time;
    // Per-folder cache and flat snapshot of valid entries.
    std::map<std::filesystem::path, ReadComparison> folders;
    std::shared_ptr<const RecordedList> list = std::make_shared<const RecordedList>();
    // Change-counter markers for folders modified by this process, and for full clears.
    std::map<std::filesystem::path, std::uint64_t> changed;
    std::uint64_t forgotten = 0;
};

// Returns `recorded` with suspected cover-art streams removed (cached lazily);
// returns null if its files can no longer be read.
std::shared_ptr<const RecordedComparison> checked_for_covers(const std::shared_ptr<const RecordedComparison>& recorded);

// Returns all recorded comparisons under `base` (partial if cancelled).
std::shared_ptr<const RecordedList> recorded_comparisons(const std::filesystem::path& base,
                                                         const CancelToken& cancel = CancelToken());

// Returns true if `recorded` still matches disk; otherwise marks it dirty for reload.
bool as_read(const RecordedComparison& recorded);

// Invalidates a single folder or an entire cache base after local writes or clears.
void recorded_changed(const std::filesystem::path& folder);
void recorded_forgotten(const std::filesystem::path& base);

}  // namespace vml::cache_parts
