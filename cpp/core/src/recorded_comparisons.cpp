#include "recorded_comparisons.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "known_files.h"
#include "metric_cache_parts.h"
#include "saved_context.h"
#include "saved_identity.h"
#include "vml/cancel.h"
#include "vml/metric_cache.h"
#include "vml/platform/paths.h"
#include "vml/saved_index.h"

namespace vml {

namespace cache_parts {

// Marks `folder` dirty in the process-wide listing so the next lookup reloads or
// drops it regardless of filesystem timestamp granularity.
void recorded_changed(const std::filesystem::path& folder) {
    KnownFiles& known = known_files();
    const std::lock_guard lock(known.mutex);
    ++known.changes;
    for (auto& [base, listing] : known.recorded) {
        // Also mark any in-progress listing so it reloads this folder afterward.
        listing.changed[base / format_folder / folder.filename()] = known.changes;
    }
}

// Marks `base` as cleared (e.g. Settings -> Clear) so the next lookup rescans it.
void recorded_forgotten(const std::filesystem::path& base) {
    KnownFiles& known = known_files();
    const std::lock_guard lock(known.mutex);
    ++known.changes;
    if (const auto found = known.recorded.find(base); found != known.recorded.end()) {
        found->second.forgotten = known.changes;
    }
}

namespace {

// Builds a ReadComparison from a folder's recipe and optional SavedIdentity.
// Pre-identity.json entries only record recipe + saved paths (folder_named_by_saved_paths).
// Returns an empty ReadComparison if `recipe` is missing or null.
ReadComparison recorded_as(const std::filesystem::path& folder, std::filesystem::file_time_type folder_time,
                           const std::optional<SavedIdentity>& identity, const std::optional<nlohmann::json>& recipe,
                           const std::string& saved_source, const std::string& saved_distorted) {
    ReadComparison read{folder_time, nullptr};
    if (!recipe || recipe->is_null()) {
        return read;
    }
    if (!identity) {
        if (!saved_source.empty() && !saved_distorted.empty()) {
            // Assign field by field to satisfy Clang's -Wmissing-field-initializers on macOS.
            RecordedComparison recorded;
            recorded.folder = folder;
            recorded.recipe = *recipe;
            recorded.named_by_paths = true;
            recorded.saved_source = saved_source;
            recorded.saved_distorted = saved_distorted;
            recorded.folder_time = folder_time;
            read.recorded = std::make_shared<const RecordedComparison>(std::move(recorded));
        }
        return read;
    }
    RecordedComparison recorded;
    recorded.folder = folder;
    recorded.recipe = *recipe;
    recorded.reference = identity->video(VideoSide::reference);
    recorded.test = identity->video(VideoSide::test);
    recorded.folder_time = folder_time;
    if (identity->stream_in_doubt()) {
        recorded.cover_check = std::make_shared<CoverCheck>();
    }
    read.recorded = std::make_shared<const RecordedComparison>(std::move(recorded));
    return read;
}

}  // namespace

// Lazily strips suspected cover-art streams from `recorded` once (retried if a file
// was temporarily unreadable), avoiding disk reads for thousands of indexed entries
// that are never matched.
std::shared_ptr<const RecordedComparison> checked_for_covers(
    const std::shared_ptr<const RecordedComparison>& recorded) {
    const std::shared_ptr<CoverCheck>& check = recorded->cover_check;
    if (!check) {
        return recorded;
    }
    const std::lock_guard lock(check->mutex);
    if (check->checked) {
        return check->checked;
    }
    bool unread = false;
    const std::optional<SavedIdentity> identity = SavedIdentity::read_without_covers(recorded->folder, unread);
    std::shared_ptr<const RecordedComparison> checked =
        recorded_as(recorded->folder, recorded->folder_time, identity, recorded->recipe, {}, {}).recorded;
    if (!unread) {
        check->checked = checked;
    }
    return checked;
}

namespace {

// Reads context.json and identity.json directly from disk for one comparison folder.
ReadComparison read_comparison(const std::filesystem::path& folder, std::filesystem::file_time_type folder_time) {
    const std::optional<nlohmann::json> context = read_json(folder / "context.json");
    const std::optional<SavedIdentity> identity = SavedIdentity::read_file(folder);
    // Only parse saved paths from context.json when identity.json genuinely doesn't exist
    // (skip if identity.json exists but was temporarily unreadable/locked).
    std::string saved_source, saved_distorted;
    std::error_code error;
    if (!identity && context && context->is_object() &&
        !std::filesystem::exists(folder / "identity.json", error) && !error) {
        if (const auto saved = comparison_of(*context)) {
            saved_source = platform::path_text(saved->first.source);
            saved_distorted = platform::path_text(saved->first.distorted);
        }
    }
    return recorded_as(folder, folder_time, identity,
                       context && context->is_object()
                           ? std::optional(context->value("recipe", nlohmann::json()))
                           : std::nullopt,
                       saved_source, saved_distorted);
}

// Reconstructs a ReadComparison from a saved_index record without reading folder files.
ReadComparison indexed_comparison(const std::filesystem::path& folder, std::filesystem::file_time_type folder_time,
                                  const IndexedRecord& record) {
    nlohmann::json recipe = nlohmann::json::parse(record.recipe, nullptr, false);
    return recorded_as(folder, folder_time, SavedIdentity::from_text(record.identity),
                       recipe.is_discarded() ? std::nullopt : std::optional(std::move(recipe)), record.source,
                       record.distorted);
}

}  // namespace

// Returns all recorded comparisons under `base` (with identity.json, or legacy
// recipe + saved paths), cached for the process lifetime (issue #136).
//
// Populates entries from saved_index::records() where available (20k folders: ~2.7 s
// cold / 0.55 s warm vs 3-6 min cold / 6 s warm reading individual JSON files), falling
// back to disk reads for unindexed or locally modified folders. Rescans automatically
// when the root directory mtime changes (external writes) or after recorded_forgotten().
// Returns partial results if cancelled; the next lookup completes the scan.
std::shared_ptr<const RecordedList> recorded_comparisons(const std::filesystem::path& base,
                                                         const CancelToken& cancel) {
    KnownFiles& known = known_files();
    const std::lock_guard one_listing(known.listing);  // serialize scans so peers reuse the result
    const std::filesystem::path root = base / format_folder;
    std::optional<std::filesystem::file_time_type> folder_time;
    std::error_code error;
    if (const auto time = std::filesystem::last_write_time(root, error); !error) {
        folder_time = time;
    }
    Listing* listing = nullptr;
    std::uint64_t changes = 0;
    bool whole = false;
    std::set<std::filesystem::path> changed;
    {
        const std::lock_guard lock(known.mutex);
        listing = &known.recorded[base];
        changes = known.changes;
        whole = !listing->listed || listing->forgotten != 0 || listing->folder_time != folder_time;
        if (!whole && listing->changed.empty()) {
            return listing->list;
        }
        for (const auto& [folder, number] : listing->changed) {
            changed.insert(folder);
        }
    }
    // Scan disk outside known.mutex (known.listing already serializes directory scans).
    std::map<std::filesystem::path, ReadComparison> now;
    bool listed_whole = false;  // true only if full directory traversal completed without error/cancel
    std::vector<std::pair<std::filesystem::path, std::optional<ReadComparison>>> updates;
    if (whole) {
        std::vector<std::pair<std::filesystem::path, std::filesystem::file_time_type>> to_read;
        std::filesystem::directory_iterator folder(root, error);
        for (; !error && !cancel.cancelled() && folder != std::filesystem::directory_iterator();
             folder.increment(error)) {
            std::error_code unread;
            const std::filesystem::file_time_type time = folder->last_write_time(unread);
            if (unread || !folder->is_directory(unread)) {
                continue;
            }
            if (const auto known_read = listing->folders.find(folder->path());
                known_read != listing->folders.end() && known_read->second.folder_time == time &&
                !changed.contains(folder->path())) {
                now.insert(*known_read);
                continue;
            }
            to_read.emplace_back(folder->path(), time);
        }
        // Batch-read from saved_index when available; folders modified by this process
        // are read directly from disk since the index may not reflect them yet.
        std::vector<std::string> names;
        for (const auto& [path, time] : to_read) {
            if (!changed.contains(path)) {
                names.push_back(platform::path_text(path.filename()));
            }
        }
        std::map<std::string, IndexedRecord> indexed;
        if (!names.empty()) {
            if (std::optional<std::vector<IndexedRecord>> records = saved_index::records(base, names, cancel)) {
                for (IndexedRecord& record : *records) {
                    std::string name = record.name;
                    indexed.emplace(std::move(name), std::move(record));
                }
            }
        }
        for (const auto& [path, time] : to_read) {
            if (cancel.cancelled()) {
                break;
            }
            const auto found =
                changed.contains(path) ? indexed.end() : indexed.find(platform::path_text(path.filename()));
            now.emplace(path, found != indexed.end() ? indexed_comparison(path, time, found->second)
                                                     : read_comparison(path, time));
        }
        listed_whole = !error && !cancel.cancelled();
    } else {
        for (const std::filesystem::path& folder : changed) {
            std::error_code unread;
            const std::filesystem::file_time_type time = std::filesystem::last_write_time(folder, unread);
            if (unread || !std::filesystem::is_directory(folder, unread)) {
                updates.emplace_back(folder, std::nullopt);  // folder was deleted
            } else {
                updates.emplace_back(folder, read_comparison(folder, time));
            }
        }
    }
    const std::lock_guard lock(known.mutex);
    if (whole) {
        listing->folders = std::move(now);
        // Do not mark the cache valid if the scan failed or was cancelled partway through.
        listing->listed = listed_whole;
        listing->folder_time = folder_time;
        if (listing->forgotten <= changes) {
            listing->forgotten = 0;  // keep nonzero if cleared again during this scan
        }
    } else {
        for (auto& [folder, read] : updates) {
            if (read) {
                listing->folders[folder] = std::move(*read);
            } else {
                listing->folders.erase(folder);
            }
        }
    }
    // Retain dirty markers for folders modified again while this scan was running.
    std::erase_if(listing->changed, [changes](const auto& folder) { return folder.second <= changes; });
    auto list = std::make_shared<RecordedList>();
    list->reserve(listing->folders.size());
    for (const auto& [path, read] : listing->folders) {
        if (read.recorded) {
            list->push_back(read.recorded);
        }
    }
    listing->list = std::move(list);
    return listing->list;
}

// Verifies that a cached RecordedComparison's folder mtime and expected JSON file
// still match disk; if not (modified/deleted externally), marks it dirty and returns false.
bool as_read(const RecordedComparison& recorded) {
    std::error_code error;
    const std::filesystem::file_time_type time = std::filesystem::last_write_time(recorded.folder, error);
    const bool files_as_read =
        recorded.named_by_paths
            ? std::filesystem::is_regular_file(recorded.folder / "context.json", error) &&
                  !std::filesystem::exists(recorded.folder / "identity.json", error) && !error
            : std::filesystem::is_regular_file(recorded.folder / "identity.json", error);
    if (!error && time == recorded.folder_time && files_as_read) {
        return true;
    }
    recorded_changed(recorded.folder);
    return false;
}

}  // namespace cache_parts

}  // namespace vml
