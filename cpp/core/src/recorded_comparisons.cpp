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

// This process wrote the identity.json or context.json of the comparison in
// `folder`, made it or deleted it: it is read again (or dropped) at the next
// lookup (recorded_comparisons), whatever the file system did to the times.
void recorded_changed(const std::filesystem::path& folder) {
    KnownFiles& known = known_files();
    const std::lock_guard lock(known.mutex);
    ++known.changes;
    for (auto& [base, listing] : known.recorded) {
        // A listing being made has it read again too, after.
        listing.changed[base / format_folder / folder.filename()] = known.changes;
    }
}

// This process deleted comparisons under `base` (Settings' Clear): its
// folder is listed again at the next lookup.
void recorded_forgotten(const std::filesystem::path& base) {
    KnownFiles& known = known_files();
    const std::lock_guard lock(known.mutex);
    ++known.changes;
    if (const auto found = known.recorded.find(base); found != known.recorded.end()) {
        found->second.forgotten = known.changes;
    }
}

namespace {

// What the comparison in `folder` (whose time is `folder_time`) recorded in
// its identity.json and context.json. Saved before identity.json was
// recorded, only its recipe and the paths its context.json saved
// (`saved_source`, `saved_distorted`), to know it by its folder's name
// (folder_named_by_saved_paths). Nothing where context.json has no recipe or
// cannot be read.
ReadComparison recorded_as(const std::filesystem::path& folder, std::filesystem::file_time_type folder_time,
                           std::optional<nlohmann::json> identity, const std::optional<nlohmann::json>& recipe,
                           const std::string& saved_source, const std::string& saved_distorted) {
    ReadComparison read{folder_time, nullptr};
    if (!recipe || recipe->is_null()) {
        return read;
    }
    if (!identity) {
        if (!saved_source.empty() && !saved_distorted.empty()) {
            // Field by field: clang's -Wmissing-field-initializers (an error on the Mac) refuses a brace list that
            // leaves fields out.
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
    if (identity->is_object()) {
        RecordedComparison recorded;
        recorded.folder = folder;
        recorded.recipe = *recipe;
        recorded.source_path = text_at(*identity, "source", "path");
        recorded.source_sampled = text_at(*identity, "source", "sampled");
        recorded.source_video = text_at(*identity, "source", "video");
        if (stream_of_this_format(*identity, "source")) {
            recorded.source_stream = text_at(*identity, "source", "stream");
            recorded.source_stream_recorded = true;
        }
        recorded.source_confirmed = texts_at(*identity, "source", "confirmed");
        recorded.distorted_path = text_at(*identity, "distorted", "path");
        recorded.distorted_confirmed = texts_at(*identity, "distorted", "confirmed");
        recorded.distorted_sampled = text_at(*identity, "distorted", "sampled");
        recorded.distorted_rate = text_at(*identity, "distorted", "rate");
        if (stream_of_this_format(*identity)) {
            recorded.distorted_head = text_at(*identity, "distorted", "stream_head");
            recorded.distorted_stream = text_at(*identity, "distorted", "stream");
            recorded.distorted_stream_recorded = true;
        }
        recorded.folder_time = folder_time;
        if (stream_in_doubt(*identity, "source") || stream_in_doubt(*identity, "distorted")) {
            recorded.cover_check = std::make_shared<CoverCheck>();
        }
        read.recorded = std::make_shared<const RecordedComparison>(std::move(recorded));
    }
    return read;
}

}  // namespace

// `recorded` without the streams that may be a cover's (forget_cover_streams);
// nothing where its files can no longer be read. They are read once (again
// where one could not be read for the moment), and only for a comparison about
// to be matched or looked into: a listing holds thousands, and reads none of
// their files where the index has them.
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
    std::optional<nlohmann::json> identity = read_identity(recorded->folder, unread);
    std::shared_ptr<const RecordedComparison> checked =
        recorded_as(recorded->folder, recorded->folder_time, std::move(identity), recorded->recipe, {}, {}).recorded;
    if (!unread) {
        check->checked = checked;
    }
    return checked;
}

namespace {

// Its folder's files read.
ReadComparison read_comparison(const std::filesystem::path& folder, std::filesystem::file_time_type folder_time) {
    const std::optional<nlohmann::json> context = read_json(folder / "context.json");
    const std::optional<nlohmann::json> identity = read_json(folder / "identity.json");
    // The saved paths as the index takes them (saved_index.cpp), only where
    // they are needed: reading the whole comparison takes longer. Not for an
    // identity.json there and unreadable (held open by another program): a
    // save may be changing it.
    std::string saved_source, saved_distorted;
    std::error_code error;
    if (!identity && context && context->is_object() &&
        !std::filesystem::exists(folder / "identity.json", error) && !error) {
        if (const auto saved = saved_comparison(*context)) {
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

// As the index (saved_index.h) recorded them: the same, without reading the
// folder's files. Its texts are empty where the folder had no such file.
ReadComparison indexed_comparison(const std::filesystem::path& folder, std::filesystem::file_time_type folder_time,
                                  const IndexedRecord& record) {
    const auto parsed = [](const std::string& text) -> std::optional<nlohmann::json> {
        if (text.empty()) {
            return std::nullopt;
        }
        nlohmann::json json = nlohmann::json::parse(text, nullptr, false);
        return json.is_discarded() ? std::nullopt : std::optional(std::move(json));
    };
    return recorded_as(folder, folder_time, parsed(record.identity), parsed(record.recipe), record.source,
                       record.distorted);
}

}  // namespace

// Every comparison under `base` with an identity.json, or with a recipe and
// the paths its context.json saved (one saved before identity.json was
// recorded: recorded_as). Issue #136: the
// whole folder was listed at every lookup or save whose own folder is
// missing, which with thousands of comparisons, or a cache on a network
// share, held up every new row and every first save.
//
// What each folder recorded comes from the saved results' index where there
// is one (saved_index::records): reading both files of 20,000 folders, the
// first time in each session, took 3-6 min on a VM runner's disk after its
// file cache was emptied and 6 s warm; the index, 2.7 s and 0.55 s. A
// folder the index cannot vouch for (a change begun and not yet told) is
// read from its files. A change another program makes inside a folder
// without telling the index (an older version, an edit by hand) is seen once
// the index is made again, as the Saved Results tab sees it.
//
// The listing is kept for the process. The folder is listed again (a
// comparison read again only where its folder's time changed) where its own
// time changed since: comparisons saved or deleted by another process (the
// command line, another window), on a file system that changes it (NTFS,
// network shares); and after Settings' Clear. What this process saves or
// deletes is read again on its own (recorded_changed). A comparison another
// process deleted or saved again is read again when a lookup would take it
// (as_read), whatever the file system did to the folder's time; one it
// saved, on a file system that leaves the folder's time (FAT, a RAM drive),
// is found once that time changes, or in the next session.
//
// Stopped by `cancel`, it gives what it has read; the next lookup lists the
// rest.
std::shared_ptr<const RecordedList> recorded_comparisons(const std::filesystem::path& base,
                                                         const CancelToken& cancel) {
    KnownFiles& known = known_files();
    const std::lock_guard one_listing(known.listing);  // one lists, the others take what it found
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
    // Read without `mutex`: only this thread changes the listing's folders.
    std::map<std::filesystem::path, ReadComparison> now;
    bool listed_whole = false;  // the folder listed to its end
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
        // From the index where there is one: one read of it, not two files
        // a folder (each listed again in its folder). Those this process
        // changed are read from their files: the index may not have them yet.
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
                updates.emplace_back(folder, std::nullopt);  // deleted
            } else {
                updates.emplace_back(folder, read_comparison(folder, time));
            }
        }
    }
    const std::lock_guard lock(known.mutex);
    if (whole) {
        listing->folders = std::move(now);
        // A listing that could not be made, or stopped part-way (a share
        // gone, access refused), serves this lookup only: kept, it would
        // stand for the rest of the session while the folder's time stays.
        listing->listed = listed_whole;
        listing->folder_time = folder_time;
        if (listing->forgotten <= changes) {
            listing->forgotten = 0;  // else cleared meanwhile: listed again next time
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
    // A folder changed again while it was being read is read again next time.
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

// Whether the comparison `recorded`, of a kept listing, is still as it was
// read: its identity.json there (one named by its paths: its context.json
// there, still without identity.json), its folder's time the same. Where it
// is not (deleted or saved again by another process), it is read again at
// the next lookup (recorded_comparisons).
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

using namespace cache_parts;

void saved_comparison_deleted(const std::filesystem::path& folder) {
    recorded_changed(folder);
}

}  // namespace vml
