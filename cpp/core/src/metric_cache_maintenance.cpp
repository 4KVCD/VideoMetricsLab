// Cache maintenance operations (metric_cache.h): size summary, clearing, file-location checks,
// path rewriting, and saved bitrate stats.

#include "vml/metric_cache.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <functional>
#include <utility>
#include <map>
#include <set>
#include <stdexcept>
#include <system_error>
#include <tuple>

#include "folder_edit.h"
#include "known_files.h"
#include "metric_cache_parts.h"
#include "recorded_comparisons.h"
#include "saved_context.h"
#include "saved_identity.h"
#include "vml/bitrate_store.h"
#include "vml/cancel.h"
#include "vml/platform/system.h"
#include "vml/python_json.h"
#include "vml/result_json.h"
#include "vml/saved_results.h"
namespace vml {

using namespace cache_parts;

namespace {

// Total byte size of cached bitrate files in `bitrate_store_folder(base)`.
std::uintmax_t saved_bitrate_bytes(const std::filesystem::path& base) {
    std::uintmax_t bytes = 0;
    std::error_code error;
    std::filesystem::directory_iterator bitrate(bitrate_store_folder(base), error);
    for (; !error && bitrate != std::filesystem::directory_iterator(); bitrate.increment(error)) {
        std::error_code ignored;
        if (const std::uintmax_t size = bitrate->file_size(ignored); !ignored) {
            bytes += size;
        }
    }
    return bytes;
}

}  // namespace

CacheSummary cache_summary(const std::filesystem::path& base, const std::function<bool()>& stopped) {
    CacheSummary summary;
    // Fast path: read counts and sizes from the SQLite/JSON index (saved_index.h).
    if (const std::optional<std::vector<IndexedComparison>> indexed = saved_index::comparisons(base, stopped)) {
        for (const IndexedComparison& comparison : *indexed) {
            ++summary.comparisons;
            summary.bytes += comparison.bytes;
            summary.saved.push_back({base / format_folder / platform::path_from_text(comparison.name),
                                     comparison.saved, comparison.bytes});
        }
        summary.bytes += saved_bitrate_bytes(base);
        return summary;
    }
    if (stopped && stopped()) {
        return summary;  // Cancelled; skip fallback directory walk too.
    }
    // Fallback walk using directory_entry metadata directly (much faster on Windows than per-file stat calls).
    std::map<std::filesystem::path, CacheSummary::Comparison> comparisons;
    std::error_code error;
    std::filesystem::recursive_directory_iterator walk(
        base / format_folder, std::filesystem::directory_options::skip_permission_denied, error);
    for (; !error && walk != std::filesystem::recursive_directory_iterator(); walk.increment(error)) {
        if (stopped && stopped()) {
            return CacheSummary{};
        }
        std::error_code ignored;
        if (walk.depth() == 0 && platform::path_text(walk->path().filename()).starts_with('.')) {
            walk.disable_recursion_pending();  // Skip .deleted and .replaced (not active comparisons).
        }
        if (!walk->is_regular_file(ignored)) {
            continue;
        }
        const std::uintmax_t size = walk->file_size(ignored);
        if (!ignored) {
            summary.bytes += size;
        }
        // Direct children of <base>/v2/<hash>: track size, newest score/context mtime, and presence of context.json.
        if (walk.depth() == 1) {
            CacheSummary::Comparison& comparison = comparisons[walk->path().parent_path()];
            comparison.bytes += ignored ? 0 : size;
            std::error_code untimed;
            const std::filesystem::file_time_type when = walk->last_write_time(untimed);
            if (!untimed && dates_saved_comparison(platform::path_text(walk->path().filename()))) {
                comparison.saved = std::max(comparison.saved, platform::system_time(when));
            }
            if (walk->path().filename() == "context.json") {
                ++summary.comparisons;
                comparison.folder = walk->path().parent_path();  // Confirm this is a complete comparison folder.
            }
        }
    }
    for (auto& [folder, comparison] : comparisons) {
        if (!comparison.folder.empty()) {
            summary.saved.push_back(std::move(comparison));
        }
    }
    std::sort(summary.saved.begin(), summary.saved.end(),
              [](const CacheSummary::Comparison& a, const CacheSummary::Comparison& b) { return a.saved > b.saved; });
    summary.bytes += saved_bitrate_bytes(base);
    return summary;
}

bool reference_where_saved(const std::filesystem::path& folder) {
    const std::optional<nlohmann::json> context = read_json(folder / "context.json");
    if (!context || !context->is_object() || !context->contains("source")) {
        return true;  // Unreadable or non-comparison folder; do not treat as a missing reference.
    }
    const std::optional<SavedIdentity> identity = SavedIdentity::read_file(folder);
    const SavedVideo recorded = identity ? identity->video(VideoSide::reference) : SavedVideo();
    return reference_still_there(platform::path_from_text(python_str(context->at("source"))), recorded.path,
                                 recorded.sampled);
}

bool reference_still_there(const std::filesystem::path& source, const std::string& recorded,
                           const std::string& sampled) {
    std::error_code error;
    if (source.empty() || !std::filesystem::is_regular_file(source, error)) {
        return false;
    }
    if (recorded.empty() || recorded == file_identity(source)) {
        return true;
    }
    // Tolerate mtime changes (touched/copied back) in Saved Results via sampled hash; score lookups remain stricter.
    return !sampled.empty() && sampled_of(source) == sampled;
}

namespace {

// Removes cached bitrate files not referenced by any surviving comparison in `kept`.
// Skips deletion if any kept comparison's identity.json cannot be read (issue #134).
void clear_saved_bitrate(const std::filesystem::path& base, const std::vector<std::filesystem::path>& kept) {
    const std::filesystem::path folder = bitrate_store_folder(base);
    std::error_code error;
    if (kept.empty()) {
        std::filesystem::remove_all(folder, error);
        return;
    }
    std::set<std::string> wanted;
    for (const std::filesystem::path& comparison : kept) {
        bool unread = false;
        (void)SavedIdentity::read_file(comparison, unread);
        if (unread) {
            return;
        }
        for (const bool reference : {true, false}) {
            if (std::string hash = saved_content_hash(comparison, reference); !hash.empty()) {
                wanted.insert(std::move(hash));
            }
        }
    }
    std::vector<std::filesystem::path> unwanted;
    for (std::filesystem::directory_iterator entry(folder, error);
         !error && entry != std::filesystem::directory_iterator(); entry.increment(error)) {
        if (!wanted.contains(platform::path_text(entry->path().stem()))) {
            unwanted.push_back(entry->path());
        }
    }
    for (const std::filesystem::path& path : unwanted) {
        std::error_code ignored;
        std::filesystem::remove_all(path, ignored);
    }
}

}  // namespace

ClearedResults clear_saved_results(const std::filesystem::path& base) {
    std::vector<SavedComparison> comparisons;
    // Non-comparison entries (incomplete folders or leftover .deleted/.replaced) to clean up directly.
    std::vector<std::filesystem::path> strays;
    std::vector<std::filesystem::path> stray_rows;  // Non-dot strays that may exist in the index.
    const std::filesystem::path root = base / format_folder;
    std::error_code error;
    // Use error-code increment instead of range-for so directory read errors do not throw.
    for (std::filesystem::directory_iterator entry(root, error);
         !error && entry != std::filesystem::directory_iterator(); entry.increment(error)) {
        const std::filesystem::path& path = entry->path();
        std::error_code ignored;
        if (std::filesystem::is_regular_file(path / "context.json", ignored)) {
            comparisons.emplace_back().folder = path;
            continue;
        }
        strays.push_back(path);
        if (!platform::path_text(path.filename()).starts_with('.')) {
            stray_rows.push_back(path);
        }
    }
    // Only prune bitrate cache if the full v2 directory was enumerated (or does not exist).
    std::error_code ignored;
    const bool all_listed =
        !error || std::filesystem::symlink_status(root, ignored).type() == std::filesystem::file_type::not_found;
    // Remove strays first so a stray non-directory `.deleted` cannot block comparison deletion.
    {
        const FolderEdit edit(std::move(stray_rows));
        for (const std::filesystem::path& stray : strays) {
            std::filesystem::remove_all(stray, ignored);
        }
    }
    ClearedResults cleared = delete_and_count(base, comparisons);
    recorded_forgotten(base);
    if (all_listed) {
        clear_saved_bitrate(base, cleared.failed);
    }
    return cleared;
}

namespace {

// Converts a public `reference` boolean flag to VideoSide.
VideoSide side_of(bool reference) { return reference ? VideoSide::reference : VideoSide::test; }

}  // namespace

bool saved_file_at(const std::filesystem::path& folder, bool reference, const std::filesystem::path& path) {
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error)) {
        return false;
    }
    const std::optional<SavedIdentity> identity = SavedIdentity::read_without_covers(folder);
    const SavedVideo recorded = identity ? identity->video(side_of(reference)) : SavedVideo();
    // Matches either the originally recorded path or a stream-confirmed relocated path.
    return recorded.path.empty() || recorded.is_file(file_identity(path));
}

void cache_parts::rewrite_saved_paths(FolderEdit& edit, const std::filesystem::path& folder,
                                      const std::optional<std::filesystem::path>& source,
                                      const std::optional<std::filesystem::path>& distorted) {
    const std::filesystem::path context_file = folder / "context.json";
    std::optional<nlohmann::json> context = read_json(context_file);
    bool unread = false;
    std::optional<SavedIdentity> identity = SavedIdentity::read_without_covers(folder, unread);
    if (unread || !context || !context->is_object() || !identity) {
        throw std::runtime_error("The saved result's files could not be read: " + platform::path_text(folder));
    }
    // `file` is the backing file for VideoInfo and identity.json (differs from `path` for resolution tests).
    const auto rewrite = [&](const std::filesystem::path& path, const std::filesystem::path& file, VideoSide side) {
        const bool reference = side == VideoSide::reference;
        const char* info = reference ? "source_info" : "distorted_info";
        (*context)[reference ? "source" : "distorted"] = python_path_text(path);
        if (auto found = context->find(info); found != context->end() && found->is_object()) {
            (*found)["path"] = python_path_text(file);
        }
        identity->set_path(side, file_identity(file));
    };
    if (source) {
        rewrite(*source, *source, VideoSide::reference);
    }
    if (distorted) {
        // Resolution tests store the reference file as their backing test file and a synthetic path in "distorted".
        const bool resolution_test = python_truthy(context->value("resample_target", nlohmann::json()));
        if (resolution_test && !source) {
            throw std::runtime_error("A resolution test's test video moves only with its reference: " +
                                     platform::path_text(folder));
        }
        rewrite(*distorted, resolution_test ? *source : *distorted, VideoSide::test);
    }
    // Preserve context.json's mtime so the comparison's saved date does not change.
    std::error_code error;
    const std::filesystem::file_time_type context_time = std::filesystem::last_write_time(context_file, error);
    edit.write_identity(folder, *identity);
    edit.write_context(folder, python_json_compact(*context));
    if (!error) {
        std::filesystem::last_write_time(context_file, context_time, error);
    }
}

std::optional<bool> saved_file_confirmed(const std::filesystem::path& folder, bool reference,
                                         const std::filesystem::path& file, const CancelToken& cancel) {
    const std::optional<SavedIdentity> identity = SavedIdentity::read_without_covers(folder);
    if (!identity) {
        return std::nullopt;
    }
    const SavedVideo recorded = identity->video(side_of(reference));
    const std::string now = file_identity(file);
    if (recorded.is_file(now)) {
        return true;
    }
    // Verify by full stream when available (relocation runs as its own job, so whole-stream reads are allowed).
    if (!recorded.stream_text().empty()) {
        StreamReads reads{.cancel = cancel, .whole = true};
        if (const std::optional<bool> same =
                stream_is(file, *recorded.stream, recorded.stream_head,
                          "a scored video moved to where Relocate files looks", reads)) {
            if (*same) {
                note_confirmed(folder, side_of(reference), now);
            }
            return *same;
        }
    }
    return same_size_and_time(now, recorded.path) ? std::optional(true) : std::nullopt;
}

SavedVideoIdentity saved_video_identity(const std::filesystem::path& folder, bool reference) {
    const std::optional<SavedIdentity> identity = SavedIdentity::read_without_covers(folder);
    const SavedVideo video = identity ? identity->video(side_of(reference)) : SavedVideo();
    SavedVideoIdentity recorded{video.sampled, video.confirmed};
    if (!video.path.empty()) {
        recorded.files.insert(recorded.files.begin(), video.path);
    }
    return recorded;
}

std::string saved_content_hash(const std::filesystem::path& folder, bool reference) {
    return saved_video_identity(folder, reference).content_hash;
}

std::optional<BitrateStats> saved_bitrate_stats(const std::filesystem::path& base, const std::filesystem::path& folder,
                                                bool reference, SavedBitrateStats* known) {
    // Read identity.json once per call; cache results in `known` keyed by content hash + file identities.
    const SavedVideoIdentity recorded = saved_video_identity(folder, reference);
    const std::string& content = recorded.content_hash;
    if (content.empty()) {
        return std::nullopt;
    }
    const std::vector<std::string>& files = recorded.files;
    std::string key = content;
    for (const std::string& file : files) {
        key += "|" + file;
    }
    if (known != nullptr) {
        if (const auto found = known->find(key); found != known->end()) {
            return found->second;
        }
    }
    const std::optional<SavedBitrate> saved = load_saved_bitrate(base, content, std::filesystem::path(), files, true);
    const std::optional<BitrateStats> stats = saved ? std::optional(bitrate_stats(saved->data)) : std::nullopt;
    if (known != nullptr && stats) {
        known->emplace(key, stats);
    }
    return stats;
}

}  // namespace vml
