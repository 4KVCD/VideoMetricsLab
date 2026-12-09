// The saved scores' upkeep (metric_cache.h): their size, clearing them, and
// the saved files' paths and bitrates. Part of metric_cache: its shared
// helpers are in metric_cache_parts.h.

#include "vml/metric_cache.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <future>
#include <utility>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <regex>
#include <set>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <tuple>
#include <variant>

#include "metric_cache_parts.h"
#include "vml/app_log.h"
#include "vml/append.h"
#include "vml/bitrate_store.h"
#include "vml/build_info.h"
#include "vml/cancel.h"
#include "vml/colour.h"
#include "vml/cpu_pair_scorer.h"
#include "vml/crop_detect.h"
#include "vml/file_fingerprint.h"
#include "vml/film_grain_detect.h"
#include "vml/film_grain_scoring.h"
#include "vml/geometry.h"
#include "vml/hardware_decoding.h"
#include "vml/metrics.h"
#include "vml/model_select.h"
#include "vml/npz.h"
#include "vml/number_format.h"
#include "vml/platform/system.h"
#include "vml/temp_files.h"
#include "vml/python_json.h"
#include "vml/python_text.h"
#include "vml/result_json.h"
#include "vml/saved_index.h"
#include "vml/score_identity.h"
#include "vml/settings.h"
#include "vml/sha256.h"
#include "vml/vship.h"
namespace vml {

using namespace cache_parts;

namespace {

// The bitrate saved beside the scores (bitrate_store.h): saved results too.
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
    // From the index (saved_index.h), which knows each comparison's files.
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
        return summary;  // not the walk either
    }
    // Without one, walked by directory entries, which come with their sizes
    // and times on Windows: asking each file for them takes about ten times
    // as long.
    std::map<std::filesystem::path, CacheSummary::Comparison> comparisons;
    std::error_code error;
    std::filesystem::recursive_directory_iterator walk(
        base / format_folder, std::filesystem::directory_options::skip_permission_denied, error);
    for (; !error && walk != std::filesystem::recursive_directory_iterator(); walk.increment(error)) {
        if (stopped && stopped()) {
            return CacheSummary{};
        }
        std::error_code ignored;
        if (!walk->is_regular_file(ignored)) {
            continue;
        }
        const std::uintmax_t size = walk->file_size(ignored);
        if (!ignored) {
            summary.bytes += size;
        }
        // A comparison's folder holds its context.json (<base>/v2/<hash>),
        // and its saved time is its newest file's.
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
                comparison.folder = walk->path().parent_path();  // a comparison, not a folder half-written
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
        return true;  // not a comparison this app can read: nothing to keep it for
    }
    const std::optional<nlohmann::json> identity = read_json(folder / "identity.json");
    const bool recorded = identity && identity->is_object();
    return reference_still_there(platform::path_from_text(python_str(context->at("source"))),
                                 recorded ? text_at(*identity, "source", "path") : std::string(),
                                 recorded ? text_at(*identity, "source", "sampled") : std::string());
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
    // Touched, or copied back, since (another time, the same samples): still
    // there for Saved Results (listed as found, kept by Clear), known by its
    // sampled hash (sampled_of, read once for each of the file's times). The
    // lookups are stricter (same_by_samples): with another time and no
    // stream to confirm it, the Videos tab scores it again, into a
    // comparison of its own.
    return !sampled.empty() && sampled_of(source) == sampled;
}

namespace {

// Deletes the bitrate saved beside the scores (bitrate_store.h), but that of
// the files of the comparisons in `kept` (by their identity.json's sampled
// hashes). The rest is read again from a file still there; a kept
// comparison's graphs have nothing else to draw it from (issue #134).
void clear_saved_bitrate(const std::filesystem::path& base, const std::vector<std::filesystem::path>& kept) {
    const std::filesystem::path folder = bitrate_store_folder(base);
    std::error_code error;
    if (kept.empty()) {
        std::filesystem::remove_all(folder, error);
        return;
    }
    std::set<std::string> wanted;
    for (const std::filesystem::path& comparison : kept) {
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

ClearedResults clear_saved_results(const std::filesystem::path& base, bool keep_without_reference) {
    const std::filesystem::path root = base / format_folder;
    ClearedResults cleared;
    std::error_code error;
    if (!std::filesystem::exists(root, error)) {
        clear_saved_bitrate(base, {});
        return cleared;
    }
    std::vector<std::filesystem::path> kept;
    std::vector<std::filesystem::path> deleted;
    // What is no comparison (a folder half-written, or left by a delete cut
    // short) is deleted too, as it was with everything when nothing is kept:
    // no list shows it, nothing else deletes it.
    std::vector<std::filesystem::path> strays;
    // increment(error), not a range-for: its ++ throws if reading fails.
    for (std::filesystem::directory_iterator entry(root, error);
         !error && entry != std::filesystem::directory_iterator(); entry.increment(error)) {
        std::error_code ignored;
        if (!std::filesystem::is_regular_file(entry->path() / "context.json", ignored)) {
            strays.push_back(entry->path());
            continue;
        }
        if (keep_without_reference && !reference_where_saved(entry->path())) {
            ++cleared.kept;
            kept.push_back(entry->path());
        } else {
            deleted.push_back(entry->path());
        }
    }
    clear_saved_bitrate(base, kept);
    // The index marked before and told after, as Delete does: one cut short
    // (a file held open, the process ended) left the rows of folders it had
    // half-removed, listed and undeletable.
    std::vector<std::filesystem::path> removing = deleted;
    for (const std::filesystem::path& stray : strays) {
        if (!platform::path_text(stray.filename()).starts_with('.')) {  // .deleted: never a row
            removing.push_back(stray);
        }
    }
    saved_index::changing(removing);
    if (cleared.kept == 0) {
        std::filesystem::remove_all(root, error);  // everything, as before
        recorded_forgotten(base);
        saved_index::changed(removing);
        cleared.removed = error ? 0 : static_cast<int>(deleted.size());
        return cleared;
    }
    bool all = !error;
    for (const std::filesystem::path& folder : deleted) {
        std::error_code not_removed;
        std::filesystem::remove_all(folder, not_removed);
        all = all && !not_removed;
    }
    for (const std::filesystem::path& stray : strays) {
        std::error_code not_removed;
        std::filesystem::remove_all(stray, not_removed);  // counted as no comparison either way
    }
    recorded_forgotten(base);
    saved_index::changed(removing);
    cleared.removed = all ? static_cast<int>(deleted.size()) : 0;
    return cleared;
}

bool saved_file_at(const std::filesystem::path& folder, bool reference, const std::filesystem::path& path) {
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error)) {
        return false;
    }
    const std::optional<nlohmann::json> identity = read_json(folder / "identity.json");
    const char* side = reference ? "source" : "distorted";
    const std::string recorded = identity && identity->is_object() ? text_at(*identity, side, "path") : std::string();
    // Or a file confirmed since by its stream to be that one (moved, copied).
    return recorded.empty() || known_as(file_identity(path), recorded, texts_at(*identity, side, "confirmed"));
}

void rewrite_saved_paths(const std::filesystem::path& folder, const std::optional<std::filesystem::path>& source,
                         const std::optional<std::filesystem::path>& distorted) {
    const std::filesystem::path context_file = folder / "context.json";
    const std::filesystem::path identity_file = folder / "identity.json";
    std::optional<nlohmann::json> context = read_json(context_file);
    std::optional<nlohmann::json> identity = read_json(identity_file);
    if (!context || !context->is_object() || !identity || !identity->is_object()) {
        throw std::runtime_error("The saved result's files could not be read: " + platform::path_text(folder));
    }
    // `file` is what the side's info and identity describe: its own path,
    // but for a resolution test's test video, which has no file of its own.
    const auto rewrite = [&](const std::filesystem::path& path, const std::filesystem::path& file, const char* side,
                             const char* info) {
        (*context)[side] = python_path_text(path);
        if (auto found = context->find(info); found != context->end() && found->is_object()) {
            (*found)["path"] = python_path_text(file);
        }
        auto& recorded = (*identity)[side];
        if (!recorded.is_object()) {
            recorded = nlohmann::json::object();
        }
        recorded["path"] = file_identity(file);
    };
    if (source) {
        rewrite(*source, *source, "source", "source_info");
    }
    if (distorted) {
        // A resolution test's save records the reference's file as its test
        // video's (SaveTarget::test, comparison_run.h: its info and identity),
        // and the made-up path only as its "distorted".
        const bool resolution_test = python_truthy(context->value("resample_target", nlohmann::json()));
        if (resolution_test && !source) {
            throw std::runtime_error("A resolution test's test video moves only with its reference: " +
                                     platform::path_text(folder));
        }
        rewrite(*distorted, resolution_test ? *source : *distorted, "distorted", "distorted_info");
    }
    // The saved date is context.json's time (dates_saved_comparison): kept.
    std::error_code error;
    const std::filesystem::file_time_type context_time = std::filesystem::last_write_time(context_file, error);
    write_atomically(identity_file, python_json_compact(*identity));
    write_atomically(context_file, python_json_compact(*context));
    if (!error) {
        std::filesystem::last_write_time(context_file, context_time, error);
    }
    recorded_changed(folder);
}

std::optional<bool> saved_file_confirmed(const std::filesystem::path& folder, bool reference,
                                         const std::filesystem::path& file, const CancelToken& cancel) {
    const std::optional<nlohmann::json> identity = read_json(folder / "identity.json");
    if (!identity || !identity->is_object()) {
        return std::nullopt;
    }
    const char* side = reference ? "source" : "distorted";
    const std::string path = text_at(*identity, side, "path");
    const std::string now = file_identity(file);
    if (known_as(now, path, texts_at(*identity, side, "confirmed"))) {
        return true;
    }
    // Its stream, where recorded and streams are read: read here (a job of
    // its own, so allowed to read whole streams), and it decides.
    const std::string stream = stream_of_this_format(*identity, side) ? text_at(*identity, side, "stream") : "";
    if (!stream.empty()) {
        const StreamReads reads(cancel, true);
        if (const std::optional<bool> same =
                stream_is(file, stream, reference ? "" : text_at(*identity, side, "stream_head"),
                          "a scored video moved to where Relocate files looks")) {
            if (*same) {
                note_confirmed(folder, reference, now);
            }
            return *same;
        }
    }
    return same_size_and_time(now, path) ? std::optional(true) : std::nullopt;
}

SavedVideoIdentity saved_video_identity(const std::filesystem::path& folder, bool reference) {
    const std::optional<nlohmann::json> identity = read_json(folder / "identity.json");
    if (!identity || !identity->is_object()) {
        return {};
    }
    const char* side = reference ? "source" : "distorted";
    SavedVideoIdentity recorded{text_at(*identity, side, "sampled"), texts_at(*identity, side, "confirmed")};
    if (const std::string path = text_at(*identity, side, "path"); !path.empty()) {
        recorded.files.insert(recorded.files.begin(), path);
    }
    return recorded;
}

std::string saved_content_hash(const std::filesystem::path& folder, bool reference) {
    return saved_video_identity(folder, reference).content_hash;
}

std::optional<BitrateStats> saved_bitrate_stats(const std::filesystem::path& base, const std::filesystem::path& folder,
                                                bool reference, SavedBitrateStats* known) {
    // identity.json read once (an export asks for every saved result's).
    const SavedVideoIdentity recorded = saved_video_identity(folder, reference);
    const std::string& content = recorded.content_hash;
    if (content.empty()) {
        return std::nullopt;
    }
    // The reading of the file its scores were made from (its size and time,
    // or one confirmed since): kept by both, as two files of one sampled hash
    // may differ.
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
