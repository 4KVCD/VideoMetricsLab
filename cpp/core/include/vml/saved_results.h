// Browsing, filtering, selecting, loading, and deleting saved results
// (metric_cache.h) for the Saved Results tab and `vml-cli saved`. A metric may
// have multiple saved score files (e.g. different CVVDP displays or GPU vs CPU);
// the newest is used unless a rule or explicit choice selects another.
#pragma once

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "vml/metric_cache.h"
#include "vml/results.h"

namespace vml {

struct Settings;

// One score file inside a saved comparison folder (<key>_<hash>.npz).
struct SavedScoreFile {
    std::filesystem::path file;
    std::string key;
    std::chrono::system_clock::time_point saved;
    std::uintmax_t bytes = 0;
};

struct SavedComparison {
    std::filesystem::path folder;
    std::string label;
    std::filesystem::path source;
    std::filesystem::path distorted;
    std::chrono::system_clock::time_point saved;  // newest file timestamp
    std::uintmax_t bytes = 0;                     // total size of files in folder
    // True if the reference file is still at its saved path (reference_where_saved()).
    // When false, these saved scores cannot be recomputed.
    bool reference_found = true;
    // False when ReferenceCheck::later deferred the check to references_found().
    bool reference_checked = true;
    std::string source_identity;  // recorded in identity.json
    std::string source_sampled;   // recorded in identity.json
    // Score files grouped in app metric order, newest first within each metric.
    std::vector<SavedScoreFile> scores;

    // Distinct metric keys in app order.
    std::vector<std::string> keys() const;
    // Strings searched by SavedFilter (label, source path, and distorted path).
    std::vector<std::string> filter_texts() const;
};

// Lists saved comparisons under `<base>/v2`, newest first.
// - `stopped` is polled before each folder to allow early termination.
// - `references`: ReferenceCheck::later defers checking reference_found (useful
//   when references live on slow network shares) so references_found() can run
//   in parallel later. Unindexed folder scans always check immediately.
// - `unreadable`: UnreadableSaves::listed includes folders with unreadable
//   context.json (no label/paths, reference_found = false) so date-range
//   cleanup in Settings deletes everything it counted.
enum class ReferenceCheck { now, later };
enum class UnreadableSaves { left_out, listed };
std::vector<SavedComparison> list_saved_comparisons(const std::filesystem::path& base,
                                                    const std::function<bool()>& stopped = {},
                                                    ReferenceCheck references = ReferenceCheck::now,
                                                    UnreadableSaves unreadable = UnreadableSaves::left_out);

// Checks in parallel whether each comparison's reference file is still at its
// saved path (deduplicating shared references; preserving already-checked entries).
// Returns empty if `stopped` triggers.
std::vector<bool> references_found(const std::vector<SavedComparison>& list,
                                   const std::function<bool()>& stopped = {});

// Loads a comparison's result and label with one score per metric, trying
// `chosen[key]` first and then falling back to newest-first order
// (score_files_in_load_order()). Skips unreadable or outdated score files.
// Returns nullopt if context.json cannot be read.
std::optional<std::pair<ComparisonResult, std::string>> load_saved_comparison(
    const SavedComparison& comparison, const std::map<std::string, std::filesystem::path>& chosen = {},
    const SavedScoreReader& read = saved_score_reader());

// Returns `comparison`'s score files for `key` in load preference order:
// `chosen[key]` first (if present), then remaining files newest-first.
std::vector<const SavedScoreFile*> score_files_in_load_order(
    const SavedComparison& comparison, const std::string& key,
    const std::map<std::string, std::filesystem::path>& chosen);

// Candidate saved score for rule-based selection. `provenance` is nullopt if
// the file is unreadable or outdated (never selected).
struct SavedScoreChoice {
    std::filesystem::path file;
    std::chrono::system_clock::time_point saved;
    std::optional<MetricProvenance> provenance;
};

// Case-insensitive substring filter for Saved Results (GUI and `saved list --filter`),
// matching against filter_texts() with trimmed whitespace and macOS Unicode
// normalization (composed_as_typed). Empty filter matches all comparisons.
class SavedFilter {
public:
    explicit SavedFilter(std::string_view text);
    bool matches(const SavedComparison& comparison) const;

private:
    std::string folded_;  // trimmed, case-folded query text
};

// Preferred device when selecting among multiple saved scores (Settings::saved_score_device).
enum class DeviceRule { any, gpu, cpu };

// Parses Settings::saved_score_device ("gpu", "cpu", or "any"/other -> DeviceRule::any).
DeviceRule device_rule_named(std::string_view text);

// Selection rule for choosing one saved score per metric (Settings::saved_score_*).
struct SavedScoreRule {
    std::string pick = "videos";          // "videos", "newest", or "newest_app"
    DeviceRule device = DeviceRule::any;  // preferred device for "newest" / "newest_app"
    std::string engine = "any";           // "any", "app", or "ffmpeg" (secondary tiebreaker)
};

// Builds a SavedScoreRule from current Settings.
SavedScoreRule saved_score_rule(const Settings& settings);

// Picks one score file from `choices` (for a single metric) according to `rule`,
// or nullopt if none are usable:
// - "videos": newest choice accepted by `videos_would_use` (falls back to "newest").
// - "newest": newest timestamp (preferring matching device, then engine).
// - "newest_app": newest app version in MetricProvenance::made_by, then newest
//   timestamp (preferring matching device, then engine).
std::optional<std::filesystem::path> pick_saved_score(
    const std::vector<SavedScoreChoice>& choices, const SavedScoreRule& rule,
    const std::function<bool(const SavedScoreChoice&)>& videos_would_use = {});

// Applies pick_saved_score() to `comparison`'s files for `key`. If only one file
// exists, returns it directly without reading; otherwise reads provenance via
// `score_of`. Returns nullopt if `comparison` has no score for `key`.
std::optional<std::filesystem::path> saved_score_by_rule(
    const SavedComparison& comparison, const std::string& key, const SavedScoreRule& rule,
    const std::function<const SavedScore*(const std::filesystem::path&)>& score_of,
    const std::function<bool(const SavedScoreChoice&)>& videos_would_use = {});

// Evaluates the "videos" selection rule: whether comparing `saved`'s videos
// under current Settings would accept `choice` for `key` (matching VMAF model,
// device, etc. via run_takes()). Caches probed VideoInfo per comparison until
// forget() is called. Not thread-safe.
class VideosWouldUse {
public:
    VideosWouldUse(const Settings& settings, std::function<bool(VshipBuild)> gpu_can_score);
    bool operator()(const SavedComparison& saved, const std::string& key, const SavedScoreChoice& choice);
    // Clears cached comparison video metadata (call when the saved list is reloaded).
    void forget() { videos_.clear(); }

private:
    const Settings& settings_;  // read live on each query as GUI settings may change
    std::function<bool(VshipBuild)> gpu_can_score_;
    struct Videos {
        VideoInfo source;
        VideoInfo distorted;
        bool resolution_test = false;
    };
    // Cached per-comparison video metadata (nullopt if context/run file was unreadable).
    std::map<std::filesystem::path, std::optional<Videos>> videos_;
};

// Cache of already-read score files so files inspected during rule selection
// are not read from disk a second time when loaded.
using SavedScoreReads = std::map<std::filesystem::path, std::optional<SavedScore>>;

// Reads `file` once into `reads` and returns a pointer to it (nullptr if unreadable).
const SavedScore* read_once(SavedScoreReads& reads, const std::filesystem::path& file,
                            const SavedScoreReader& reader = read_saved_score);

// Moves the cached score for `file` out of `reads` (erasing the entry so any
// shared file listed under two keys, e.g. YUV luma planes, is re-read cleanly
// instead of handed out moved-from), or reads from disk if not cached.
std::optional<SavedScore> take_read(SavedScoreReads& reads, const std::filesystem::path& file,
                                    const SavedScoreReader& reader = read_saved_score);

// Picks one score file per metric, consulting score_of only when versions compete.
std::map<std::string, std::filesystem::path> saved_scores_by_rule(
    const SavedComparison& comparison, const SavedScoreRule& rule,
    const std::function<const SavedScore*(const std::filesystem::path&)>& score_of,
    VideosWouldUse* videos_would_use = nullptr);

// Deletes each comparison folder under `<base>/v2`, returning per-entry success
// in input order. Deletion is atomic per folder: if a file is locked, either the
// folder stays intact or is moved to `v2/.deleted` for cleanup on the next
// delete. Retries failed entries once and updates the SQLite index in one batch.
std::vector<bool> delete_saved_comparisons(const std::filesystem::path& base,
                                           const std::vector<SavedComparison>& comparisons);

// Same as delete_saved_comparisons(), returning summary counts. Folders already
// deleted externally are neither counted as removed nor failed; unreachable
// storage marks every entry as failed.
ClearedResults delete_and_count(const std::filesystem::path& base, const std::vector<SavedComparison>& comparisons);

}  // namespace vml
