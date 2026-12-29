// Persistent on-disk metric score cache (v2 layout, compatible with <= v2.0).
//
// Each comparison lives in `<base>/v2/<recipe_hash>` containing `context.json`,
// optional `identity.json` (content/stream fingerprints), and one `.npz` file
// per scored metric keyed by its request hash.
#pragma once

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "vml/analysis_request.h"
#include "vml/cancel.h"
#include "vml/device.h"
#include "vml/results.h"

namespace vml {

struct Settings;

// Current on-disk cache format version.
inline constexpr int metric_cache_format_version = 2;

// Informational black-bar rule version recorded in context.json (`black_bars_rule`):
// 1 = original, 2 = odd bars rounded up to even, 3 = pre-cropped encodes kept at
// native size (common_picture, issue #18). Never invalidates existing saved scores.
inline constexpr int black_bars_rule_version = 3;

// Default (`app_data_folder()/results_cache`) and Settings-resolved cache directory.
std::filesystem::path default_cache_dir();
std::filesystem::path cache_folder_of(const Settings& settings);

// Registers the video_fingerprint callback used as a fast pre-check for remuxed
// references (confirmed by stream_fingerprint). Unset = path + sampled_file_hash only.
using VideoFingerprinter =
    std::function<std::optional<std::string>(const std::filesystem::path&, const CancelToken&)>;
void set_video_fingerprinter(VideoFingerprinter fingerprinter);

// Precomputes `file`'s video fingerprint in the background so saving scores
// later does not block on decoding 5 frames (deduplicated with concurrent saves).
void fingerprint_ahead(const std::filesystem::path& file, const std::filesystem::path& base,
                       const CancelToken& cancel);

// Registers the stream_fingerprint callback used to match remuxed videos across
// containers (raw, MKV, MP4). Unset disables stream-based matching.
using StreamFingerprinter =
    std::function<std::optional<std::string>(const std::filesystem::path&, int, const CancelToken&)>;
void set_stream_fingerprinter(StreamFingerprinter fingerprinter);

// Policy and result flags controlling expensive whole-stream reads during cache
// lookups. When `whole` is false, only prefix packets are read; if a candidate
// remux requires a full-stream read to confirm, `whole_wanted` is set to true.
struct StreamReads {
    CancelToken cancel{};
    bool whole = false;
    std::function<void(const std::filesystem::path&)> announce{};  // called before each whole-stream read
    bool whole_wanted = false;  // latched true if a remux match needed a whole-stream read
};

// Computes and records missing stream fingerprints in `identity.json` for
// comparisons of `distorted` under `base` (kept separate from store_result()
// because full-stream reads can be slow). Returns true if any fingerprint was added.
bool record_streams(const std::filesystem::path& base, const std::filesystem::path& distorted,
                    const CancelToken& cancel = {},
                    const std::function<void(const std::filesystem::path&)>& reading = {});
// Fast metadata check: true if record_streams() has unrecorded streams for `distorted`.
bool streams_wanted(const std::filesystem::path& base, const std::filesystem::path& distorted);

// Computes the comparison folder hash from file identities and `recipe`.
std::string recipe_hash(const std::filesystem::path& source, const std::filesystem::path& distorted,
                        const ComparisonRecipe& recipe);

// Scheduling hint only. Does not validate file contents, search for remuxes,
// or accept a score in place of the normal cache lookup.
bool has_score_files(const std::filesystem::path& base, const std::filesystem::path& source,
                     const std::filesystem::path& test, const AnalysisRequest& request);

// Computes the per-metric `.npz` filename hash for `spec`.
std::string metric_identity_hash(const MetricRequestSpec& spec);

// Resolves (or migrates legacy pre-2026-10-03) the comparison folder under
// `base`, falling back across path, sampled_file_hash, video_fingerprint, and
// stream_fingerprint to match moved, renamed, or remuxed files.
std::filesystem::path recipe_directory(const std::filesystem::path& base, const std::filesystem::path& source,
                                       const std::filesystem::path& distorted, const ComparisonRecipe& recipe,
                                       StreamReads* reads = nullptr, bool migrate = true);

// Subset of VideoInfo color metadata checked by saved-score validity rules.
struct ColourTags {
    std::string pix_fmt;
    std::string color_transfer;
    std::string chroma_location;
    std::string color_space;
    std::string color_range;
    int height = 0;
    std::string color_primaries{};  // defaulted last so legacy callers omit it cleanly
};
ColourTags colour_tags_of(const VideoInfo& video);
std::vector<ColourTags> colour_tags(const VideoInfo& source, const VideoInfo& distorted);

// Returns true if a saved score with `provenance` satisfies `spec` and is not
// disqualified by known-bad historical score rules for `infos` / `resolution_test`.
bool answers(const MetricRequestSpec& spec, const MetricProvenance& provenance, const std::vector<ColourTags>& infos,
             bool resolution_test);

// Returns true if a score with `made` provenance matches the requested CPU/GPU
// device `choice` for `key` (enforcing CPU vs GPU separation for SSIMULACRA2/Butteraugli).
bool made_as_chosen(const std::string& key, std::optional<Device> choice, const MetricProvenance& made,
                    const std::function<bool(const std::string&)>& gpu_can_score);

// Returns the `.npz` path for `spec` inside `directory` (aliasing YUV Y-planes
// to their luma metric via saved_as()).
std::filesystem::path metric_path(const std::filesystem::path& directory, const MetricRequestSpec& spec);

// Returns true if a run requesting `spec` would reuse saved score `file` in
// `folder` (used by Saved Results to highlight active scores).
bool run_takes(const std::filesystem::path& folder, const MetricRequestSpec& spec, const std::filesystem::path& file,
               const MetricProvenance& made, std::optional<Device> choice,
               const std::function<bool(const std::string&)>& gpu_can_score, const std::vector<ColourTags>& infos,
               bool resolution_test);

// Filters `result` to the subset of metrics that satisfy `specs` and `backends`.
MetricResultSet reusable(const ComparisonResult& result, const std::vector<MetricRequestSpec>& specs,
                         const MetricBackends& backends,
                         const std::function<bool(const std::string&)>& gpu_can_score,
                         const std::vector<ColourTags>& infos);

// Returns just the keys reusable() would keep (in `specs` order) without copying scores.
std::vector<std::string> reusable_keys(const ComparisonResult& result, const std::vector<MetricRequestSpec>& specs,
                                       const MetricBackends& backends,
                                       const std::function<bool(const std::string&)>& gpu_can_score,
                                       const std::vector<ColourTags>& infos);

// Map of {score_file_path -> metric_key} written during a run.
using WrittenScores = std::map<std::filesystem::path, std::string>;

// Persists `result` (context.json + requested `.npz` files) under `base` and
// returns the comparison folder. Relocates any legacy mixed-scaler scores into
// their own folder first. Populates `written` (even on partial error) and
// throws on I/O failure.
std::filesystem::path store_result(const std::filesystem::path& base, const std::filesystem::path& source,
                                   const std::filesystem::path& distorted, const ComparisonRecipe& recipe,
                                   const ComparisonResult& result, const std::string& label,
                                   const std::vector<MetricRequestSpec>& specs, WrittenScores* written = nullptr);

using CachedComparison = std::pair<ComparisonResult, std::string>;

// Loads saved scores matching `specs` (plus any unrequested `supplemental`
// scores) and the saved label, or std::nullopt if none exist. Also checks
// equivalent recipes (e.g., Auto when Source-only matches full frame, or other
// scalers when unscaled) except for metrics in `not_from_other_recipes`.
// Writable lookups (backfill_identity) migrate legacy folders and record files on a hit.
// Read-only lookups use an existing legacy folder in place.
std::optional<CachedComparison> load_result(
    const std::filesystem::path& base, const std::filesystem::path& source, const std::filesystem::path& distorted,
    const ComparisonRecipe& recipe, const std::vector<MetricRequestSpec>& specs, const MetricBackends& backends,
    const std::vector<MetricRequestSpec>& supplemental = {}, const std::set<std::string>& not_from_other_recipes = {},
    StreamReads* reads = nullptr, bool backfill_identity = false);

// Backfills `identity.json` (sampled hash, reference video fingerprint, and
// newly confirmed paths/remuxes) for an existing saved comparison. Called after
// displaying loaded scores so UI startup isn't delayed.
void record_saved_files(const std::filesystem::path& base, const std::filesystem::path& source,
                        const std::filesystem::path& distorted, const ComparisonRecipe& recipe,
                        StreamReads* reads = nullptr);

// Excludes `identity.json` when computing a comparison's last-saved timestamp
// so background fingerprint updates do not bump old comparisons to the top.
inline bool dates_saved_comparison(std::string_view file_name) { return file_name != "identity.json"; }

// Deliver the comparison as soon as available, then look for other displays in those same folders.
// A present but empty list clears an earlier notification, even when the primary scores were absent.
std::optional<OtherCvvdpScores> lookup_with_displays(
    const std::filesystem::path& base, const std::filesystem::path& source, const std::filesystem::path& distorted,
    const AnalysisRequest& request, const std::vector<MetricRequestSpec>& supplemental = {},
    const std::set<std::string>& not_from_other_recipes = {}, StreamReads* reads = nullptr,
    const std::function<void(CachedComparison&&)>& primary = {});

// Deletes saved score files answering `specs` (including compatible aliases and
// both CPU/GPU perceptual copies) and removes the folder if empty. Returns
// deleted file count; throws std::runtime_error if context.json is unreadable.
int clear_metrics(const std::filesystem::path& base, const std::filesystem::path& source,
                  const std::filesystem::path& distorted, const ComparisonRecipe& recipe,
                  const std::vector<MetricRequestSpec>& specs);

// Removes score files in `written` whose values match invalidated `scores`
// (leaving untouched files overwritten by another process or backing other
// metrics). Returns any files that could not be removed or read.
WrittenScores withdraw_scores(const MetricResultSet& scores, const WrittenScores& written);

// Returns a staleness-detection token combining file identities, recipe, test
// fps, and metric specs so the UI discards out-of-date async cache lookups.
std::string lookup_token(const std::filesystem::path& source, const std::filesystem::path& distorted,
                         const AnalysisRequest& request);

// Raw saved metric loaded directly from an `.npz` file (for Saved Results
// browsing), flagged `outdated` if current validity rules would reject it.
struct SavedScore {
    MetricResult metric;
    bool outdated = false;
};
std::optional<SavedScore> read_saved_score(const std::filesystem::path& file);
using SavedScoreReader = std::function<std::optional<SavedScore>(const std::filesystem::path&)>;
// For one sequential comparison load. Reuses the current folder's video facts across score files.
SavedScoreReader saved_score_reader();

// Loads comparison metadata (without scores) and label from `folder/context.json`,
// or std::nullopt if missing or unreadable.
std::optional<std::pair<ComparisonResult, std::string>> saved_comparison(const std::filesystem::path& folder);

// Reads the recorded sampled_file_hash from `folder/identity.json` (key for
// bitrate_store.h), or "" if absent.
std::string saved_content_hash(const std::filesystem::path& folder, bool reference);
// Confirms whether `file` (matching the recorded sampled hash) is the original
// video via recorded path/mtime, full-stream fingerprint, or size+mtime.
// Returns std::nullopt if inconclusive (used by Relocate files).
std::optional<bool> saved_file_confirmed(const std::filesystem::path& folder, bool reference,
                                         const std::filesystem::path& file, const CancelToken& cancel = {});
// Sampled content hash plus recorded/confirmed file_identity strings from `identity.json`.
struct SavedVideoIdentity {
    std::string content_hash;
    std::vector<std::string> files;
};
SavedVideoIdentity saved_video_identity(const std::filesystem::path& folder, bool reference);

// Looks up saved BitrateStats (bitrate_store.h) for a comparison's reference
// or test video without reading the media file; `known` memoizes repeated lookups.
std::optional<BitrateStats> saved_bitrate_stats(const std::filesystem::path& base, const std::filesystem::path& folder,
                                                bool reference, SavedBitrateStats* known = nullptr);

// Returns true if `path` matches the file recorded in `folder/identity.json`
// (or exists on disk when no identity was recorded).
bool saved_file_at(const std::filesystem::path& folder, bool reference, const std::filesystem::path& path);

// Aggregate cache size and per-comparison timestamp/size listing (newest first)
// for Settings storage management and date-based cleanup.
struct CacheSummary {
    struct Comparison {
        std::filesystem::path folder;
        std::chrono::system_clock::time_point saved;
        std::uintmax_t bytes = 0;
    };
    std::uintmax_t bytes = 0;
    std::vector<Comparison> saved;  // newest first
};
// Scans `base` for CacheSummary; aborts early if `stopped()` returns true.
CacheSummary cache_summary(const std::filesystem::path& base, const std::function<bool()>& stopped = {});

// Returns true if `folder`'s reference file is still present and unchanged at
// its saved path (checked by identity or sampled hash).
bool reference_where_saved(const std::filesystem::path& folder);

// Same check using pre-loaded index fields (`saved_index.h`).
bool reference_still_there(const std::filesystem::path& source, const std::string& recorded,
                           const std::string& sampled);

// Outcome of clearing saved comparisons.
struct ClearedResults {
    int removed = 0;
    std::vector<std::filesystem::path> failed;
};

// Deletes all saved comparisons under `base/v2` and unreferenced bitrate cache
// entries, leaving any locked comparisons intact.
ClearedResults clear_saved_results(const std::filesystem::path& base);

}  // namespace vml
