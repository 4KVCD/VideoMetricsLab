// Results export helpers shared by the Videos tab, Metric Graphs, and Saved Results.
// Produces JSON/CSV summary documents matching the CLI --json schema (results_summary.h),
// score summaries, per-frame scores, worst-frame reports, and weak-segment reports.
#pragma once

#include <QString>

#include <nlohmann/json.hpp>

#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "graph_bundle.h"
#include "vml/results.h"
#include "vml/run_record.h"
#include "vml/settings.h"
#include "vml/video.h"
#include "vml/weak_frames.h"

class QAction;
class QMenu;

namespace vml::app {

struct Dialogs;

// CVVDP result on an additional display preset for a run, with its run facts and cache flag.
struct ExportedDisplay {
    std::string name;
    std::shared_ptr<const ComparisonResult> result;
    std::shared_ptr<const RunFacts> facts{};
    std::optional<bool> from_saved_scores{};
};

// A scored run prepared for export, including its display label, metric failures,
// CVVDP display presets, provenance metadata, companion-row source file (`variant_of`),
// and saved-comparison folder when exported from Saved Results.
struct ExportedRun {
    std::shared_ptr<const ComparisonResult> result;
    QString label;
    std::map<std::string, QString> failures{};
    std::string cvvdp_display{};
    std::vector<ExportedDisplay> other_displays{};
    std::shared_ptr<const RunFacts> facts{};
    std::shared_ptr<const RunRecord> record{};
    std::optional<std::filesystem::path> variant_of{};
    std::optional<bool> from_saved_scores{};
    // Folder of the saved comparison (Saved Results), or nullopt for Videos-tab rows.
    std::optional<std::filesystem::path> saved_folder{};
};

// Looks up bitrate statistics for `file` (either the reference or test video of `result`,
// optionally scoped to a Saved Results folder). Returns nullopt if unavailable.
using BitrateLookup = std::function<std::optional<BitrateStats>(
    const std::filesystem::path& file, bool reference, const ComparisonResult& result,
    const std::optional<std::filesystem::path>& saved_folder)>;

// Returns the test video file whose bitrate applies to `result` (using `variant_of` for
// companion rows), or nullopt for resolution tests which have no standalone test file.
std::optional<std::filesystem::path> bitrate_file(const ComparisonResult& result,
                                                  const std::optional<std::filesystem::path>& variant_of = {});
// Returns the deduplicated list of reference and test files whose bitrates an export needs.
std::vector<std::filesystem::path> bitrate_files_of(
    const std::vector<std::pair<const ComparisonResult*, std::optional<std::filesystem::path>>>& results);
// Returns bitrate statistics for the `video`-th entry's reference or test file.
using VideoBitrate = std::function<std::optional<BitrateStats>(std::size_t video, bool reference)>;

// Captures the arguments for a single BitrateLookup call.
struct BitrateQuery {
    std::filesystem::path file;
    bool reference = false;
    const ComparisonResult* result = nullptr;
    std::optional<std::filesystem::path> saved_folder{};
};
// Invokes `bitrate` with `query`.
std::optional<BitrateStats> looked_up(const BitrateLookup& bitrate, const BitrateQuery& query);
// Bitrate queries for a comparison's test video (nullopt for resolution tests) and reference.
struct VideoQueries {
    std::optional<BitrateQuery> test;
    BitrateQuery reference;
};
VideoQueries video_queries(const ComparisonResult& result, const std::optional<std::filesystem::path>& test_file,
                           const std::optional<std::filesystem::path>& saved_folder);
// Evaluates `queries` against `live` on the UI thread now and returns a thread-safe
// lookup backed by those cached answers for use on background export threads.
// Logs an error and returns nullopt if an unqueried key is requested later.
BitrateLookup frozen_bitrate(const BitrateLookup& live, const std::vector<BitrateQuery>& queries);

// Builds the combined JSON results document for `runs` against `reference`, including
// aggregated run/machine metadata and any available bitrate statistics.
nlohmann::ordered_json export_document(const std::optional<VideoInfo>& reference, const std::vector<ExportedRun>& runs,
                                       const MachineFacts& machine, const BitrateLookup& bitrate = {});
// Returns all BitrateQueries that export_document() will perform for `reference` and `runs`.
std::vector<BitrateQuery> document_lookups(const std::optional<VideoInfo>& reference,
                                           const std::vector<ExportedRun>& runs);

// Two-stage document builder: PrepareDocument snapshots UI-thread state (bitrates, machine
// facts) and returns a thread-safe MakeDocument closure that serializes the JSON off-thread.
using MakeDocument = std::function<nlohmann::ordered_json()>;
using PrepareDocument = std::function<MakeDocument()>;
// Returns a PrepareDocument closure for export_document(reference, runs, ...).
PrepareDocument document_preparer(std::optional<VideoInfo> reference, std::vector<ExportedRun> runs,
                                  std::function<MachineFacts()> machine, BitrateLookup bitrate);

// Formats the selected export items as a localized list (e.g. "results, graphs and weak segments").
QString export_contents(const std::vector<std::string>& items);

// Formats the context-menu export action label for `scope` and `items`.
enum class ExportScope { this_video, all_videos, selected_videos };
QString export_action_text(ExportScope scope, const std::vector<std::string>& items);

// Returns the localized display name for an export_item_keys key (e.g. "Results", "Graphs").
QString export_item_title(const std::string& key);

// Localized messages explaining why an export action is unavailable.
QString nothing_scored_text();
QString one_reference_text();

// Returns a fallback starting WeakCondition when none of `rules`' conditions match any
// scored metric in `results` (preferring Settings::graph_metric, else the first scored metric).
std::optional<WeakCondition> report_starting_condition(const Settings& settings, const SegmentRules& rules,
                                                       const std::vector<const ComparisonResult*>& results);
// Formats the info notice shown when an export falls back to `condition`.
QString starting_condition_text(const QString& name, const WeakCondition& condition);

// Returns true if a run is ready to export: every requested metric either succeeded (`kept`)
// or failed (`failed`), and at least one requested metric succeeded.
bool settled_for_export(const std::vector<std::string>& requested, const std::vector<std::string>& kept,
                        const std::vector<std::string>& failed);

// Writes `files` directly into `folder` without overwriting existing files (numbering the
// whole batch consistently on collision via unique_output_names). Throws std::runtime_error on I/O failure.
std::vector<std::filesystem::path> write_loose_export(const std::filesystem::path& folder,
                                                      const std::vector<BundleFile>& files);

// Organizes multi-video archive entries into per-video "<name>/" subfolders while keeping
// shared files (`shared` stems and "All test videos - ...") at the archive root.
// Matches `names` longest-first so "a - b" is not misattributed to "a".
std::vector<BundleFile> in_video_folders(std::vector<BundleFile> files, const std::vector<QString>& names,
                                         const std::vector<std::string>& shared);

// Describes one score-summary output file: its filename stem and the indices of videos
// included in it. Multi-reference exports produce one file per unique reference.
struct SummaryFile {
    std::string stem;
    std::vector<std::size_t> videos;
};
std::vector<SummaryFile> score_summary_files(const std::vector<BundleVideo>& videos,
                                             const std::filesystem::path& reference, const QString& name);

// Returns the filename stems of root-level shared files in an export archive
// (results, score summaries, and weak segments).
std::vector<std::string> shared_stems(const QString& name, const std::vector<BundleVideo>& videos = {},
                                      const std::filesystem::path& reference = {});

// Deferred per-frame / worst-frame export specification built on the background write queue
// (serializing long videos' frame tables can take ~1 s and should not block the UI or run
// before the user confirms the save dialog).
// - Per-frame scores (worst_dips == 0): appends "<stem>.json" / "<stem>.csv".
// - Worst frames (worst_dips > 0): fills pre-reserved slots at json_at / csv_at to preserve order.
struct FrameFiles {
    std::shared_ptr<const ComparisonResult> result;
    std::string stem;
    bool json = false;
    bool csv = false;
    std::size_t worst_dips = 0;
    std::size_t json_at = 0;
    std::size_t csv_at = 0;
};
// Materializes all deferred `frames` entries into `files`.
std::vector<BundleFile> made_files(std::vector<BundleFile> files, const std::vector<FrameFiles>& frames);

// Builds all non-graph export files (results, score summaries, weak segments) according to
// `settings` and queues per-frame / worst-frame files in `frames` for deferred serialization.
// Sets `taken` if weak segments had to fall back to a default starting condition.
std::vector<BundleFile> export_files(const Settings& settings, const std::vector<BundleVideo>& videos,
                                     const std::filesystem::path& reference,
                                     const std::function<nlohmann::ordered_json()>& document, const SegmentRules& rules,
                                     bool several, const QString& name, std::vector<FrameFiles>& frames,
                                     std::optional<WeakCondition>& taken, const VideoBitrate& bitrate = {});

// Returns true if export_files() will emit a results or score-summary report (which needs bitrate data).
bool export_files_report(const Settings& settings, const std::vector<BundleVideo>& videos);

// Returns the fallback weak-segment condition export_files() would use, or nullopt if none is needed.
std::optional<WeakCondition> export_files_condition(const Settings& settings, const std::vector<BundleVideo>& videos,
                                                    const SegmentRules& rules);

}  // namespace vml::app
