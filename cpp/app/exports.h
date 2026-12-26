// Orchestrates file and archive exports from chosen comparison items: prompts for paths, waits
// for bitrate data when needed, builds files on FileWrites' background thread, and reports status
// to ExportIndicator without modal completion dialogs.
#pragma once

#include <QString>

#include <chrono>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "export_indicator.h"
#include "export_queue.h"
#include "graph_bundle.h"
#include "quick_save.h"
#include "results_export.h"
#include "saved_results_panel.h"
#include "vml/run_record.h"
#include "vml/score_summary.h"
#include "vml/weak_frames.h"

namespace vml {
struct Settings;
}  // namespace vml

namespace vml::app {

class FileWrites;
struct Dialogs;

// One comparison entry passed to Exports::export_as().
struct ExportItem {
    BundleVideo video;
    // Reference video path (from the Videos tab or the saved comparison record).
    std::filesystem::path reference;
    // Populated for Saved Results exports: per-metric save timestamps (for the "saved" column)
    // and the comparison folder (for looking up cached bitrates).
    std::map<std::string, std::chrono::system_clock::time_point> saved{};
    std::optional<std::filesystem::path> saved_folder{};
};

// Collection of items and metadata exported from the Videos table or Saved Results.
struct ExportSet {
    std::vector<ExportItem> items;
    // Builds the results JSON/CSV document off the GUI thread (used for results exports only).
    PrepareDocument document;
    // Weak-segment rules (active profile on the Videos tab, or selected profile in Saved Results).
    SegmentRules rules;
};

class Exports {
public:
    struct Parts {
        const Settings& settings;
        Dialogs& dialogs;
        FileWrites& writes;
        ExportIndicator& indicator;
        // Submits a graph export bundle to MainWindow's ExportQueue (waits for bitrate scans).
        std::function<void(PendingBundle)> queue_bundle;
        // Looks up per-file bitrate statistics for exported reports.
        BitrateLookup bitrate{};
        // Defers a callback until BitratePanel finishes scanning the given files; returns true if deferred.
        std::function<bool(std::vector<std::filesystem::path>, std::function<void()>)> when_read{};
    };
    explicit Exports(Parts parts);

    // Reports outcome to the indicator and logs failures.
    void report(const ExportOutcome& outcome, bool begun_before = false);
    // Runs `write` on FileWrites and reports result to ExportIndicator (`quiet`: silent on success
    // unless `note`/`lacking` is set; `begun_before`: preserves newer failures on the indicator).
    void submit(const QString& description, std::function<QStringList()> write, bool quiet = false,
                const QString& note = {}, const QString& lacking = {}, bool begun_before = false);
    // Returns a QuickSaves helper bound to current export folder, quick formats, and FileWrites.
    QuickSaves quick_saves();

    void quick_save_results(PrepareDocument document, std::vector<std::filesystem::path> files, const QString& name);
    void quick_save_score_summary(std::vector<ExportItem> items, const QString& name);
    void save_run_files(const std::vector<ExportItem>& items);

    // Prepared export contents based on Settings' Exports include (files, per-frame writers, graphs).
    struct Plan {
        std::vector<BundleVideo> videos;
        std::filesystem::path reference;
        std::vector<BundleFile> files;
        std::vector<FrameFiles> frames;
        bool graphs = false;
        bool several = false;
        QString name;
        SavedBitrates saved_bitrate{};
        QString note{};
        std::vector<std::filesystem::path> bitrate_files{};
        PrepareFiles prepare{};
    };
    Plan plan(std::vector<BundleVideo> videos, const std::filesystem::path& reference,
              const PrepareDocument& document, const SegmentRules& rules, bool several,
              const QString& name, std::vector<std::optional<std::filesystem::path>> saved_folders = {});
    // Writes `plan` as a zip or loose files (prompting if `folder` is empty; numbering if given).
    void save(Plan plan, const std::optional<std::filesystem::path>& folder, bool automatic = false);
    // Resolves saved bitrates for saved-comparison videos whose files on disk moved or changed.
    SavedBitrates saved_bitrates(std::vector<BundleVideo>& videos, const std::vector<std::filesystem::path>& folders,
                                 const std::filesystem::path& reference) const;

    // Handles a specific Export menu action (all kinds except Export::contents).
    void export_as(SavedResultsPanel::Export kind, const ExportSet& set);

private:
    // Generates file bytes for the chosen output path on the background write thread.
    using MakeBytes = std::function<std::string(const QString& path)>;
    // Prompts for an output path, waits for bitrate scans on `files` if needed, then writes
    // the bytes returned by `prepare` (no-op if cancelled).
    void save_text_file(const QString& title, const QString& suggested, const QString& filter,
                        std::function<MakeBytes()> prepare, const QString& note = {},
                        std::vector<std::filesystem::path> files = {});
    // Runs `then` once bitrate scans for `files` complete, showing "Saving..." unless `quiet`
    // (used for automatic after-run exports, which only report failures).
    void when_read(std::vector<std::filesystem::path> files, std::function<void()> then, bool quiet = false);
    // Saves `files` into the export folder via quick_saves(); clears "Saving..." if `files` is empty
    // (e.g., all Quick Save formats were unchecked while waiting).
    void quick_save(std::vector<QuickFile> files);
    // Waits for `plan`'s bitrate scans to finish, prepares its files, and invokes `write`.
    void when_ready(Plan plan, bool automatic, std::function<void(MakeFiles make, const QString& note)> write);
    // Writes per-frame JSON or CSV score files for each result into a user-chosen folder.
    void save_per_frame_files(const std::vector<std::pair<std::shared_ptr<const ComparisonResult>, QString>>& results,
                              bool json);

    const Settings& settings_;
    Dialogs& dialogs_;
    FileWrites& writes_;
    ExportIndicator& indicator_;
    std::function<void(PendingBundle)> queue_bundle_;
    BitrateLookup bitrate_;
    std::function<bool(std::vector<std::filesystem::path>, std::function<void()>)> when_read_;
};

// Returns a failed ExportOutcome displayed on ExportIndicator (without a modal dialog).
ExportOutcome refused_export(const QString& why);
// Returns true if every comparison in `results` shares the same reference video.
bool one_reference(const std::vector<LoadedSavedResult>& results);
// Converts Saved Results entries into ExportItems preserving their order.
std::vector<ExportItem> saved_export_items(const std::vector<LoadedSavedResult>& results);
// Builds a PrepareDocument for Saved Results entries (including reference metadata when all share one reference).
PrepareDocument saved_results_document(const std::vector<LoadedSavedResult>& results,
                                       std::function<MachineFacts()> machine, BitrateLookup bitrate);
// Returns the video file paths whose bitrates are needed to export `items`.
std::vector<std::filesystem::path> bitrate_files_of(const std::vector<ExportItem>& items);
// Builds score-summary rows for `items`, resolving CVVDP display names from `presets_json` and bitrates via `bitrate`.
std::vector<ScoreSummaryEntry> summary_entries(const std::vector<ExportItem>& items, const std::string& presets_json,
                                               const BitrateLookup& bitrate = {});
// Returns the bitrate lookup queries needed by summary_entries() for `items`.
std::vector<BitrateQuery> summary_lookups(const std::vector<ExportItem>& items);
// Returns true if Settings > Exports include selects graphs or weak segments (which require a single reference).
bool needs_one_reference(const Settings& settings);
// Serializes an export results document or score summary table to JSON or CSV bytes.
std::string results_bytes(const nlohmann::ordered_json& document, bool csv);
std::string summary_bytes(const std::vector<ScoreSummaryEntry>& entries, const std::vector<std::string>& columns,
                          bool csv);
// File dialog filter string for opening or saving run files (.metrics.json).
QString run_file_filter();

}  // namespace vml::app
