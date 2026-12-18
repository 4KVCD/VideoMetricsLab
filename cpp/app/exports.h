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

// One comparison an Export menu's kind exports (Exports::export_as).
struct ExportItem {
    BundleVideo video;
    // Its reference: the Videos tab's, or the one a saved comparison names.
    std::filesystem::path reference;
    // Saved Results' only: when each metric's score was saved (the score
    // summary's "saved" column), and the comparison's folder (the graphs'
    // saved bitrates).
    std::map<std::string, std::chrono::system_clock::time_point> saved{};
    std::optional<std::filesystem::path> saved_folder{};
};

// What an Export menu's kind exports, from the Videos table or Saved Results.
struct ExportSet {
    std::vector<ExportItem> items;
    // The results document (export_document): made only for the results
    // kinds, off the window's thread.
    PrepareDocument document;
    // The weak segments' rules: the Videos table's are the profile in use,
    // Saved Results' the one picked there.
    SegmentRules rules;
};

class Exports {
public:
    struct Parts {
        const Settings& settings;
        Dialogs& dialogs;
        FileWrites& writes;
        ExportIndicator& indicator;
        // Hands a graph export to the window's ExportQueue, which waits for
        // the files' bitrates: called only as an export is made, after the
        // window is built.
        std::function<void(PendingBundle)> queue_bundle;
        // The files' bitrate statistics the reports carry, and an export of
        // them run once the files' bitrate is read (ExportQueue::when_read).
        BitrateLookup bitrate{};
        // Whether it waits.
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
    // A file's bytes for the path chosen, made on the write queue's thread.
    using MakeBytes = std::function<std::string(const QString& path)>;
    // Asks where a file goes (`title`, `suggested`, `filter`), then writes the
    // bytes of what `prepare` gives, prepared on the window's thread once the
    // bitrate of `files` is read (when_read): nothing made on Cancel.
    // `note`: said with the file (submit's).
    void save_text_file(const QString& title, const QString& suggested, const QString& filter,
                        std::function<MakeBytes()> prepare, const QString& note = {},
                        std::vector<std::filesystem::path> files = {});
    // Runs `then` once the bitrate of `files` is read (Parts' when_read),
    // the indicator saying "Saving..." while it waits unless `quiet` (the
    // after-run export, which says only a failure).
    void when_read(std::vector<std::filesystem::path> files, std::function<void()> then, bool quiet = false);
    // A save button's `files` saved into the export folder (quick_saves),
    // the indicator saying how it went; with none (every Quick saves format
    // unticked while when_read waited), its "Saving..." goes.
    void quick_save(std::vector<QuickFile> files);
    // `write`s `plan`'s files once its results' files' bitrate is read
    // (when_read), given what makes them: prepared then by its `prepare`,
    // where it has one. `automatic`: the after-run export, quiet while it
    // waits.
    void when_ready(Plan plan, bool automatic, std::function<void(MakeFiles make, const QString& note)> write);
    // Writes each result's per-frame scores, JSON or CSV, into a folder the
    // user picks, each file named after its label.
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

// An export that cannot be made: said on the indicator, as one that failed,
// not in a window.
ExportOutcome refused_export(const QString& why);
// Whether the comparisons are all of the first one's reference.
bool one_reference(const std::vector<LoadedSavedResult>& results);
// Saved Results' comparisons as an Export menu's items, in their order.
std::vector<ExportItem> saved_export_items(const std::vector<LoadedSavedResult>& results);
// Their results document (export_document, as document_preparer makes it):
// an entry each, and the reference's facts where they have one reference.
PrepareDocument saved_results_document(const std::vector<LoadedSavedResult>& results,
                                       std::function<MachineFacts()> machine, BitrateLookup bitrate);
// The files whose bitrate an export of `items` reports (bitrate_files_of).
std::vector<std::filesystem::path> bitrate_files_of(const std::vector<ExportItem>& items);
// The score summary's entries of `items` (score_summary.h); `presets_json`
// names CVVDP's displays; each file's bitrate statistics as `bitrate` finds them.
std::vector<ScoreSummaryEntry> summary_entries(const std::vector<ExportItem>& items, const std::string& presets_json,
                                               const BitrateLookup& bitrate = {});
// The look-ups summary_entries makes of `items`.
std::vector<BitrateQuery> summary_lookups(const std::vector<ExportItem>& items);
// Whether Settings' Exports include ticks what needs one reference: the
// graphs or the weak segments.
bool needs_one_reference(const Settings& settings);
// The bytes of Export results' file (export_document) and of the score
// summary's, as JSON or CSV.
std::string results_bytes(const nlohmann::ordered_json& document, bool csv);
std::string summary_bytes(const std::vector<ScoreSummaryEntry>& entries, const std::vector<std::string>& columns,
                          bool csv);
// The file dialogs' filter for run files (.metrics.json), to open or save.
QString run_file_filter();

}  // namespace vml::app
