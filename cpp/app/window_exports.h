// What the window's exports export (exports.h writes them): Export > Graphs
// as ZIP, the tab bar's Export panel, a scored video's results with or
// without its graphs from its right-click menu, the Videos table's and Saved
// Results' Export menus, and Settings' export of each video's results and
// graphs after its run. The bitrate graphs need the files' bitrate, which the
// Bitrate tab reads after each run: an export made before it is read waits
// for it, and says so (export_queue.h).
#pragma once

#include <QObject>
#include <QString>

#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "export_panel.h"
#include "graph_bundle.h"
#include "results_export.h"
#include "rows_model.h"
#include "saved_results_panel.h"
#include "vml/bitrate_stats.h"
#include "vml/settings.h"
#include "vml/weak_frames.h"

class QMenu;
class QPushButton;
class QTabWidget;

namespace vml::app {

class BitratePanel;
class Exports;
class FillColumnTable;
class GraphPanel;
struct Dialogs;

class WindowExports : public QObject, public ExportPanel::Host {
public:
    // What the exports need of their window.
    struct Window {
        QWidget& window;        // the Export panel's parent
        const RowsModel& rows;  // the Videos list, in the table's order, and its reference
        Settings& settings;     // export_dir (the Export panel's Change...), what exports include
        Exports& exports;
        Dialogs& dialogs;  // a reference: the tests answer the dialogs
        GraphPanel& graph;
        SavedResultsPanel& saved_results;
        BitratePanel& bitrate;
        QTabWidget& tabs;
        FillColumnTable& table;  // the Videos table, its selection
        QPushButton& export_button;
        // Whether a row's ticked metrics are all scored, or failed on the run
        // (`failed`): settled_for_export over the window's requested metrics.
        std::function<bool(const RowData&, const std::vector<std::string>& failed)> settled;
        // A row's facts as its saved scores answered it (MainWindow::saved_facts).
        std::function<std::shared_ptr<const RunFacts>(const RowData&, const ComparisonResult&)> saved_facts;
        std::function<MachineFacts()> machine;                          // MainWindow::current_machine
        std::function<std::optional<int>(const RowData*)> row_index_of;  // its row now, if still listed
        std::function<void()> settings_changed;                         // saves them (MainWindow::settings_changed)
    };

    explicit WindowExports(Window window);

    // The scored test videos of the reference the Videos tab compares with,
    // in its order; a row's, when it is one of them.
    std::optional<BundleVideo> scored_video(const RowData& row_data) const;
    // The row whose scored video (scored_video) is Metric Graphs' line
    // `identity`; none for a line of a saved run loaded, or of a row whose
    // result is not one to export.
    std::optional<int> row_of_graph(const std::string& identity) const;
    // The Saved results tab's exports of the comparisons it read.
    void export_saved_results(SavedResultsPanel::Export kind, const std::vector<LoadedSavedResult>& results);
    // The Videos card's save button's Save as...: each kind on its own, of the
    // rows export_menu_rows gives.
    void fill_videos_quick_menu(QMenu& menu);
    // The rows the Videos tab's Export menu acts on: the selected rows with
    // a finished run (exportable_video), else, with none selected, every one.
    std::vector<int> export_menu_rows() const;
    // The archive of the rows (export_menu_rows) as they are now, those with
    // every ticked metric scored (or failed on the run, scored_video): this
    // video's, the selected ones', or all the videos' (export_all_videos)
    // with none selected. Into `folder` (the Export panel's), or where a
    // dialog asks.
    void export_rows(const std::optional<std::filesystem::path>& folder = std::nullopt);
    // The menu's export of one kind, of its rows as they are now.
    void export_rows_as(SavedResultsPanel::Export kind);
    // The Videos card's save button: the selected rows' results (else every
    // scored row's), what it would save, and why it cannot.
    void save_rows_results();
    QString rows_save_text() const;
    // The archive of the video of `row`: into `folder`, or where a dialog
    // asks.
    void export_this_video(int row, const std::optional<std::filesystem::path>& folder = std::nullopt);
    // The tab bar's Export panel (export_panel.h), made at its first opening,
    // its questions answered as the tab open has them, opened under the
    // Export button.
    void open_panel();
    // Settings > Storage > After each run, for a video just scored: what
    // Exports include, next to it or in the export folder.
    void export_automatically(const RowData& row_data);
    // Saved Results' `results`' (saved_results_document).
    PrepareDocument saved_document(const std::vector<LoadedSavedResult>& results) const;
    // A file's bitrate statistics for the reports (BitrateLookup): a saved
    // comparison's as its bitrate was saved with it, else as the Bitrate tab
    // has read the file, else as a run file recorded them.
    std::optional<BitrateStats> bitrate_stats_of(const std::filesystem::path& file, bool reference,
                                                 const ComparisonResult& result,
                                                 const std::optional<std::filesystem::path>& saved_folder) const;

    // ExportPanel::Host.
    ExportPanel::Videos videos() const override;
    std::vector<std::pair<QString, QString>> rule_choices() const override;
    QString rule_choice() const override;
    void pick_rules(const QString& choice) override;
    QString folder() const override;
    void change_folder() override;
    void choices_changed() override;
    void export_videos(bool selection) override;

private:
    std::vector<BundleVideo> scored_videos() const;
    // The rows of Metric Graphs' selected lines (row_of_graph), in its order.
    std::vector<int> graph_selection_rows() const;
    // The rules of the weak segment profile in use (Settings > Weak segments).
    SegmentRules saved_weak_rules() const;
    // The rules the archive finds weak segments by: the Export panel's
    // Weak segments by (the profile in use until another is picked).
    SegmentRules archive_rules() const;
    // A row's video for the Videos tab's Export menu: a finished run of the
    // reference's, as scored_video, whatever metrics are ticked.
    std::optional<BundleVideo> exportable_video(const RowData& row_data) const;
    // Whether rows are selected in the Videos table.
    bool rows_selected() const;
    // The archive of `rows` (Videos table rows), those scored: one's alone,
    // several's together.
    void export_rows_of(std::vector<int> rows, const std::optional<std::filesystem::path>& folder);
    // The archive of all the videos (the Videos tab's run, every video
    // Export results lists): into `folder`, or where a dialog asks.
    void export_all_videos(const std::optional<std::filesystem::path>& folder = std::nullopt);
    // The Saved results tab's: the comparisons selected.
    void export_saved_contents(const std::vector<LoadedSavedResult>& results,
                               const std::optional<std::filesystem::path>& folder = std::nullopt);
    // What Export results saves (the rows' runs, then Metric Graphs' others).
    std::vector<ExportedRun> exported_runs() const;
    // Export results' entries of `rows` (exported_runs).
    std::vector<ExportedRun> runs_of(const std::vector<int>& rows) const;
    // The results document of `runs` with the Videos tab's reference, made
    // off the window's thread (document_preparer).
    PrepareDocument runs_document(std::vector<ExportedRun> runs) const;
    BitrateLookup bitrate_lookup() const;

    Window window_;
    // The tab bar's Export panel, made at its first opening (open_panel).
    ExportPanel* export_panel_ = nullptr;
    // The saved bitrates' statistics loaded for the reports, by content
    // (saved_bitrate_stats): a reference of many saved comparisons is read
    // once. Kept for the session: a file's content has the same bitrate.
    mutable SavedBitrateStats saved_bitrate_stats_;
};

}  // namespace vml::app
