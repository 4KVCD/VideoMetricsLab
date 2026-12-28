// Coordinates all main-window export entry points (tab-bar Export panel,
// Videos quick-save/context menus, Saved Results exports, and post-run
// automatic exports) and delegates archive/file writing to `Exports`.
// Exports that need bitrate graphs wait automatically until the Bitrate tab
// finishes scanning (export_queue.h).
#pragma once

#include <QObject>
#include <QString>

#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <set>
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
    // Dependencies injected by MainWindow.
    struct Window {
        QWidget& window;        // parent for ExportPanel
        const RowsModel& rows;  // test-video rows and reference
        Settings& settings;     // export_dir and export-include checkboxes
        Exports& exports;
        Dialogs& dialogs;       // reference so unit tests can stub dialogs
        GraphPanel& graph;
        SavedResultsPanel& saved_results;
        BitratePanel& bitrate;
        QTabWidget& tabs;
        FillColumnTable& table;
        QPushButton& export_button;
        // True when all requested metrics on a row either scored or failed.
        std::function<bool(const RowData&, const std::vector<std::string>& failed)> settled;
        // Reconstructs RunFacts for a row populated from cached saved scores.
        std::function<std::shared_ptr<const RunFacts>(const RowData&, const ComparisonResult&)> saved_facts;
        std::function<MachineFacts()> machine;
        std::function<void()> settings_changed;
    };

    explicit WindowExports(Window window);

    // Builds a BundleVideo for `row_data` if it is a settled, exportable run.
    std::optional<BundleVideo> scored_video(const RowData& row_data) const;
    // Resolve selected graph identities against settled Videos rows at click time.
    std::vector<BundleVideo> graph_videos(const std::vector<std::string>& identities) const;
    void export_graph(const std::vector<std::string>& identities,
                      const std::optional<std::filesystem::path>& folder = std::nullopt);
    // Exports loaded comparisons from the Saved Results tab.
    void export_saved_results(SavedResultsPanel::Export kind, const std::vector<LoadedSavedResult>& results);
    // Populates the Videos card's quick-save menu (JSON, CSV, run file, etc.).
    void fill_videos_quick_menu(QMenu& menu);
    // Returns Videos-tab rows targeted by Export menus: selected exportable rows,
    // or all exportable rows when nothing is selected.
    std::vector<int> export_menu_rows() const;
    // Exports an archive for the active menu rows (or all videos if none selected)
    // to `folder` or via save dialog.
    void export_rows(const std::optional<std::filesystem::path>& folder = std::nullopt);
    // Exports active menu rows in a single format (`kind`).
    void export_rows_as(SavedResultsPanel::Export kind);
    // One-click quick-save of results (JSON/CSV) for active menu rows, plus label text.
    void save_rows_results();
    QString rows_save_text() const;
    // Exports an archive for a single Videos-tab `row`.
    void export_this_video(int row, const std::optional<std::filesystem::path>& folder = std::nullopt);
    // Lazily creates and opens the tab-bar ExportPanel under `export_button`.
    void open_panel();
    // Runs Settings > Storage > After each run automatic export for a finished row.
    void export_automatically(const RowData& row_data);
    // Prepares a results document for Saved Results entries off the UI thread.
    PrepareDocument saved_document(const std::vector<LoadedSavedResult>& results) const;
    // Resolves bitrate stats for reports: saved-comparison cache, else Bitrate tab,
    // else stats embedded in the ComparisonResult.
    std::optional<BitrateStats> bitrate_stats_of(const std::filesystem::path& file, bool reference,
                                                 const ComparisonResult& result,
                                                 const std::optional<std::filesystem::path>& saved_folder) const;

    // ExportPanel::Host interface.
    ExportPanel::Videos videos() const override;
    std::vector<std::pair<QString, QString>> rule_choices() const override;
    QString rule_choice() const override;
    void pick_rules(const QString& choice) override;
    QString folder() const override;
    void change_folder() override;
    void choices_changed() override;
    void export_videos(bool selection) override;

private:
    // Weak-segment rules from the active Settings profile.
    SegmentRules saved_weak_rules() const;
    // Builds a BundleVideo for a finished (non-partial, non-companion-display) row.
    std::optional<BundleVideo> exportable_video(const RowData& row_data) const;
    bool rows_selected() const;
    std::set<int> selected_table_rows() const;
    // Exports an archive for the settled subset of `rows`.
    void export_rows_of(const std::vector<int>& rows, const std::optional<std::filesystem::path>& folder,
                        bool automatic = false);
    void export_selection(std::vector<BundleVideo> videos, const std::optional<std::filesystem::path>& folder,
                          bool automatic);
    // Exports an archive of all scored videos in the current session.
    void export_all_videos(const std::optional<std::filesystem::path>& folder = std::nullopt);
    // Exports an archive of selected Saved Results comparisons.
    void export_saved_contents(const std::vector<LoadedSavedResult>& results,
                               const std::optional<std::filesystem::path>& folder = std::nullopt);
    // Only full-session reports include graph-only results and orphan display rows.
    std::vector<ExportedRun> exported_runs(const std::set<const ComparisonResult*>* chosen = nullptr) const;
    std::vector<ExportedRun> runs_of(const std::vector<int>& rows) const;
    // Prepares a results document for `runs` off the UI thread.
    PrepareDocument runs_document(std::vector<ExportedRun> runs) const;
    PrepareDocument saved_document(const std::vector<LoadedSavedResult>& results, bool shared_reference) const;
    BitrateLookup bitrate_lookup() const;

    Window window_;
    ExportPanel* export_panel_ = nullptr;  // lazily created in open_panel()
    // Session-scoped cache of bitrate stats loaded from saved comparison folders.
    mutable SavedBitrateStats saved_bitrate_stats_;
};

}  // namespace vml::app
