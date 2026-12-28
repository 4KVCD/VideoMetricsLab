// Saved Results tab: lists cached comparisons (saved_results.h), displays the selected
// comparison's scores as cards with an info popup (SavedScoresPanel), and supports
// opening in Metric Graphs, exporting, relocating files, auditing, and deleting.
// Column widths and visibility are persisted in Settings.
#pragma once

#include <QModelIndex>
#include <QPointer>
#include <QSet>
#include <QString>
#include <QWidget>

#include <chrono>
#include <cstdint>
#include <functional>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "quick_save.h"
#include "saved_score_details.h"
#include "dialogs.h"
#include "file_writes.h"
#include "vml/cancel.h"
#include "vml/metric_cache.h"
#include "vml/results.h"
#include "vml/saved_results.h"
#include "vml/settings.h"
#include "vml/weak_frames.h"

class QComboBox;
class QGridLayout;
class QGroupBox;
class QLabel;
class QLayout;
class QLineEdit;
class QMenu;
class QPushButton;
class QScrollArea;
class QTableWidget;
class QTableWidgetItem;
class QToolButton;
template <typename T>
class QFutureWatcher;

namespace vml::app {

class ElidedLabel;
class SavedAuditDialog;

// A saved comparison loaded from disk: its result, display label, folder, and per-metric timestamps.
struct LoadedSavedResult {
    std::shared_ptr<const ComparisonResult> result;
    QString label;
    std::filesystem::path folder;
    // Save timestamp of the selected score file per metric key (used in score details/summaries).
    std::map<std::string, std::chrono::system_clock::time_point> saved{};
};

class SavedResultsPanel : public QWidget {
    Q_OBJECT

public:
    // `contents` exports whatever is ticked in Settings > Storage > Exports include.
    enum class Export {
        contents,
        results_json,
        results_csv,
        frames_json,
        frames_csv,
        score_summary_json,
        score_summary_csv,
        graphs,
        segments,
        run_file
    };

    // Populates the shared quick-grab export submenu items (results, per-frame scores,
    // score summary, graphs, weak segments, run file). Items in `refused` are disabled
    // with their refusal reason as tooltip.
    static void add_quick_grabs(QMenu& menu, bool enabled, const std::function<void(Export)>& chosen,
                                const std::map<Export, QString>& refused = {});

    // MainWindow callbacks required by SavedResultsPanel.
    class Host {
    public:
        virtual ~Host() = default;
        // Quick-saves the selected results in Settings' configured formats.
        virtual void save_results(const std::vector<LoadedSavedResult>& results) = 0;
        virtual std::vector<std::string> quick_formats() const = 0;
        // Quick-saves the score summary for the selected comparison.
        virtual void save_score_summary(const std::vector<LoadedSavedResult>& results) = 0;
        // Quick-save configuration and status-indicator reporter for SavedAuditDialog.
        virtual QuickSaves quick_saves() const = 0;
        virtual void report_export(const ExportOutcome& outcome) = 0;
        // Returns true if the Videos tab with current settings would select `choice` for `key`.
        virtual bool videos_would_use(const SavedComparison& saved, const std::string& key,
                                      const SavedScoreChoice& choice) = 0;
    };

    // `settings`, `dialogs`, `file_writes`, and `host` are owned by MainWindow and must outlive this panel.
    SavedResultsPanel(const Settings& settings, const Dialogs& dialogs, FileWrites& file_writes, Host& host,
                      QWidget* parent = nullptr);

    SaveButton* save_button() const { return save_button_; }
    ~SavedResultsPanel() override;

    // Reloads the saved comparison list on a background thread.
    void refresh();
    // Populates the table with `list` (called from refresh() or directly in tests).
    void show_list(std::vector<SavedComparison> list);
    // Locks deletion for comparisons belonging to active run `pairs` while a run is active.
    // All comparisons stay locked until add_run_folders(..., true) supplies the exact folders.
    void set_run_active(bool active,
                        const std::vector<std::pair<std::filesystem::path, std::filesystem::path>>& pairs = {});
    // Adds cache directories touched by the active run to the deletion lock set (needed when
    // moved/renamed files still have old paths in context.json). `all == true` marks the initial
    // folder list complete and unlocks unaffected comparisons.
    void add_run_folders(const std::vector<std::filesystem::path>& folders, bool all);
    // True if deleting `saved` is blocked by an active run.
    bool locked_by_run(const SavedComparison& saved) const;
    // True if deleting `folder` is blocked by an active run.
    bool folder_locked_by_run(const std::filesystem::path& folder) const;
    // Loads the currently selected comparisons synchronously on the UI thread (used by Open).
    std::vector<LoadedSavedResult> selected_results() const;
    // Loads the selected comparisons on a background thread with a busy cursor, then invokes
    // `then` on the UI thread (used by exports, where large selections can take seconds).
    void load_selected(std::function<void(std::vector<LoadedSavedResult>)> then);
    // Lightweight metadata for the Export panel without reading score files from disk.
    std::vector<QString> selected_labels() const;
    bool several_references() const { return export_selection().mixed; }
    // Returns (choice_id, display_label) pairs for weak-segment rule selection in the Export panel.
    std::vector<std::pair<QString, QString>> segment_rule_choices() const;
    // Sets or queries the active weak-segment rule choice (defaults to "in-use").
    void pick_segment_rules(const QString& choice);
    QString segment_rule_choice() const;
    // Resolves the currently selected weak-segment rules for exports.
    SegmentRules segment_rules() const;

    // Test accessors.
    QTableWidget* table() const { return table_; }
    QLineEdit* filter() const { return filter_; }
    // Returns or overrides the score file used for `key` on the currently selected comparison.
    std::optional<std::filesystem::path> used_score(const std::string& key) const;
    void pick_score(const std::string& key, const std::filesystem::path& file);
    // Accesses the details info button or opens its SavedScoresPanel popup.
    QToolButton* details_button() const { return details_button_; }
    SavedScoresPanel* open_details();
    // Blocks until the selected comparison's background score read finishes and updates the UI.
    void wait_for_details();
    // Number of score cards per row in the left-hand Saved Scores column.
    static constexpr int tiles_a_row = 3;
    // Re-renders the score cards when Settings > Saved Results display preferences change.
    void scores_settings_changed();
    // Returns the cached SavedScore for `file`, or nullptr if unread/unreadable.
    const SavedScore* read_score(const std::filesystem::path& file) const;
    void delete_selected();
    // Opens RelocateDialog to rewrite saved paths for moved files.
    void relocate_files();
    // Populates the table's context menu (Open, Export items, Delete).
    void fill_context_menu(QMenu& menu);
    // Appends the primary export archive action followed by quick-grab items to `menu`.
    void add_export_items(QMenu& menu) { add_export_items(menu, export_selection()); }
    // Populates the column-visibility and "Reset column widths" header context menu.
    void fill_column_menu(QMenu& menu);
    // Returns persisted column widths (empty when auto-fitting) and hidden column keys.
    std::vector<int> column_widths() const;
    std::vector<std::string> hidden_columns() const;

signals:
    void open_requested(const std::vector<vml::app::LoadedSavedResult>& results);
    void export_requested(vml::app::SavedResultsPanel::Export kind,
                          const std::vector<vml::app::LoadedSavedResult>& results);
    // Emitted after saved results are deleted so Settings can refresh its storage count.
    void deleted();
    // Emitted when columns are hidden, shown, or resized by the user.
    void columns_changed();
    // Emitted when the user clicks "Choose columns..." in SavedScoresPanel.
    void scores_settings_requested();
    // Emitted whenever the comparison list is reloaded.
    void listed();
    // Emitted once background reference-existence checks finish updating the table.
    void references_checked();

protected:
    bool eventFilter(QObject* watched, QEvent* event) override;
    void changeEvent(QEvent* event) override;

private:
    friend class SavedResultsPanelTest;  // Tests deletion failure handling (tests/app)

    std::filesystem::path base() const;
    void fit_columns();
    void keep_widths();
    void show_column(int column, bool shown);
    void apply_filter();
    void show_details() { show_details(visible_rows()); }
    void show_details(const QModelIndexList& rows);
    // Recursively deletes all child widgets and nested layouts from `layout`.
    static void clear_layout(QLayout* layout);
    // Creates one score card with title/radio widget, optional version count badge, value, and subtitle.
    QWidget* make_tile(const std::string& key, QWidget* name, const QString& score, const QString& line,
                       const QString& badge, const QString& badge_tip) const;
    // Creates the version-count badge label shown beside a metric name.
    static QLabel* saved_badge(const std::string& key, const QString& text, const QString& tip);
    // Renders the selected comparison's score cards (one per metric or one per saved version).
    void show_scores(const SavedComparison& saved);
    const ScoreStats* read_stats(const std::filesystem::path& file) const;
    void fill_provenance(SavedScoreRow& row, const MetricResult& score) const;
    static QString unusable_note(const SavedScore* score);
    // Resolves the score file used for `key` on `saved` (user pick, else Settings' rule).
    std::optional<std::filesystem::path> used_file(const SavedComparison& saved, const std::string& key) const;
    // Builds the SavedScoreRow list for SavedScoresPanel.
    std::vector<SavedScoreRow> detail_rows(const SavedComparison& saved) const;
    static QString metrics_text(const SavedComparison& saved);
    void reorder_metrics();
    // Uniform height for all score cards.
    int tile_height() const;
    // Renders the info (ⓘ) button icon in the current theme's text color.
    void draw_details_icon();
    // Fixed width of the Saved Scores column (sized to fit `tiles_a_row` cards).
    int scores_column_width() const;
    QModelIndexList visible_rows() const;
    const SavedComparison& comparison(const QModelIndex& row) const;
    QModelIndexList ordered_rows() const;
    void selection_changed();
    QString save_issue(bool empty) const;
    QString save_description(const QModelIndexList& rows) const;
    struct ExportSelection {
        qsizetype count;
        bool mixed;
    };
    ExportSelection export_selection() const;
    void add_export_items(QMenu& menu, ExportSelection selection);
    void add_quick_items(QMenu& menu, ExportSelection selection);
    SaveButton* save_button_ = nullptr;
    void update_buttons() { update_buttons(visible_rows()); }
    void update_buttons(const QModelIndexList& rows);
    // Loads the selection off-thread and emits export_requested(kind, results).
    void export_selected(Export kind);
    struct ReadScores;
    // UI-thread snapshot passed to the background load() worker.
    struct LoadJob {
        std::vector<SavedComparison> comparisons;
        std::map<std::filesystem::path, std::map<std::string, std::filesystem::path>> picks;  // User picks for selected folders
        std::shared_ptr<const ReadScores> shown;  // Completed details for a selected folder
        Settings settings;  // Rule, YUV planes, and Videos-tab defaults
    };
    LoadJob load_job() const;
    static std::vector<LoadedSavedResult> load(const LoadJob& job);

    const Settings& settings_;
    const Dialogs& dialogs_;
    FileWrites& file_writes_;
    Host& host_;
    std::vector<SavedComparison> list_;
    // Per-folder user overrides mapping metric key -> chosen score file path.
    std::map<std::filesystem::path, std::map<std::string, std::filesystem::path>> picked_;
    QFutureWatcher<std::vector<SavedComparison>>* reading_ = nullptr;
    // Cancels an in-flight directory listing when refreshed or destroyed.
    CancelToken listing_cancel_;
    // Background existence check for reference files (run after listing so slow shares don't block display).
    QFutureWatcher<std::vector<bool>>* checking_ = nullptr;
    CancelToken checking_cancel_;
    std::uint64_t checking_listing_ = 0;  // Listing generation associated with the active reference check
    void check_references();
    void show_references();
    void show_reference(QTableWidgetItem* item, const SavedComparison& saved) const;
    bool run_active_ = false;
    // Active run's (source, distorted) pair keys and cache folders locked against deletion.
    QSet<QString> run_pairs_;
    QSet<QString> run_folders_;
    bool run_folders_known_ = false;
    QLabel* folder_label_ = nullptr;
    QLineEdit* filter_ = nullptr;
    QTableWidget* table_ = nullptr;
    // User-resized column widths (preserved across hide/show) and drag-tracking flags.
    std::vector<int> widths_;
    bool own_widths_ = false;
    bool header_pressed_ = false;
    bool resized_by_hand_ = false;
    bool fitting_ = false;
    QGroupBox* details_ = nullptr;
    QGridLayout* details_grid_ = nullptr;
    QScrollArea* details_scroll_ = nullptr;  // Scroll container for score cards
    QToolButton* details_button_ = nullptr;
    ElidedLabel* details_name_ = nullptr;  // Label of the currently inspected comparison
    QString rules_choice_ = QStringLiteral("in-use");
    QPushButton* open_button_ = nullptr;
    // "Reports..." button and its single non-modal SavedAuditDialog instance.
    QPushButton* reports_button_ = nullptr;
    QPointer<SavedAuditDialog> reports_;
    void open_reports();
    QPushButton* delete_button_ = nullptr;
    QPushButton* relocate_button_ = nullptr;
    // Inline error label showing how many items failed to delete on the last Delete action.
    QLabel* delete_note_ = nullptr;
    // Shared result of a queued background deletion, inspected on FileWrites::became_idle.
    std::shared_ptr<ClearedResults> deleting_;
    void on_writes_idle();
    // Background-loaded score files and stats for the currently selected comparison,
    // reused by Open and exports to avoid re-reading from disk.
    struct ReadScores {
        std::filesystem::path folder;
        SavedScoreReads scores;
        std::map<std::filesystem::path, ScoreStats> stats;  // Per-file stats for SavedScoresPanel
        std::uint64_t listing = 0;  // Listing generation this read belongs to
        bool complete = false;      // True only if all files finished without cancellation
    };
    QFutureWatcher<ReadScores>* details_reading_ = nullptr;
    std::shared_ptr<const ReadScores> details_read_;
    // Monotonic counter incremented on each show_list() to discard stale background reads.
    std::uint64_t listing_ = 0;
    // Cancels an in-flight details read when selection changes or the list refreshes.
    CancelToken details_cancel_;
    std::filesystem::path details_reading_folder_;  // Folder currently being read by details_reading_
};

}  // namespace vml::app
