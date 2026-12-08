// The Saved results tab: the comparisons saved in the results cache
// (saved_results.h), listed, opened in Metric Graphs, exported (results,
// per-frame scores, graphs, weak segments) and deleted. The selected
// comparison's scores are in a column on the table's left, a card each,
// and every detail of them in a panel its ⓘ
// button opens (SavedScoresPanel). Where a metric has several saved scores,
// the newest usable one is used unless another is picked. The table's
// columns are resized by dragging and hidden from the header's right-click
// menu; both are kept in Settings.
#pragma once

#include <QPointer>
#include <QSet>
#include <QString>
#include <QStringList>
#include <QWidget>

#include <atomic>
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
#include "vml/metric_cache.h"
#include "vml/results.h"
#include "vml/saved_results.h"
#include "vml/settings.h"
#include "vml/weak_frames.h"

class QAction;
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

// A saved comparison read back: its result, label and folder.
struct LoadedSavedResult {
    std::shared_ptr<const ComparisonResult> result;
    QString label;
    std::filesystem::path folder;
    // When each metric's score used was saved, by its key: the score
    // details' "saved" column.
    std::map<std::string, std::chrono::system_clock::time_point> saved{};
};

class SavedResultsPanel : public QWidget {
    Q_OBJECT

public:
    // `contents`: what Settings' Exports include (the right-click menu's).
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

    // The quick grabs the Videos table's and Saved Results' menus share
    // (docs/ARCHITECTURE.md, "Exports"), after their archive item: results
    // and per-frame scores as JSON or CSV, the graphs as a .zip, the weak
    // segments, then the run file; each calling `chosen` with its kind,
    // usable where `enabled`. One in `refused` is greyed, its reason its
    // tooltip: said before the click, not in a window after it.
    static void add_quick_grabs(QMenu& menu, bool enabled, const std::function<void(Export)>& chosen,
                                const std::map<Export, QString>& refused = {});

    // What the panel asks of the window.
    class Host {
    public:
        virtual ~Host() = default;
        // The list's save button (issue #224): the selected comparisons'
        // results, saved at one click by the window in Settings' Quick saves
        // formats (quick_formats); Save as... on a right-click is the Export
        // menu's.
        virtual void save_results(const std::vector<LoadedSavedResult>& results) = 0;
        virtual std::vector<std::string> quick_formats() const = 0;
        // The details panel's save button: the selected comparison's score
        // details, saved at one click in the quick saves' formats.
        virtual void save_score_summary(const std::vector<LoadedSavedResult>& results) = 0;
        // What Reports...' save buttons save by (the export folder, the
        // quick saves' formats, the file writer), and where a save says how
        // it went: the window's indicator.
        virtual QuickSaves quick_saves() const = 0;
        virtual void report_export(const ExportOutcome& outcome) = 0;
        // Whether the Videos tab, with the settings as they are, would use
        // the saved score `choice` of `key` for `saved`'s videos (the run's
        // own check: metric_cache.h's run_takes): Settings > Saved Results'
        // "the one the Videos tab would use". None it would: the newest.
        virtual bool videos_would_use(const SavedComparison& saved, const std::string& key,
                                      const SavedScoreChoice& choice) = 0;
    };

    // `settings` are the window's (the saved results' folder, the weak
    // segment profiles); `dialogs` the window's, which outlive the panel;
    // `file_writes` the window's queue of writes, which Delete goes through.
    SavedResultsPanel(const Settings& settings, const Dialogs& dialogs, FileWrites& file_writes, Host& host,
                      QWidget* parent = nullptr);

    SaveButton* save_button() const { return save_button_; }
    ~SavedResultsPanel() override;

    // Lists the saved comparisons again, read on a thread of their own.
    void refresh();
    // Called with the list read (by refresh, or by the tests directly).
    void show_list(std::vector<SavedComparison> list);
    // While metrics are calculated, Delete is locked for the comparisons of
    // the run's pairs (`pairs`, each its reference and a test video): the
    // run reads and saves their scores. Others can still be deleted, those of
    // the same reference with another test video too: each comparison is a
    // folder of its own. Until the run's folders are known
    // (add_run_folders), every comparison is locked. Inactive: none is.
    void set_run_active(bool active,
                        const std::vector<std::pair<std::filesystem::path, std::filesystem::path>>& pairs = {});
    // Folders the run reads and saves scores in (metric_cache.h's
    // recipe_directory), locked too: a file moved, renamed or copied since it
    // was scored has its scores in a folder whose context.json names its old
    // paths until the run saves there. Added to those known; `all` (the
    // folders found at the run's start, not one a save adds) unlocks the
    // comparisons of neither. Ignored when no run is on.
    void add_run_folders(const std::vector<std::filesystem::path>& folders, bool all);
    // Whether Delete is locked for `saved`: a run is on, and its folders are
    // not known yet, or its reference and test video are one of the run's
    // pairs, or its folder one of the run's.
    bool locked_by_run(const SavedComparison& saved) const;
    // The same by a comparison's folder alone (one not listed yet): a run is
    // on, and its folders are not known yet, or this is one of them.
    bool folder_locked_by_run(const std::filesystem::path& folder) const;
    // The selected comparisons, read with the scores used (the one picked,
    // else the one Settings' rule picks), on the window's thread: Open.
    std::vector<LoadedSavedResult> selected_results() const;
    // The same read on a thread of its own, `then` called with them on the
    // window's thread: the exports, whose selection of hundreds takes seconds
    // to read. A busy cursor meanwhile; nothing called where the panel goes.
    void load_selected(std::function<void(std::vector<LoadedSavedResult>)> then);
    // The selected comparisons' names as listed, and whether they are of
    // more than one reference, which graphs and weak segments are not made
    // for: the tab bar's Export panel, without reading them.
    std::vector<QString> selected_labels() const;
    bool several_references() const;
    // The weak segment rules the tab bar's Export panel offers, by their
    // choice ("in-use", "profile:<name>", "preset:<key>") with their text:
    // the profile in use, every profile and every preset, as they are now.
    std::vector<std::pair<QString, QString>> segment_rule_choices() const;
    // Picks the rules by their choice, and the one picked (the profile in
    // use until another is picked, or after the one picked is gone).
    void pick_segment_rules(const QString& choice);
    QString segment_rule_choice() const;
    // The rules the weak segments are found by, in both of the tab's
    // exports: the ones picked.
    SegmentRules segment_rules() const;

    // For the tests.
    QTableWidget* table() const { return table_; }
    QLineEdit* filter() const { return filter_; }
    // The score of `key` the selected comparison uses (the one picked, else
    // its newest usable one), or none with no comparison shown or no score of
    // `key`. pick_score makes `file` the one used, as a click in the details
    // panel or on a card does.
    std::optional<std::filesystem::path> used_score(const std::string& key) const;
    void pick_score(const std::string& key, const std::filesystem::path& file);
    // The ⓘ button over the scores, and the panel it opens (nullptr with
    // no comparison's scores shown).
    QToolButton* details_button() const { return details_button_; }
    SavedScoresPanel* open_details();
    // Waits for the selected comparison's scores to be read, and shows them.
    void wait_for_details();
    // The cards a row in the scores' column.
    static constexpr int tiles_a_row = 3;
    // Settings > Saved Results changed how the scores are shown (a card for
    // the score used, or for each): shown again.
    void scores_settings_changed();
    // The score read for `file` (details_read_), or nothing where it could
    // not be read.
    const SavedScore* read_score(const std::filesystem::path& file) const;
    void delete_selected();
    // Relocate files...: the saved paths of files that moved rewritten (RelocateDialog).
    void relocate_files();
    // The table's right-click menu: the selected comparisons' export, of
    // what Settings' Exports include and named after it ("this video's"
    // with one, "the selected videos'" with several); none with none. The
    // action added, or nullptr.
    QAction* fill_menu(QMenu& menu) const;
    // The table's right-click menu, made as it opens: Open in Metric Graphs,
    // then the Export menu's items, then Delete... (as delete_button_);
    // nothing with nothing selected.
    void fill_context_menu(QMenu& menu);
    // The archive of the selection, then the quick grabs
    // (add_quick_items), added to `menu`: the table's right-click's.
    void add_export_items(QMenu& menu);
    // The quick grabs of the selection (add_quick_grabs): the save button's
    // Save as... items.
    void add_quick_items(QMenu& menu);
    // The header's right-click menu: every column with a tick, unticked
    // hiding it (the test video's always shown), then Reset column widths.
    void fill_column_menu(QMenu& menu);
    // The columns as Settings keeps them: their widths, one a column, or
    // none while they are fitted to the tab (never resized, or reset); and
    // the hidden ones by their key ("reference", "saved", "metrics", "size").
    std::vector<int> column_widths() const;
    std::vector<std::string> hidden_columns() const;

signals:
    void open_requested(const std::vector<vml::app::LoadedSavedResult>& results);
    void export_requested(vml::app::SavedResultsPanel::Export kind,
                          const std::vector<vml::app::LoadedSavedResult>& results);
    // Saved results were deleted: Settings' count is out of date.
    void deleted();
    // A column was hidden, shown or resized (once a drag ends):
    // column_widths and hidden_columns are to be saved.
    void columns_changed();
    // The details panel's link: Settings > Saved Results to be shown.
    void scores_settings_requested();
    // The list was read again: what was known of its comparisons may be gone.
    void listed();
    // Each reference of the listing shown has been looked for, and marked
    // "(not found)" where gone.
    void references_checked();

protected:
    bool eventFilter(QObject* watched, QEvent* event) override;
    void changeEvent(QEvent* event) override;

private:
    std::filesystem::path base() const;
    void fit_columns();
    void keep_widths();
    void show_column(int column, bool shown);
    void apply_filter();
    void show_details();
    // Deletes every item of `layout`, the widgets of layouts within it too.
    static void clear_layout(QLayout* layout);
    // A score's card: `name` (a label, or the radio button that picks it),
    // `badge` beside it (how many are saved; none: nothing), its score
    // large, and `line` under it (CPU or GPU, or when it was saved).
    QWidget* make_tile(const std::string& key, QWidget* name, const QString& score, const QString& line,
                       const QString& badge, const QString& badge_tip) const;
    // The badge saying how many of a metric's scores are saved.
    static QLabel* saved_badge(const std::string& key, const QString& text, const QString& tip);
    // The selected comparison's scores, as cards: one for each metric's
    // score used, or for each score (Settings::saved_score_versions).
    void show_scores(const SavedComparison& saved);
    // How a saved score was made, as its file records it: CPU or GPU, the
    // implementation and its version, the model or CVVDP's display.
    struct Made {
        QString device;
        QString made;
        QString model;
    };
    Made made_of(const std::variant<FrameMetricResult, SequenceMetricResult>& score) const;
    // Why a score file is not used ("out of date..."), or empty where it is usable.
    QString unusable_note(const std::filesystem::path& file) const;
    // The file of `key` `saved` uses, as the details and the cards show it:
    // the one picked, else the one Settings' rule picks (pick_saved_score).
    // Open and the exports choose the same way, off the panel (load).
    std::optional<std::filesystem::path> used_file(const SavedComparison& saved, const std::string& key) const;
    // The details panel's rows for `saved`, a score file each.
    std::vector<SavedScoreRow> detail_rows(const SavedComparison& saved) const;
    static QString metrics_text(const SavedComparison& saved);
    void reorder_metrics();
    // A card's height, the same for every card.
    int tile_height() const;
    // The ⓘ button's icon, drawn in the text's colour.
    void draw_details_icon();
    // The scores' column's width: three cards of the widest metric name or score.
    int scores_column_width() const;
    std::vector<const SavedComparison*> selected() const;
    SaveButton* save_button_ = nullptr;
    void update_buttons();
    // Asks the window for the export `kind` of the selected comparisons, once read.
    void export_selected(Export kind);
    // What reading the selected comparisons needs, copied on the window's
    // thread (load_job), so that load can run on any thread.
    struct LoadJob {
        std::vector<SavedComparison> comparisons;
        std::map<std::filesystem::path, std::map<std::string, std::filesystem::path>> picks;  // picked_'s of those
        std::filesystem::path shown;  // the comparison the details have read, where among them
        SavedScoreReads shown_scores;
        Settings settings;  // Settings' rule, the YUV planes, the "videos" pick's defaults
    };
    LoadJob load_job() const;
    static std::vector<LoadedSavedResult> load(LoadJob job);

    const Settings& settings_;
    const Dialogs& dialogs_;
    FileWrites& file_writes_;
    Host& host_;
    std::vector<SavedComparison> list_;
    // The score picked for a metric of a comparison (its folder): else its newest.
    std::map<std::filesystem::path, std::map<std::string, std::filesystem::path>> picked_;
    QFutureWatcher<std::vector<SavedComparison>>* reading_ = nullptr;
    // Set to stop the listing running: a newer one has started, or the tab
    // is going (it can take minutes on a slow share).
    std::shared_ptr<std::atomic<bool>> listing_stopped_;
    // The references of the listing shown, looked for after it is shown
    // (references_found): on a share that can take seconds, the list not.
    QFutureWatcher<std::vector<bool>>* checking_ = nullptr;
    std::shared_ptr<std::atomic<bool>> checking_stopped_;
    std::uint64_t checking_listing_ = 0;  // the listing they are looked for in (listing_)
    void check_references();
    void show_references();
    void show_reference(QTableWidgetItem* item, const SavedComparison& saved) const;
    bool run_active_ = false;
    // The run's pairs and folders, each as locked_by_run compares them
    // (run_key), and whether its folders are known yet.
    QSet<QString> run_pairs_;
    QSet<QString> run_folders_;
    bool run_folders_known_ = false;
    QLabel* folder_label_ = nullptr;
    QLineEdit* filter_ = nullptr;
    QTableWidget* table_ = nullptr;
    // The columns' widths, a hidden one's as it was before it was hidden;
    // whether they are the user's (else fitted to the tab, as the table
    // grows and shrinks); whether the header is pressed, and a column was
    // resized while it was (saved as it is let go); whether the columns are
    // being fitted.
    std::vector<int> widths_;
    bool own_widths_ = false;
    bool header_pressed_ = false;
    bool resized_by_hand_ = false;
    bool fitting_ = false;
    QGroupBox* details_ = nullptr;
    QGridLayout* details_grid_ = nullptr;
    QScrollArea* details_scroll_ = nullptr;  // the column's cards or rows, scrolled
    QToolButton* details_button_ = nullptr;
    ElidedLabel* details_name_ = nullptr;  // the comparison whose scores are shown
    QString rules_choice_ = QStringLiteral("in-use");
    QPushButton* open_button_ = nullptr;
    // Reports...: the Health Report and the Report Card (SavedAuditDialog), one open at a time.
    QPushButton* reports_button_ = nullptr;
    QPointer<SavedAuditDialog> reports_;
    void open_reports();
    QPushButton* delete_button_ = nullptr;
    QPushButton* relocate_button_ = nullptr;
    // Beside it: the comparisons the last Delete could not delete, in the
    // failure colour, until the next Delete; empty when it deleted them all.
    QLabel* delete_note_ = nullptr;
    // A Delete queued on file_writes_: set by it as it ends (done last),
    // read once the queue says it is idle (on_writes_idle).
    struct Deleting {
        std::atomic<bool> done = false;
        int failed = 0;
    };
    std::shared_ptr<Deleting> deleting_;
    void on_writes_idle();
    // The score files of the comparison the box shows, as read on a thread
    // of their own (show_details): none where one can't be read. Open and
    // the exports take them from here rather than read them again.
    struct ReadScores {
        std::filesystem::path folder;
        std::map<std::filesystem::path, std::optional<SavedScore>> scores;
        std::map<std::filesystem::path, ScoreStats> stats;  // each score's frames', for the details panel
        std::uint64_t listing = 0;  // the listing it was read for (listing_)
        bool complete = false;      // every file read, not stopped
    };
    QFutureWatcher<ReadScores>* details_reading_ = nullptr;
    ReadScores details_read_;
    // Counts the listings shown (show_list): a read made for an earlier one
    // may have missed files the new one lists, and is not used.
    std::uint64_t listing_ = 0;
    // Set to stop the read running: one no longer wanted (another row
    // chosen, a new listing) stops at its next file rather than read the
    // rest of a comparison no one will see.
    std::shared_ptr<std::atomic<bool>> details_stop_;
    std::filesystem::path details_reading_folder_;  // what the read running reads
    void stop_details_read();
    void fill_details(const SavedComparison& saved);
};

}  // namespace vml::app
