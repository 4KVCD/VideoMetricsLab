// Main application window: manages reference/test video rows (RowsModel),
// per-row VmafOptions, scoring runs, saved-score lookups, run/comparison files,
// and result tabs (ResultTabs). Implementation is split across main_window*.cpp.
#pragma once

#include <QElapsedTimer>
#include <QMainWindow>
#include <QPointer>
#include <QString>
#include <QStringList>
#include <QTimer>

#include <chrono>
#include <filesystem>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "black_bars_ahead.h"
#include "dialogs.h"
#include "theme.h"
#include "row_metrics.h"
#include "row_state.h"
#include "rows_model.h"
#include "videos_table.h"
#include "saved_lookups.h"
#include "window_reads.h"
#include "vml/analysis_request.h"
#include "vml/ffmpeg_tools.h"
#include "vml/options.h"
#include "vml/settings.h"
#include "vml/settings_writer.h"
#include "vml/video.h"

class QCheckBox;
class QGroupBox;
class QBoxLayout;
class QHBoxLayout;
class QFrame;
class QLabel;
class QLineEdit;
class QMenu;
class QPushButton;
class QVBoxLayout;

namespace vml {
struct ComparisonEntry;
struct ComparisonResult;
struct CompletedRun;
struct CvvdpPreset;
struct CvvdpSettings;
struct RunFacts;
class Session;
}  // namespace vml

namespace vml::app {

struct AlignmentState;
class ClickTwice;
class ComparisonFileController;
class ElidedLabel;
class ExportIndicator;
class OptionsController;
class RunController;
class SaveButton;
class SavedResultsPanel;
class WaitingNote;
class WarningNote;
class FfmpegPresence;
class FfmpegSetupDialog;
class FileWrites;
class StreamRecords;
class BdRatePanel;
class BitratePanel;
class ExportQueue;
class Exports;
class WindowExports;
class FrameComparePanel;
struct FrameComparisonEntry;
class FlowLayout;
class GraphPanel;
class WorstFramesTab;
class RunNotifications;
class RunStatus;
class RunWaits;
class OptionsPanel;
class QuietTabWidget;
class RememberedVideos;
class ResultTabs;
namespace dev {
enum class Command;  // dev_tools.h
class Overlay;
}  // namespace dev
class ScrollingPage;
class SettingsPanel;
class UpdateOffer;
class TitleBar;
class TitleButtons;
class VideoColors;
class VideoLines;
class WindowShortcuts;

// Main window tab indices.
enum Tab : int {
    tab_videos,
    tab_graph,
    tab_worst_frames,
    tab_frame_compare,
    tab_bitrate,
    tab_bd_rate,
    tab_saved_results,
    tab_settings
};

// Overrides the sleep-prevention hook (platform::keep_system_awake) for tests.
void set_keep_awake(std::function<bool(bool awake)> keep_awake);

class MainWindow : public QMainWindow {
    Q_OBJECT

public:
    // `session` must outlive MainWindow; `tools_checked` is the async startup ffmpeg/ffprobe probe.
    MainWindow(Settings settings, Session& session, std::future<ToolsStatus> tools_checked = {});
    // Cancels pending background tasks and waits for any active run to stop.
    ~MainWindow() override;

    // Fires one non-blocking GitHub release check (called once by main.cpp, never by tests).
    void check_for_updates();

    // Recomputes style-dependent table column widths after VML Modern's stylesheet is applied (main.cpp).
    void fit_to_style();

protected:
    void changeEvent(QEvent* event) override;
    void closeEvent(QCloseEvent* event) override;
    bool eventFilter(QObject* watched, QEvent* event) override;
    // Forwards Windows custom title-bar messages to TitleBar::native_event().
    bool nativeEvent(const QByteArray& type, void* message, qintptr* result) override;
    void showEvent(QShowEvent* event) override;

public:
    // Applies exact saved window placement on Windows when first shown (TitleBar::apply_place).
    void setVisible(bool visible) override;

private:
    friend class CantStartTest;
    friend class ComparisonFileController;
    friend class OptionsController;
    friend class RunController;
    friend class WindowAskingTest;
    friend class WindowTest;
    friend class WindowCloseUnseen;
    friend class WindowCloseRemembered;

    // Host adapters bridging MainWindow to child panels (main_window_hosts.h).
    class ChartExports;
    class GraphHost;
    class BitrateHost;
    class FrameCompareHost;
    class SavedResultsHost;
    class SettingsHost;
    struct PanelHosts;

    // ------------------------------------------------------------------ UI construction & lifecycle
    void build_ui();
    void build_status_row(QVBoxLayout* root);
    void build_videos_tab();
    void build_graph_tab();
    void build_worst_frames_tab();
    void sync_segment_profiles();
    void build_video_compare_tab();
    void build_bitrate_tab();
    void build_bd_rate_tab();
    void build_saved_results_tab();
    void build_settings_tab();
    std::function<std::string()> export_dir_setting() const;
    void log_settings() const;
    bool restore_geometry();
    QWidget* build_files_panel();
    void add_reference_row(QBoxLayout* layout);
    QHBoxLayout* build_table_heading();
    void build_test_table();
    void apply_metric_order(std::vector<std::string> order);
    std::vector<QWidget*> add_file_buttons(FlowLayout* buttons);
    QWidget* build_run_panel();
    void theme_changed();
    void apply_theme_colours();
    void close_when_idle();
    bool ask_close_during_run(QCloseEvent* event);
    void start_closing();
    bool hold_close(QCloseEvent* event);
    void remember_on_close();
    void restart_if_asked();
    // True if background tasks, file writes, or cancelled GPU child processes are still winding down.
    bool working() const;
    void show_status(const QString& text);
    // Shows the status line on the Videos tab, and on any tab while the window waits to close.
    void place_status_line();
    // Transient/persistent status notifications in the tab-bar ExportIndicator.
    void notify_done(const QString& text);
    void notify_when_saved(const QString& text);
    void notify_info(const QString& text, const QString& from = {});
    // Guards against state changes (runs starting, rows removed) while a modal
    // menu/dialog ran a nested event loop.
    bool reject_edit_during_run();
    std::vector<int> rows_to_change(const RowsModel::Held& held);
    bool ask_to_change(const QString& title, const QString& text);
    // Offers a restart for settings that require it (or shows a title-bar note during a run).
    void offer_restart(const QString& what);
    QString restart_note_;
    bool restart_on_close_ = false;
    bool restart_for_import_ = false;  // Skip saving geometry/videos over freshly imported settings.
    // Override for VML_DEV_LANGUAGE passed only to the restarted child process (empty clears it).
    std::optional<QString> restart_dev_language_;
    dev::Overlay* dev_overlay_ = nullptr;  // Only when VML_DEV=1.
    int dev_fake_step_ = 0;
    QPointer<FfmpegSetupDialog> dev_fake_setup_;
    void notify_failed(const QString& text, const QString& details = {}, const QString& from = {});
    enum class SettingsEditedIn { window, settings_panel };
    // Persists changed settings asynchronously and refreshes affected views.
    void settings_changed(SettingsEditedIn where = SettingsEditedIn::window,
                          const std::set<std::string>& imported = {});
    void save_settings(const std::set<std::string>& imported = {});
    void when_settings_saved(std::function<void(const SettingsWriter::Failure&)> then);
    bool save_settings_now(const std::set<std::string>& imported);
    void report_unsaved_settings();

    // ------------------------------------------------------------------ Settings & defaults
    VmafOptions options_from_settings() const;
    bool cvvdp_default_automatic() const;
    CvvdpPreset new_row_cvvdp_preset() const;
    void follow_reference_cvvdp();
    // Applies updated Settings defaults to new rows only (existing rows keep their options).
    void on_default_settings_changed();

    // Lazily constructed on first visit to Settings (or theme switch) to speed up startup (~10%).
    SettingsPanel& settings_panel();
    void put_tab_order_ends();
    void use_saved_scores_settings();
    void make_title_buttons();
    void show_theme_in_title();

    // ------------------------------------------------------------------ Reference video
    void on_browse_source();
    void choose_source(const std::filesystem::path& path);
    void stop_reading_reference();
    QString shown_source_path() const;
    bool on_source_path_entered(bool asked = false);
    QString video_dialog_dir(const QString& kind) const;
    void remember_video_dir(const QString& kind, const std::filesystem::path& path);
    bool reading_reference() const { return !read_batches_.pending_reference().isEmpty(); }
    bool awaiting_reference() const { return read_batches_.awaiting_reference(); }
    void on_source_probed(const std::filesystem::path& path, const Probed& probed);
    void clear_replaced_reference_alignment();
    enum class ReferenceFrom { its_read, run_file, start_over };
    // Single entry point for changing the active reference (cancels any prior probe and updates rows).
    void set_reference(const std::optional<VideoInfo>& reference, ReferenceFrom from,
                       std::optional<platform::FileStamp> stamp = std::nullopt);
    void check_rows_against_new_source(const std::filesystem::path& path, bool unchanged = false,
                                       bool invalidate = false);
    void invalidate_completed_results(const std::vector<int>& rows,
                                      const std::optional<std::vector<std::string>>& keys = std::nullopt,
                                      bool refresh_unscored = false);
    void show_reading(const QString& text);
    void refresh_reading();
    void refresh_idle_status();
    // Restores the status line from before a wait or frame count, resolving dynamic background statuses freshly.
    QString status_to_restore() const;
    void restore_status(const QString& before);
    std::vector<QString> remove_rows_owned_by_the_previous_source();
    void notify_dropped_source_rows(const std::vector<QString>& dropped);

    // ------------------------------------------------------------------ Test videos & alignment
    std::shared_ptr<RowData> default_row(const std::filesystem::path& path) const;
    int add_table_row(std::shared_ptr<RowData> item_row);
    void read_added_videos(const std::vector<std::filesystem::path>& added);
    void set_row_metrics(int row);
    void refresh_row_state(int row, bool update_details);
    void set_row_black_bars(int row, bool probe_failed = false);
    void set_row_scaling(int row);
    void set_row_info(int row, std::optional<VideoInfo>&& info, const QString& error = QString());
    void show_video_info(int row);
    void set_row_status(int row, RowState state, const QString& detail = QString());
    void on_add_distorted();
    void on_files_dropped_on_table(const QStringList& paths);
    void add_test_videos(const std::vector<std::filesystem::path>& paths);
    void on_add_resample_test();
    void add_resample_test(const ResampleTarget& target);
    bool resample_test_added(const ResampleTarget& target) const;
    void add_resample_row(const ComparisonEntry& entry, bool whole_entry);
    void set_resample_row_info(int row, const ResampleTarget& target);
    ReadRules read_rules(StreamScan scan) const;
    void start_media_probe(const std::vector<std::filesystem::path>& paths);
    void start_read(const QStringList& paths, StreamScan scan, ReadAnswers answers,
                    std::function<void()> retired_reference = {});
    std::function<void()> read_progress();
    bool reading_videos() const;
    void stop_background_reads();
    void on_probed(Probed&& probed);
    void on_lane_probed();
    void detect_bars_ahead();
    void on_rate_estimated(const RateEstimated& estimated);
    void on_source_lane_probed();
    void set_row_bitrate(int row, const VideoInfo& info);
    void ask_new_frame_rates();
    // Refreshes the duration-mismatch/alignment footer note and row marks (`whole = false` updates progress text only).
    void refresh_length_note(bool whole = true);
    bool length_note_plain_ = false;
    // Content-based alignment checks (main_window_alignment.cpp).
    void start_alignment_checks();
    bool alignment_due(const RowData& row_data) const;
    void start_alignment_check(const std::shared_ptr<RowData>& row_data);
    void on_alignment_progress(int id, double share);
    void on_alignment_ended(int id, const std::optional<PairAlignment>& found, const QString& error, bool cancelled,
                            bool whole_read_needed = false);
    std::vector<std::shared_ptr<RowData>> rows_checked_by(int id) const;
    void apply_common_length(int row, const ComparedRange& range, const Leads& leads);
    void score_common_length_anyway(const RowData& asked, const ComparedRange& range);
    struct AlignmentNote {
        enum class Kind { none, checking, good, warning };
        QString text;
        Kind kind = Kind::none;
        QString mark;
        std::optional<double> apart;
        QString video_length;
        QString difference;
    };
    AlignmentNote alignment_note(const RowData& row_data, const QString& reference_length, bool with_mark) const;
    enum class LengthUpdate { progress, mark, accept };
    AlignmentNote refresh_row_length(int row, const QString& reference_length, LengthUpdate update);
    bool being_aligned(const RowData& row_data) const;
    void restart_stopped_alignments(const std::vector<int>& checked);
    void stop_alignments(const std::vector<int>& checked);
    bool call_for_alignment(const std::vector<int>& checked);
    QString whole_read_note() const;
    QString alignment_refusal(const RowData& row_data) const;
    bool alignment_range_set(const RowData& row_data) const;
    std::optional<double> length_mismatch(const RowData& row_data) const;
    void mark_row_length(int row, bool accepted = false);
    bool ask_frame_rates(bool reference, const std::vector<std::filesystem::path>& videos);
    void enter_frame_rate(const std::filesystem::path& path, double fps);
    void enter_reference_frame_rate(const std::filesystem::path& path, double fps);
    void on_list_changed(VideosTable::ListChange change);
    void on_rows_dragged(const QList<int>& rows, int target);
    void on_header_clicked(int column);
    void on_remove_distorted();
    void remove_distorted_rows(std::set<int, std::greater<>> rows);
    void on_remove_all_distorted();
    void show_footer_note();
    void remove_all_rows();
    void bitrate_viewer_follows_videos(bool everything = false);
    void on_start_over();
    void on_highlight_toggled(bool on);

    // ------------------------------------------------------------------ Metrics
    std::shared_ptr<const RunFacts> saved_facts(const RowData& row_data, const ComparisonResult& shown) const;
    void apply_metric_visibility();
    void show_device_rows();
    void show_metrics_panel(const QPoint& top_left, std::optional<QPoint> top_right = std::nullopt,
                            QWidget* anchor = nullptr);
    void on_metrics_shown_changed(const std::set<std::string>& shown);
    void on_yuv_planes_toggled(bool shown);
    void refresh_shown_metrics(bool more_shown);
    // Tells a user who adds test videos, once, that more metrics can be shown.
    void show_metrics_hint();
    void apply_metric_selection(const std::vector<int>& rows, int column, bool checked, bool set_default);
    void on_metric_ticked(int row, int column, bool checked);
    void on_metric_column_toggled(int column, bool checked);

    // ------------------------------------------------------------------ Saved scores
    std::filesystem::path cache_folder() const;
    // The row's requested metrics, to look up or tell apart (a custom model by its stamp only).
    AnalysisRequest analysis_request_of(const RowData& row_data) const;
    // `keys` as their scores' files record them.
    AnalysisRequest analysis_request_of(const RowData& row_data, const std::vector<std::string>& keys,
                                        ModelFile model_file = ModelFile::contents) const;
    void submit_lookup(SavedScoresLookup lookup);
    void start_cache_lookup(const std::vector<std::filesystem::path>& paths);
    void start_stream_check();
    void cancel_stream_check();
    void on_stream_check_finished(bool was_current);
    void show_stream_check_status(const QString& text);
    void end_stream_check_status();
    void show_stream_record_status(const QString& text);
    void end_stream_record_status();
    void reload_saved_scores(const std::vector<int>& rows);
    std::vector<std::filesystem::path> interrupt_lookups();
    void on_cache_lookup_finished(bool was_current);
    SavedScoresQuery saved_scores_query(const RowData& row_data) const;
    CancelToken start_lookup(SavedLookups::Request lookup, LookupAnswers answers, std::function<void()> finished);
    void on_saved_found(SavedScoresFound&& found);
    void on_other_displays_found(OtherDisplaysFound&& found);
    std::optional<ComparisonRecipe> matching_recipe(const RowData& row, const std::string& token,
                                                    double backfilled_rate = 0) const;
    void show_table_menu(const QPoint& position);
    void recompute_rows(const std::vector<int>& rows, bool forget_saved = true);
    void on_saved_results_cleared();
    struct ScoreChanges {
        std::vector<std::string> removed;
        std::vector<std::filesystem::path> paths;
        std::vector<std::shared_ptr<CompletedRun>> updated;
    };
    void drop_metric_results(int row, const std::vector<std::string>& keys, ScoreChanges& changes);
    void show_score_changes(const ScoreChanges& changes, bool refresh_unscored = false);
    void show_source_label();
    bool settle_frame_rates(const std::vector<int>& checked);
    void refresh_metric_cells();
    void on_vship_checked();

    // ------------------------------------------------------------------ Tab switch (main_window_graph.cpp)
    void on_tab_changed(int index);

    // ------------------------------------------------------------------ Run files (main_window_run_files.cpp)
    void on_load_saved_run();
    void load_saved_run(const std::filesystem::path& path);
    void remove_replaced_row(const std::filesystem::path& path);
    void adopt_source_from_run(const ComparisonResult& result);
    void read_details_of_loaded_run(const ComparisonResult& result);
    bool offer_to_switch_source(const ComparisonResult& result, const std::filesystem::path& chosen);
    bool offer_to_take_reference_film_grain(const ComparisonResult& result);

    // ------------------------------------------------------------------ Tab corner & dev tools
    void build_tab_corner();
    void add_dev_tools();
    void run_dev_command(dev::Command command);
    void restart_for_dev();
    void next_fake_state();

    Settings settings_;
    Settings given_settings_;  // Last snapshot sent to settings_writer_.
    SettingsWriter settings_writer_;
    Session& session_;
    RowsModel rows_;
    std::unique_ptr<RememberedVideos> remembered_;
    // Active video probe batches; once `lane_taken` is true, only non-blocking bitrate sampling remains.
    ReadBatches read_batches_;
    std::vector<std::filesystem::path> probed_lookups_;
    QStringList reference_drop_;
    QString reading_text_;
    bool fit_frame_due_ = false;  // Re-clamp remembered geometry to screen once native frame exists.
    bool closing_ = false;
    bool closing_unseen_ = false;  // Window hidden while non-run background work finishes closing.
    double closing_since_ = 0.0;
    static constexpr double unseen_close_limit_s = 1.0;
    static constexpr std::chrono::milliseconds settings_save_wait = std::chrono::seconds(1);
    QElapsedTimer close_clock_;
    static constexpr qint64 notification_close_wait_ms = 3000;
    bool asking_frame_rates_ = false;
    std::optional<platform::FileStamp> reference_stamp_;
    bool reference_frame_rate_asked_ = false;
    bool vship51_in_use_ = false;
    bool theme_refresh_due_ = true;
    std::optional<std::tuple<bool, unsigned, unsigned>> theme_applied_;
    std::optional<theme::SystemColours> contrast_applied_;

    VmafOptions default_options_;
    VmafOptions settings_options_;  // Last snapshot derived from Settings for diffing on_default_settings_changed().
    std::set<std::string> default_extra_metric_keys_;
    std::set<std::string> hidden_metrics_;
    RowMetrics metrics_{rows_, hidden_metrics_, settings_};
    // Declared before run/status/tasks members so videos_ outlives them.
    std::unique_ptr<VideosTable> videos_;
    QTimer rows_removed_timer_;

    OptionsPanel* options_panel_ = nullptr;
    std::vector<GpuVendor> detected_gpu_vendors_;
    Dialogs dialogs_;
    std::unique_ptr<FfmpegPresence> ffmpeg_;

    SavedLookups lookups_{[this](SavedLookups::Request lookup, LookupAnswers answers, std::function<void()> finished) {
        return start_lookup(std::move(lookup), std::move(answers), std::move(finished));
    }};
    QString stream_check_status_;
    QString stream_record_status_;
    FileWrites* file_writes_ = nullptr;
    ExportIndicator* export_indicator_ = nullptr;
    // Declared before exports_ so window_exports_ outlives export documents that query it.
    std::unique_ptr<WindowExports> window_exports_;
    std::unique_ptr<Exports> exports_;
    std::shared_ptr<StreamRecords> stream_records_;

    // Owned controllers (comparison_file_controller.h, options_controller.h, run_controller.h).
    // run_controller_ is declared before video_lines_, status_, notifications_, and waits_ so
    // they are destroyed before RunController's WindowRun book.
    std::unique_ptr<ComparisonFileController> comparison_files_;
    std::unique_ptr<OptionsController> options_controller_;
    std::unique_ptr<RunController> run_controller_;
    std::function<double()> clock_;  // Steady clock in seconds (overridden in tests).

    QuietTabWidget* tabs_ = nullptr;
    int shown_tab_ = tab_videos;
    QGroupBox* files_box_ = nullptr;
    QLineEdit* source_edit_ = nullptr;
    QPushButton* source_browse_button_ = nullptr;
    QLabel* source_info_label_ = nullptr;
    QPushButton* metrics_button_ = nullptr;
    QLabel* metrics_count_label_ = nullptr;
    QPushButton* remove_all_button_ = nullptr;
    QPushButton* remove_selected_button_ = nullptr;
    QPushButton* start_over_button_ = nullptr;
    QLabel* footer_note_ = nullptr;
    WarningNote* run_notice_ = nullptr;
    QString length_note_;
    QString length_note_tip_;
    QString refused_note_;
    QString refused_note_tip_;
    QString removed_note_;
    QString removed_note_tip_;
    QStringList lost_pairings_;
    ClickTwice* click_twice_ = nullptr;
    QCheckBox* highlight_check_ = nullptr;
    std::vector<QWidget*> file_action_widgets_;
    QPushButton* run_button_ = nullptr;
    QPushButton* pause_button_ = nullptr;
    QPushButton* cancel_button_ = nullptr;
    QPushButton* load_button_ = nullptr;
    QPushButton* add_files_button_ = nullptr;
    QPushButton* add_resample_button_ = nullptr;
    std::unique_ptr<WindowShortcuts> shortcuts_;
    std::unique_ptr<ResultTabs> result_tabs_;
    std::unique_ptr<PanelHosts> hosts_;
    VideoColors* video_colors_ = nullptr;
    GraphPanel* graph_panel_ = nullptr;
    WorstFramesTab* worst_tab_ = nullptr;
    FrameComparePanel* frame_compare_panel_ = nullptr;
    BitratePanel* bitrate_panel_ = nullptr;
    BdRatePanel* bd_rate_panel_ = nullptr;
    UpdateOffer* update_offer_ = nullptr;
    TitleBar* title_bar_ = nullptr;
    TitleButtons* title_buttons_ = nullptr;
    WaitingNote* reads_note_ = nullptr;
    SavedResultsPanel* saved_results_panel_ = nullptr;
    SettingsPanel* settings_panel_ = nullptr;  // Lazily created by settings_panel().
    ScrollingPage* settings_page_ = nullptr;
    SaveButton* videos_save_ = nullptr;
    QWidget* tab_corner_ = nullptr;
    QPushButton* tab_export_button_ = nullptr;
    ExportQueue* export_queue_ = nullptr;
    ElidedLabel* status_label_ = nullptr;
    VideoLines* video_lines_ = nullptr;
    // Declared after active_run_ and video_lines_ so they are destroyed first.
    std::unique_ptr<RunStatus> status_;
    std::unique_ptr<RunNotifications> notifications_;
    std::unique_ptr<RunWaits> waits_;
    // Single-threaded pool and state for content alignment; declared before tasks_ so tasks_
    // cancels queued/running checks before the pool joins.
    static std::unique_ptr<AlignmentState> make_alignment_state();
    bool alignment_settings_changed() const;
    int next_alignment_id();
    std::unique_ptr<AlignmentState> alignment_;
    BlackBarsAhead bars_ahead_;
    // Declared last so all background callbacks are cancelled and dropped first on destruction.
    BackgroundTasks tasks_;
};

}  // namespace vml::app
