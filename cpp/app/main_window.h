// The main window (the Python app's vmaf_app/ui/main_window.py): the user
// picks a reference video and one or more test videos, sets the options for
// each, runs the metrics, and browses and compares the results.
//
// The test videos are a table: each row shows the file, its media
// information and its scores. Each row has its own VmafOptions (crop
// handling, model, GPU decoding and so on), not one setting shared by all.
//
// Besides this file's: the Options panel (main_window_options.cpp); runs,
// the ticked videos' metrics calculated with their progress and the scores
// shown in the table (main_window_run.cpp); the saved scores, looked up for
// each row, saved as a run goes and forgotten by Recalculate
// (main_window_saved_scores.cpp); run files imported and exported
// (main_window_run_files.cpp); and the Metric Graphs and Video Compare tabs'
// glue (main_window_graph.cpp, main_window_compare.cpp).
#pragma once

#include <QElapsedTimer>
#include <QFutureWatcher>
#include <QMainWindow>
#include <QPointer>
#include <QString>
#include <QStringList>

#include <atomic>
#include <deque>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "dialogs.h"
#include "export_indicator.h"
#include "export_panel.h"
#include "graph_bundle.h"
#include "job_lines.h"
#include "quick_save.h"
#include "results_export.h"
#include "saved_results_panel.h"
#include "theme.h"
#include "row_state.h"
#include "run_badge.h"
#include "key_bindings.h"
#include "shortcuts.h"
#include "window_reads.h"
#include "worst_frame_list.h"
#include "vml/score_summary.h"
#include "vml/analysis_request.h"
#include "vml/comparison_list.h"
#include "vml/comparison_run.h"
#include "vml/cvvdp.h"
#include "vml/ffmpeg_tools.h"
#include "vml/job_runner.h"
#include "vml/options.h"
#include "vml/results.h"
#include "vml/run_line.h"
#include "vml/run_record.h"
#include "vml/session.h"
#include "vml/settings.h"
#include "vml/video.h"
#include "vml/weak_frames.h"

class QCheckBox;
class QGroupBox;
class QBoxLayout;
class QHBoxLayout;
class QFrame;
class QLabel;
class QLineEdit;
class QMenu;
class QPushButton;
class QTableWidgetItem;
class QTimer;
class QVBoxLayout;

namespace vml::app {

class CheckableHeaderView;
class ClickTwice;
class ElidedLabel;
class WarningNote;
class CvvdpDisplayDialog;
class FfmpegDownload;
class FfmpegSetupDialog;
class FileWrites;
class StreamRecords;
class BdRatePanel;
class BitratePanel;
class ExportQueue;
class FrameComparePanel;
struct FrameComparisonEntry;
class FillColumnTable;
class GraphPanel;
class WorstFramesTab;
class Notifier;
class OptionsPanel;
class QuietTabWidget;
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

// The test-video table's columns, by their stable physical index (the
// Python app's COL_* numbers): a new column goes last, so that every other
// keeps its index. The order they are shown in comes from metric_columns(),
// the order every list of metrics is in (shown_metrics, metric_order.h).
enum Column : int {
    col_check,
    col_path,
    col_info,
    col_black_bars,
    col_scaling,
    col_bitrate,
    col_psnr,
    col_ssim,
    col_vmaf,
    col_xpsnr,
    col_vmaf_neg,
    col_ssimulacra2,
    col_butteraugli,
    col_cvvdp,
    col_vmaf_v1,
    col_vmaf_hdr,
    col_psnr_yuv,
    col_psnr_yuv_mse,
    col_ssim_yuv,
    col_ms_ssim,
    col_ms_ssim_yuv,
    col_psnr_hvs,
    col_cambi,
    col_ciede2000,
    col_vmaf_yuv,
    // The planes of the metrics of the three planes (MetricDefinition::
    // plane_of), shown beside their metric with Add/remove metrics' "Y, U
    // and V of the YUV metrics".
    col_psnr_yuv_y,
    col_psnr_yuv_u,
    col_psnr_yuv_v,
    col_ssim_yuv_y,
    col_ssim_yuv_u,
    col_ssim_yuv_v,
    col_ms_ssim_yuv_y,
    col_ms_ssim_yuv_u,
    col_ms_ssim_yuv_v,
    col_psnr_hvs_y,
    col_psnr_hvs_u,
    col_psnr_hvs_v,
    col_vmaf_yuv_y,
    col_vmaf_yuv_u,
    col_vmaf_yuv_v,
    // A row's remove mark (RemoveMarkDelegate), shown first.
    col_remove,
    column_count,
};

// A table column bound to one metric.
struct MetricColumn {
    int column;
    const char* key;
};

// The metric columns, in the order the table shows them.
const std::vector<MetricColumn>& metric_columns();

// The metric column at `column`, or nothing for another column.
const MetricColumn* metric_column_of(int column);

// The window's tabs.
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

// A run's own line on Metric Graphs: a name no other run has (the Python
// app's graph_identity, an object of its own).
std::string new_graph_identity();

// A row's own entry in Video Compare (the Python app's frame_identity).
std::string new_frame_identity();

// A run's result on a row (the Python app's CompletedRun).
struct CompletedRun {
    ComparisonResult result;
    // A video's result so far, during its run; its line is updated in place
    // when the rest arrives.
    bool partial = false;
    // Its line on Metric Graphs, kept by a run that replaces it to update
    // the same line (its colour and whether it is hidden stay).
    std::string graph_identity = new_graph_identity();
    // Its name in saved runs and the graphs: the test video's, or the one a
    // saved run or saved scores were given.
    QString label;
    // Each metric column's score, and the frames of its scores that were
    // identical to the reference with how many it has: worked out once, as
    // a long video's take a while and its row is drawn again and again.
    std::map<int, std::optional<double>> scores;
    std::map<int, std::pair<long long, long long>> identical;
    // How it was made, for Export results (run_record.h): its run's facts
    // and the run's record; none for saved scores (whose facts are the
    // row's request as it is exported: saved_facts) or a saved run loaded.
    std::shared_ptr<const RunFacts> facts;
    std::shared_ptr<const RunRecord> record;
    bool from_saved_scores = false;
    // With from_saved_scores, the metrics the saved scores held as they were
    // found, before the row's own were kept beside them: those saved again
    // with their frames once counted (MainWindow::resave_target_of).
    std::vector<std::string> saved_keys;
};

// One row of the test-video table: the video, its options and its results.
struct RowData {
    std::filesystem::path path;
    // The file actually decoded, when `path` is a made-up stand-in (a "Test
    // both directions" companion row, a resolution test): the saved scores
    // are looked up under it.
    std::optional<std::filesystem::path> media_path;
    std::optional<VideoInfo> video_info;
    // Whether its frame rate was asked for as it was added (a raw stream that
    // stores none): after a Cancel, only Calculate metrics asks again.
    bool frame_rate_asked = false;
    VmafOptions options;
    // The range before the Range unit was last switched, restored where the
    // range is switched back with no edit (switch_range_unit).
    std::optional<ComparedRange> range_before_unit_switch;
    // The metrics not run by FFmpeg that the row has ticked.
    std::set<std::string> extra_metric_keys;
    // The display CVVDP models for this row: part of what a CVVDP score
    // means, so part of its saved scores' identity.
    CvvdpSettings cvvdp;
    // CVVDP's scores saved for this comparison with other displays, for the
    // CVVDP cell's tooltip while the row's own display has none.
    std::vector<std::pair<CvvdpSettings, double>> cvvdp_elsewhere;
    // The CVVDP preset the row was given, if any: only tells apart presets
    // with the same display.
    std::string cvvdp_preset;
    // Whether the row's display follows the reference, SDR or HDR (the
    // Automatic default: automatic_cvvdp_preset), until it is given a
    // display of its own.
    bool cvvdp_automatic = false;
    std::optional<RowState> analysis_status;
    // An FFmpeg error, or how many frames a loaded result holds: shown on
    // the file name, the one cell about the whole row.
    QString status_detail;
    // Why each metric failed on the last run, by key, for its red cell.
    std::map<std::string, QString> metric_failures;
    // The scores of the row's last run; nothing before one.
    std::shared_ptr<CompletedRun> completed_run;
    // Its entry in Video Compare while it has no run.
    std::string frame_identity = new_frame_identity();
    // True only for a "Test both" companion row, whose scale direction was
    // set on purpose to the direction the row stands for.
    bool scale_direction_pinned = false;
    // For a row added to score a test video with the other film grain choice
    // (synthetic_film_grain_variant_path): the path of the video's own row.
    // Its choice is held, as its name says it, and so is the video's own
    // row's while the twin is in the table (film_grain_twinned): the two
    // always compare with and without.
    std::optional<std::filesystem::path> film_grain_twin_of;
    // For a row added to score CVVDP alone on another display
    // (synthetic_cvvdp_display_variant_path): the path of the row it scores
    // the display for, whose entry lists it in Export results.
    std::optional<std::filesystem::path> cvvdp_display_of;
    // The metrics (keys) a Recalculate forgot, by the recipe they were
    // forgotten for (its identity's JSON), where another recipe's saved
    // scores would answer them (load_result): Auto's for Source only, the
    // whole videos' for a range. Never taken from those for that recipe, even
    // once the new scores are saved (its own folder answers first then;
    // emptied at the save, the set would let the others back in while the
    // save is still being written); another range of the row still takes
    // them. Cleared when the reference changes (forget_recalculations_unless).
    // Not kept when the app closes: after a restart the other recipes' scores
    // answer them again, which are the same scores.
    std::map<std::string, std::set<std::string>> forgotten_metrics;

    // The file the saved scores are looked up under: the real file when the
    // row's own path is a made-up stand-in.
    const std::filesystem::path& identity_path() const { return media_path ? *media_path : path; }
};

// How the window keeps the PC from sleeping while a run goes on
// (platform::keep_system_awake). The tests put a stand-in in its place, so
// that no test holds the real request.
void set_keep_awake(std::function<bool(bool awake)> keep_awake);

class MainWindow : public QMainWindow {
    Q_OBJECT

public:
    // With the settings the program read as it started (main.cpp), so that
    // they are read once, and the process's Session (session.h), which must
    // outlive the window.
    MainWindow(Settings settings, Session& session);
    // Stops the videos still being read, whose answers are then dropped
    // (tasks_), and ends a run, waiting for it: a thread must not outlive
    // its window.
    ~MainWindow() override;

    // Asks GitHub for the latest release, without holding the window, and
    // offers it when it is newer and not skipped. Called once, when the app
    // starts (main.cpp): the window never calls it itself, so building a
    // window never uses the network.
    void check_for_updates();

    // Sizes the window takes from its widgets' size hints when it is built,
    // taken again: called by main once VML Modern's style sheet is set,
    // after the window is built (theme::SheetHeld), so that they are the
    // sheet's (its headings' padding and weight): the Videos table's
    // starting column widths and BD-rate's results table. Before the window
    // is shown: the column widths are the starting ones again.
    void fit_to_style();

protected:
    void changeEvent(QEvent* event) override;
    void closeEvent(QCloseEvent* event) override;
    bool eventFilter(QObject* watched, QEvent* event) override;
    // The app's title bar's messages (TitleBar::native_event), on Windows.
    bool nativeEvent(const QByteArray& type, void* message, qintptr* result) override;
    void showEvent(QShowEvent* event) override;

public:
    // Shown: on Windows, its place from the last close set exactly
    // (TitleBar::apply_place).
    void setVisible(bool visible) override;

private:
    // What the panels ask of the window (main_window_hosts.h): one adapter
    // per panel, all made before the panels (hosts_).
    class ChartExports;
    class GraphHost;
    class BitrateHost;
    class FrameCompareHost;
    class SavedResultsHost;
    class SettingsHost;
    class ExportPanelHost;
    struct PanelHosts;

    // ------------------------------------------------------------ the window
    void build_ui();
    QWidget* build_files_panel();
    // The Videos table's columns at least as wide as their headings.
    void fit_table_columns();
    // build_files_panel's parts.
    void add_reference_row(QBoxLayout* layout);
    QHBoxLayout* build_table_heading();
    void build_test_table();
    // The test-video table's columns in their places: the marks, the tick
    // box, File name and the video's columns first, then the metrics in the
    // order shown (metric_columns), each plane after its metric.
    void lay_out_metric_columns();
    // A heading dragged to another place (QHeaderView::sectionMoved): a
    // metric's moves it in every list (Settings::metric_order); any other
    // column, or a plane, goes back to its place.
    void on_column_moved(int column);
    // The metrics in `order` (keys of metrics that are not planes) in every
    // list, saved; the registry's order saved as none.
    void apply_metric_order(std::vector<std::string> order);
    bool laying_out_columns_ = false;  // lay_out_metric_columns' own moves are not the user's
    std::vector<QWidget*> add_file_buttons(QBoxLayout* buttons);
    QWidget* build_run_panel();
    void theme_changed();
    void apply_theme_colours();
    void close_when_idle();
    // Whether work the window started off its thread is still to end.
    bool working() const;
    void store_open_videos();
    void open_videos_changed();
    void save_open_videos();
    void restore_open_videos();
    void reopen_videos(const QString& reference, const QStringList& tests);
    void show_status(const QString& text);
    // What an action did, in the tab bar's indicator (docs/ARCHITECTURE.md,
    // "Asking and telling the user"): fading, or kept in the failure colour
    // until clicked. The run line keeps what is going on.
    void notify_done(const QString& text);
    // Why an action did nothing, plain and fading ("...nothing to run.").
    void notify_info(const QString& text);
    // Offers to restart the app for a setting that shows only then (`what`
    // says which); during a run, a note kept in the title bar instead.
    void offer_restart(const QString& what);
    QString restart_note_;  // the kept note of a restart to make, taken away if the setting goes back
    bool restart_on_close_ = false;  // Restart now chosen: started again as the window closes
    dev::Overlay* dev_overlay_ = nullptr;  // with VML_DEV=1 only
    int dev_fake_step_ = 0;                // the faked state next (next_fake_state)
    // The next run started is faked (dev_tools.h): taken by start_run.
    FakeRun fake_run_{};                // none
    bool dev_fake_run_active_ = false;  // the run under way is a faked one
    // A failure, kept until clicked; `details`, where set, the whole reason
    // in its tooltip (a file that would not import, a video that would not
    // read).
    void notify_failed(const QString& text, const QString& details = {});
    // Where an edit of settings_ was made: the Settings panel shows its own.
    enum class SettingsEditedIn { window, settings_panel };
    // Every edit of settings_ ends here: saved when they differ from what
    // settings.json holds (saved_settings_; nothing written otherwise), a
    // failure said in the indicator, then each view that shows a changed
    // setting shown again, once. Returns the save's error.
    std::optional<std::string> settings_changed(SettingsEditedIn where = SettingsEditedIn::window);
    // settings_.save() as it stands, for the saves that say a failure their
    // own way (the FFmpeg folder, the folders last opened) or store state
    // rather than an edit (closing): settings_changed's record of the file
    // kept right.
    std::optional<std::string> save_settings_file();

    // ---------------------------------------------------------- the settings
    VmafOptions options_from_settings() const;
    // Whether Settings' CVVDP default is Automatic: no preset chosen, or the
    // one chosen gone.
    bool cvvdp_default_automatic() const;
    // The preset a new row starts with: Settings' default, or with Automatic
    // the reference's display (the SDR one before a reference is chosen).
    CvvdpPreset new_row_cvvdp_preset() const;
    // Gives every row whose display follows the reference (cvvdp_automatic)
    // the display of the reference now chosen.
    void follow_reference_cvvdp();
    // Takes the Settings tab's defaults for newly added videos. Rows already
    // in the table keep what they were given.
    void on_default_settings_changed();

    // The Settings tab's panel, built the first time it is wanted: its tab
    // opened, one of its sections asked for, or a theme chosen in the title
    // bar. Its hundreds of controls took a tenth of the window's start-up.
    SettingsPanel& settings_panel();

    // ------------------------------------------------------- Video Compare
    // Makes Video Compare list every row it can show, scored or not.
    void sync_frame_compare();
    // The same, once the events already queued have been handled: saved
    // scores arrive a row at a time, and each sync goes over every row.
    void sync_frame_compare_soon();
    // A row's entry in Video Compare; nothing while it cannot be shown.
    std::optional<FrameComparisonEntry> frame_comparison_entry(const RowData& row_data) const;
    // Sets up the saved scores' services as settings_ say now (session_).
    void use_saved_scores_settings();

    // The title buttons (title_bar.h), made with the window: in VML Modern
    // in the app's title bar where the window has one, else at the tab bar's
    // right end.
    void make_title_buttons();
    // The title bar's theme menu ticked as Settings has the theme and looks.
    void show_theme_in_title();
    // The progress button as run_badge_ has it (#226): Ready, the run's
    // progress, or how it ended, with its tooltip.
    void show_progress_badge();
    // The tooltip during a run: the queue's line (queue_line), then each
    // video in progress with its metric groups' lines, as on its own line.
    QString running_tooltip() const;
    // The tooltip of a run that ended: its end message and counts, and each
    // failed video's failed metrics.
    QString ended_tooltip() const;
    // The ticked videos and the metrics a run would calculate for each.
    RunTicks run_ticks() const;
    // `ticks` without the planes' metrics (Y, U and V of the YUV metrics),
    // which come with their metric: for counting, as Add/remove metrics does.
    static RunTicks listed_ticks(RunTicks ticks);
    // Once the window is next idle, Done or Cancelled is Ready again if the
    // ticks have changed since the run ended.
    void check_ticks_soon();
    // The run's counts on the progress button: how far it has got.
    RunCounts run_counts() const;
    // The videos of the run started and not over.
    int videos_in_progress() const;

    // ------------------------------------------------------ FFmpeg's presence
    bool check_ffmpeg(bool prompt);
    // The tools found (tools_status_), for the Session's services, and
    // where new videos decode on the GPU, its decoders asked in the
    // background, so that a run's plan does not wait for them.
    void use_tools(const ToolsStatus& status);
    bool on_locate_ffmpeg();
    // Downloads FFmpeg into the app's own folder and uses it (Windows).
    void on_download_ffmpeg();
    void on_ffmpeg_downloaded(const std::filesystem::path& folder);
    // Hides the FFmpeg banner and says which ffmpeg is used now.
    void ffmpeg_found(const ToolsStatus& status, const std::filesystem::path& directory);

    // ------------------------------------------------------------ the source
    void on_browse_source();
    void choose_source(const std::filesystem::path& path);
    QString shown_source_path() const;
    void on_source_path_entered();
    QString video_dialog_dir(const QString& kind) const;
    void remember_video_dir(const QString& kind, const std::filesystem::path& path);
    void start_source_probe(const std::filesystem::path& path);
    void on_source_probed(int generation, const Probed& probed);
    void forget_recalculations_unless(const std::filesystem::path& reference);
    void apply_source_info(const std::filesystem::path& path, const VideoInfo& info);
    void check_rows_against_new_source(const std::filesystem::path& path);
    void invalidate_completed_results(const std::vector<int>& rows);
    void show_reading(const QString& text);
    void show_ready();
    std::vector<QString> remove_rows_owned_by_the_previous_source();

    // ----------------------------------------------------- the test videos
    int add_table_row(const std::filesystem::path& path);
    void set_row_metrics(int row);
    // set_row_metrics's three kinds of metric cell.
    void show_score_cell(QTableWidgetItem& item, const RowData& row_data, CompletedRun& run,
                         const MetricColumn& metric, double score);
    void show_unavailable_cell(QTableWidgetItem& item, const QString& reason);
    void show_tick_cell(QTableWidgetItem& item, const RowData& row_data, const MetricColumn& metric,
                        bool enabled);
    // A plane's cell without a score: no tick box, as its metric's tick
    // calculates it.
    static void show_plane_cell(QTableWidgetItem& item, const MetricColumn& metric);
    // A row's detail for its scores: how many frames were scored, and which
    // metrics ("{count} scored frames; metrics: VMAF, PSNR").
    QString scores_detail(const ComparisonResult& result) const;
    RowState row_state(const RowData& row_data) const;
    void refresh_row_state(int row);
    void set_row_black_bars(int row, bool probe_failed = false);
    // The Scaling cell: its short tag, the full explanation for its
    // tooltip, and whether it warns (the app's warning glyph beside it).
    struct ScalingNote {
        QString tag;
        QString explanation;
        bool warns = false;
    };
    ScalingNote resize_mismatch(int row) const;
    void fit_columns(std::initializer_list<int> columns);
    void fit_pending_columns();
    void set_row_scaling(int row);
    void set_row_info(int row, const std::optional<VideoInfo>& info, const QString& error = QString());
    void set_row_status(int row, RowState state, const QString& detail = QString());
    void on_add_distorted();
    void on_files_dropped_on_table(const QStringList& paths);
    void add_test_videos(const std::vector<std::filesystem::path>& paths);
    void on_add_resample_test();
    void add_resample_test(const ResampleTarget& target);
    void set_resample_row_info(int row, const ResampleTarget& target);
    // How the window's videos are read: with the tools Settings find, the
    // first frames as `scan` says, and nothing a file does not record.
    ReadRules read_rules(StreamScan scan) const;
    void start_media_probe(const std::vector<std::filesystem::path>& paths);
    // Starts reading `paths` as `scan` says (read_batches_), with `answers`;
    // returns the read's number, by which it is found while it runs.
    int start_read(const QStringList& paths, StreamScan scan, ReadAnswers answers);
    // Whether any read, or read `batch`, still reads videos (not only their
    // rates); and that read cancelled, if it still runs.
    bool reading_videos() const;
    bool reading_videos(std::optional<int> batch) const;
    void cancel_read(std::optional<int> batch);
    // Every read and lookup stopped, ending the programs reading videos.
    void stop_background_reads();
    void on_probed(const Probed& probed);
    // A read has read every video's details (its rates may still be
    // coming), or a lookup has ended.
    void on_lane_probed();
    void on_rate_estimated(const RateEstimated& estimated);
    void on_source_lane_probed(int generation);
    // The current rate of `info`'s file, as the reference or a row has it
    // now, into `info`; unchanged when no row or reference is that file.
    void take_current_rate(VideoInfo& info) const;
    void take_current_rates(ComparisonResult& result) const;
    void set_row_bitrate(int row, const VideoInfo& info);
    // Asks the frame rate of the videos just added that have none (raw streams
    // that store none), and of the reference.
    void ask_new_frame_rates();
    // The warning on Calculate metrics' line of the test videos whose length
    // is not the reference's (none: no warning), and each one's Media info
    // mark, found again from the rows and the reference as they are now:
    // after videos are added or removed, a new reference, a range edited, or
    // a run.
    void refresh_length_note();
    // By how much a row's video is longer (above 0) or shorter than the
    // reference, where a run of the whole videos needs their lengths to
    // match and they do not (durations_match); nothing otherwise (no range
    // end, not scored yet, both lengths known).
    std::optional<double> length_mismatch(const RowData& row_data) const;
    // A row's Media info cell: the app's warning glyph and, in its tooltip,
    // its length against the reference's, where length_mismatch says so.
    void mark_row_length(int row);
    // The same for the reference (`reference`) and `videos`, and enters the
    // answers. False once one is cancelled.
    bool ask_frame_rates(bool reference, const std::vector<std::filesystem::path>& videos);
    void enter_frame_rate(const std::filesystem::path& path, double fps);
    void enter_reference_frame_rate(const std::filesystem::path& path, double fps);
    void apply_row_order(const std::vector<int>& order);
    void on_rows_dragged(const QList<int>& rows, int target);
    void on_header_clicked(int column);
    void clear_sort_indicator();
    std::optional<int> row_index_of_path(const std::filesystem::path& path) const;
    void on_remove_distorted();
    // Removes `rows` (indexes into rows_) and their CVVDP display rows, and
    // their lines from Metric Graphs: Remove selected's, a row's remove mark's.
    void remove_distorted_rows(std::set<int, std::greater<>> rows);
    // The rows' remove marks drawn again (a run started or ended), in the
    // frozen columns' own view too.
    void repaint_row_marks();
    void on_remove_all_distorted();
    // The footer's note: Remove all's or Start over's line while one is
    // armed (click_twice_), else the length note.
    void show_footer_note();
    // The rows all removed, and (Start over) the reference cleared too: the
    // window as it starts, but for its settings.
    void remove_all_rows();
    void on_start_over();
    void clear_reference();
    void on_table_selection_changed();
    void on_highlight_toggled(bool on);
    void schedule_best_worst();
    void apply_best_worst();

    // ----------------------------------------------------------- the metrics
    bool default_metric_ticked(int column) const;
    static bool metric_enabled(const VmafOptions& options, int column);
    static void set_metric_option(VmafOptions& options, int column, bool checked);
    static std::vector<std::string> selected_metrics(const RowData& row_data);
    std::vector<std::string> requested_metrics(const RowData& row_data) const;
    // The facts of `row_data`'s saved scores, shown as `shown`.
    std::shared_ptr<const RunFacts> saved_facts(const RowData& row_data, const ComparisonResult& shown) const;
    std::optional<QString> metric_unavailable_reason(const RowData& row_data, const std::string& key) const;
    static bool row_metric_enabled(const RowData& row_data, int column);
    // Whether `key`'s column is shown: not hidden with Add/remove metrics,
    // and for a plane, the planes shown and its metric too.
    bool metric_shown(std::string_view key) const;
    void apply_metric_visibility();
    void show_metric_route_rows();
    // Add/remove metrics' panel (MetricsPanel), its top left at `top_left`,
    // or its top right at `top_right` (under the button).
    // `anchor`: the button that opened it, whose next click closes it.
    void show_metrics_panel(const QPoint& top_left, std::optional<QPoint> top_right = std::nullopt,
                            QWidget* anchor = nullptr);
    // The panel's ticks changed: `shown` are the metrics whose columns show.
    void on_metrics_shown_changed(const std::set<std::string>& shown);
    // The panel's switch for the planes' columns: its own handling, as the
    // planes are not among the metrics it shows or counts.
    void on_yuv_planes_toggled(bool shown);
    // Every row's cells after metric columns were shown or hidden; with
    // `more_shown`, their saved scores looked up again.
    void refresh_shown_metrics(bool more_shown);
    void apply_metric_selection(const std::vector<int>& rows, int column, bool checked, bool set_default);
    void on_table_item_changed(QTableWidgetItem* item);
    void on_metric_column_toggled(int column, bool checked);

    // ------------------------------------------------------ the saved scores
    std::filesystem::path cache_folder() const;
    AnalysisRequest analysis_request_of(const RowData& row_data, bool with_their_planes = false) const;
    // Whether a lookup started (none with saved scores off, no reference, or
    // the window closing).
    bool start_cache_lookup(const std::vector<std::filesystem::path>& paths);
    // The lookup of the rows only their whole test stream can tell for a
    // remux (stream_check_paths_), after the others; and its end.
    void start_stream_check();
    void cancel_stream_check();
    void on_stream_check_finished(int number);
    // A stream being read said on the status line (only while no run uses
    // it), and taken down once done if it is still what the line says.
    void show_stream_status(const QString& text);
    void end_stream_status();
    void reload_saved_scores(const std::vector<int>& rows);
    std::vector<std::filesystem::path> cancel_cache_lookup();
    void on_cache_lookup_finished(int number);
    // What to look up for `row_data` in the saved scores.
    SavedScoresQuery saved_scores_query(const RowData& row_data) const;
    // A lookup running as a task: its number, by which its end is known, and
    // its cancel.
    struct Lookup {
        int number = 0;
        CancelToken cancel;
    };
    // Starts `lookup` (look_up_saved_scores) with `answers`; `finished` is
    // given its number once its last answer has come.
    Lookup start_lookup(SavedScoresLookup lookup, LookupAnswers answers, std::function<void(int number)> finished);
    void on_saved_found(int generation, const SavedScoresFound& found);
    void on_other_displays_found(int generation, const OtherDisplaysFound& found);
    void show_table_menu(const QPoint& position);
    void recompute_rows(const std::vector<int>& rows, bool forget_saved = true);
    void on_saved_results_cleared();
    void drop_metric_results(int row, const std::vector<std::string>& keys);
    QString cvvdp_elsewhere_note(const RowData& row_data) const;

    // ------------------------------------- the Options panel (main_window_options.cpp)
    void write_panel_options(const VmafOptions& options);
    VmafOptions read_panel_options() const;
    void on_panel_field_edited(const QString& field);
    void on_model_changed(int index);
    void on_scale_direction_combo_changed(int index);
    // `row_data` as a comparison list entry, for the variant builders
    // (comparison_list.h), which the command line's test videos follow too.
    static ComparisonEntry entry_of(const RowData& row_data);
    int add_companion_row(int row, const ComparisonEntry& entry);
    void add_opposite_scale_direction_rows(const std::vector<int>& rows);
    void apply_cvvdp(const std::function<CvvdpSettings(const CvvdpSettings&)>& change,
                     const std::optional<std::vector<int>>& rows = std::nullopt,
                     const std::optional<std::string>& preset_name = std::nullopt,
                     std::optional<bool> automatic = std::nullopt);
    void on_cvvdp_preset_chosen(int index);
    void on_cvvdp_resize_toggled(bool checked);
    std::set<std::string> cvvdp_preset_names() const;
    void on_cvvdp_add_preset();
    void on_cvvdp_edit_display();
    void save_cvvdp_preset(const CvvdpDisplayDialog& dialog, const CvvdpSettings& settings,
                           const std::optional<std::string>& replacing, bool apply_to_rows = true);
    void on_cvvdp_delete_preset();
    // "Also score CVVDP on...": offers the presets, and for the one chosen
    // adds a row to each of `rows` scoring CVVDP alone on it.
    void on_cvvdp_other_display_requested();
    void add_cvvdp_display_rows(const std::vector<int>& rows, const CvvdpPreset& preset);
    // The film grain choice (VideoInfo::with_film_grain), main_window_options.cpp.
    std::vector<std::filesystem::path> choose_film_grain(const std::vector<int>& rows, bool reference, bool with);
    std::vector<std::filesystem::path> apply_film_grain_default();
    // Offers, for each of `paths` already in the table whose video has film
    // grain to choose, to add it again with the other choice.
    void offer_film_grain_twins(const std::vector<std::filesystem::path>& paths);
    void add_film_grain_twin(int row);
    // Whether `row_data`'s film grain choice is held: a twin row, or the row a
    // twin in the table was made from.
    bool film_grain_twinned(const RowData& row_data) const;
    // Fills a Manual row's crops, where none is entered yet, from the boxes
    // its last run cut; whether it filled any.
    bool fill_manual_crops(RowData& row_data);
    void on_film_grain_chosen(bool with);
    void show_panel_film_grain();
    // The reference's line under its path: its media info, bitrate, length,
    // and its film grain in the tooltip.
    void show_source_label();

    // ------------------------------------------------------- Metric Graphs
    void on_tab_changed(int index);
    void sync_graph();
    // The Worst Frames tab given the graph's lines and its highlighted
    // frames, as they are now.
    void sync_worst_frames();
    void open_or_update_graph(const std::vector<std::shared_ptr<CompletedRun>>& runs, bool show = true);
    // Video Compare at `frame` of the pair `identity` (a graph line's), or
    // why it cannot show it; with Worst frames' `list` to step through, if
    // opened from it.
    void show_in_video_compare(const std::string& identity, int frame, const WorstFrameList& list);

    // -------------------------------------- saved runs (main_window_run_files.cpp)
    void on_load_saved_run();
    void load_saved_run(const std::filesystem::path& path);
    void adopt_source_from_run(const ComparisonResult& result);
    void read_details_of_loaded_run(const ComparisonResult& result);
    void take_read_details_of_file(const Probed& probed);
    bool offer_to_switch_source(const ComparisonResult& result);
    bool offer_to_take_reference_film_grain(const ComparisonResult& result);
    // Saves `runs` (a result and its name) as run files (.metrics.json):
    // one where the user says, several into a folder, each named after it.
    void save_run_files(const std::vector<std::pair<const ComparisonResult*, QString>>& runs);
    std::vector<ExportedRun> exported_runs() const;

    // ------------------------------------- graph exports (main_window_exports.cpp)
    // The tab bar's right end (the indicator; VML Modern's title buttons
    // where the window has no title bar of its own), made once.
    void build_tab_corner();
    // The window's keyboard shortcuts (shortcuts.h): each main action's key,
    // and that key in its button's tooltip.
    void add_shortcuts();
    // The shortcuts on or off as Settings says (Settings.keyboard_shortcuts):
    // their actions, and the buttons' tooltip lines.
    void use_keyboard_shortcuts();
    // Runs a window-wide action of key_bindings.h by its id.
    void run_action(const std::string& id);
    // The developers' tools (dev_tools.h, main_window_dev.cpp), with VML_DEV=1.
    void add_dev_tools();
    void run_dev_command(dev::Command command);
    void restart_for_dev();
    void next_fake_state();
    void show_shortcuts();
    // Says how an export went on the indicator (export_indicator.h).
    void report_export(const ExportOutcome& outcome);
    // Writes an export off the window's thread (file_writes_), the indicator
    // saying "Saving..." until `write` has run, then the files it gives, or
    // why it failed. `quiet` (the after-run export): only a failure is said.
    // No export opens a window, for success or failure.
    void submit_export(const QString& description, std::function<QStringList()> write, bool quiet = false);
    // What every tab's save buttons save by: the export folder and Settings'
    // Quick saves formats, read at each save; their files made and written
    // on file_writes_ (written_by), the indicator saying "Saving..." until
    // they are.
    QuickSaves window_quick_saves();
    // The scored test videos of the reference the Videos tab compares with,
    // in its order; a row's, when it is one of them.
    std::vector<BundleVideo> scored_videos() const;
    std::optional<BundleVideo> scored_video(const RowData& row_data) const;
    // The row whose scored video (scored_video) is Metric Graphs' line
    // `identity`; none for a line of a saved run loaded, or of a row whose
    // result is not one to export.
    std::optional<int> row_of_graph(const std::string& identity) const;
    // `videos`' weak segments by `rules` in one JSON or CSV file the user
    // names, suggested after `reference` (the Videos table's and the Saved
    // results tab's quick grabs).
    void save_segments_report(const std::vector<SegmentsReportVideo>& videos, const SegmentRules& rules,
                              const std::filesystem::path& reference);
    // The Saved results tab's exports of the comparisons it read.
    void export_saved_results(SavedResultsPanel::Export kind, const std::vector<LoadedSavedResult>& results);
    // The rules of the weak segment profile in use (Settings > Weak segments).
    SegmentRules saved_weak_rules() const;
    // The rules the archive finds weak segments by: the Export panel's
    // Weak segments by (the profile in use until another is picked).
    SegmentRules archive_rules() const;
    // Writes `document` as Export results saves it, JSON or CSV, where the
    // user says, suggested after `name`.
    // Score summary (score_summary.h): of saved comparisons; saved where the
    // user says (Score summary as JSON / CSV...), or at one click in the
    // quick saves' formats (the details panel's save button).
    std::vector<ScoreSummaryEntry> saved_score_summary(const std::vector<LoadedSavedResult>& results) const;
    void save_score_summary(std::vector<ScoreSummaryEntry> entries, const QString& name, bool csv);
    void quick_save_score_summary(std::vector<ScoreSummaryEntry> entries, const QString& name);
    void save_results_document(const nlohmann::ordered_json& document, const QString& name, bool csv);
    // Writes each result's per-frame scores, JSON or CSV, into a folder the
    // user picks, each file named after its label.
    void save_per_frame_files(const std::vector<std::pair<std::shared_ptr<const ComparisonResult>, QString>>& results,
                              bool json);
    // The Videos card's save button's Save as...: each kind on its own, of the
    // rows export_menu_rows gives.
    void fill_videos_quick_menu(QMenu& menu);
    // A row's video for the Videos tab's Export menu: a finished run of the
    // reference's, as scored_video, whatever metrics are ticked.
    std::optional<BundleVideo> exportable_video(const RowData& row_data) const;
    // The rows the Videos tab's Export menu acts on: the selected rows with
    // a finished run (exportable_video), else, with none selected, every one.
    std::vector<int> export_menu_rows() const;
    // Whether rows are selected in the Videos table.
    bool rows_selected() const;
    // The archive of the rows (export_menu_rows) as they are now, those with
    // every ticked metric scored (or failed on the run, scored_video): this
    // video's, the selected ones', or all the videos' (export_all_videos)
    // with none selected. Into `folder` (the Export panel's), or where a
    // dialog asks.
    void export_rows(const std::optional<std::filesystem::path>& folder = std::nullopt);
    // The archive of `rows` (Videos table rows), those scored: one's alone,
    // several's together.
    void export_rows_of(std::vector<int> rows, const std::optional<std::filesystem::path>& folder);
    // The menu's export of one kind, of its rows as they are now.
    void export_rows_as(SavedResultsPanel::Export kind);
    // Saves `document` (Export results') in Settings' Quick saves formats,
    // into the export folder, named after `name`: a save button's results.
    void quick_save_results(nlohmann::ordered_json document, const QString& name);
    // The Videos card's save button: the selected rows' results (else every
    // scored row's), what it would save, and why it cannot.
    void save_rows_results();
    QString rows_save_text() const;
    // The Videos table's quick grabs that cannot be made now, with why
    // (SavedResultsPanel::add_quick_grabs).
    std::map<SavedResultsPanel::Export, QString> videos_refused() const;
    // What an export holds, by Settings' Exports include: for one video, its
    // results (alone in the document) and its weak segments; for several,
    // the run's results document and their weak segments report; and the
    // graphs, of each (and all together, with several). Named after `name`.
    struct ExportPlan {
        std::vector<BundleVideo> videos;
        std::filesystem::path reference;
        std::vector<BundleFile> files;
        std::vector<FrameFiles> frames;  // made as they are written
        bool graphs = false;
        bool several = false;
        QString name;
        SavedBitrates saved_bitrate{};  // PendingBundle's (export_queue.h)
    };
    ExportPlan export_plan(std::vector<BundleVideo> videos, const std::filesystem::path& reference,
                           const std::function<nlohmann::ordered_json()>& document, const SegmentRules& rules,
                           bool several, const QString& name);
    // Saves `plan` as Settings' Exports include say (a .zip file, or loose
    // files): where a dialog asks, or into `folder` (the Export panel's, or
    // the after-run export's), its names numbered where taken. `automatic`:
    // the after-run export, which says nothing unless it fails.
    void save_export(ExportPlan plan, const std::optional<std::filesystem::path>& folder, bool automatic = false);
    // The archive of the video of `row`, and of all the videos (the Videos
    // tab's run, every video Export results lists): into `folder`, or where
    // a dialog asks.
    void export_this_video(int row, const std::optional<std::filesystem::path>& folder = std::nullopt);
    void export_all_videos(const std::optional<std::filesystem::path>& folder = std::nullopt);
    // The Saved results tab's: the comparisons selected.
    void export_saved_contents(const std::vector<LoadedSavedResult>& results,
                               const std::optional<std::filesystem::path>& folder = std::nullopt);
    // The tab bar's Export panel (export_panel.h): made once, its questions
    // answered by the window, as the tab open has them.
    void build_export_panel();
    ExportPanel::Videos export_panel_videos() const;
    void export_from_panel(bool selection);
    // The bitrate the Saved results tab's exports draw for the selected
    // comparisons' files that are not those their scores were saved for
    // (gone, or another file there now): as it was saved with them
    // (graph_bundle.h's saved_bitrates; `videos` are the results', in order).
    SavedBitrates saved_bitrates(std::vector<BundleVideo>& videos,
                                 const std::vector<LoadedSavedResult>& results) const;
    // Settings > Storage > After each run, for a video just scored: what
    // Exports include, next to it or in the export folder.
    void export_automatically(const RowData& row_data);
    // The same once `row_data`'s entry is whole: a video's own row, or the
    // row a CVVDP display row scores for (its entry lists the display's
    // scores), exported once it and each display row of its in the run have
    // ended. Until then it waits in auto_export_waiting_, which the run's
    // end exports as they are (a display that failed or was cancelled).
    void export_when_whole(const RowData& row_data);
    // The document Export results makes with `row_data`'s video alone.
    std::optional<nlohmann::ordered_json> row_document(const RowData& row_data) const;

    // ------------------------------------------------------------ the scores
    std::vector<std::string> reusable_metric_keys(const RowData& row_data) const;
    MetricResultSet kept_saved_scores(const RowData& row_data) const;
    bool has_requested_results(const RowData& row_data) const;
    static bool backend_matches(const RowData& row_data, const std::string& key, const MetricProvenance& provenance);
    static QString other_scale_note();
    static std::optional<VshipBuild> other_vship_build(const RowData& row_data, const MetricProvenance& provenance);
    static std::optional<double> score_of(CompletedRun& run, int column);
    static QString identical_frames_note(CompletedRun& run, int column);
    QString cvvdp_note(const RowData& row_data) const;
    static QString crop_detail(const QString& label, const VideoInfo& info, const std::optional<CropBox>& crop);

    // ---------------------------------------------------- the run (main_window_run.cpp)
    // The status line during a run says how much is done; this holds
    // something else there: "Paused" before the counts, or a message alone
    // ("Cancelling...").
    enum class RunHold { none, paused, message };

    std::vector<int> checked_rows() const;
    void on_run_clicked();
    // on_run_clicked's parts.
    bool ready_to_run(const std::vector<int>& checked);
    void show_already_scored(const std::vector<int>& checked, long long count);
    std::optional<std::vector<VmafJob>> plan_jobs(const std::vector<int>& rows,
                                                  std::vector<std::shared_ptr<RowData>>& job_rows);
    std::variant<VmafJob, QString> job_for(const RowData& row_data) const;
    void begin_run(const std::vector<int>& checked, std::vector<std::shared_ptr<RowData>> job_rows,
                   long long already_scored);
    void start_run(std::vector<VmafJob> jobs);
    // A run that only counts saved_rows_'s frames, every checked row having
    // its scores; and its end (on_run_ended).
    void start_count_run(const std::vector<int>& checked);
    void end_count_run();
    // Where job_rows_'s `row_data` saves its scores, as the run starts: none
    // for a raw stream's reference or a raw YUV file, which the saved scores
    // cannot know again.
    std::optional<SaveTarget> save_target_of(const RowData& row_data) const;
    // Where a saved row's result `run` is saved again once its frames are
    // counted: as save_target_of, with only the metrics its saved scores held.
    std::optional<SaveTarget> resave_target_of(const RowData& row_data, const CompletedRun& run) const;
    // Each event of the run, on the window's thread, to its handler.
    void on_run_event(const RunEvent& event);
    void on_job_scores(const run_events::JobScores& scores);
    void on_scores_saved(std::size_t job, const std::filesystem::path& folder);
    void on_counting_saved(std::size_t count);
    void on_saved_counted(const run_events::SavedCounted& counted);
    bool confirm_skipping(const std::vector<std::pair<std::shared_ptr<RowData>, QString>>& skipped, bool others);
    bool confirm_long_cpu_perceptual(const std::vector<std::shared_ptr<RowData>>& job_rows);
    // Starts waiting for the GPU checks the run needs, unless they are done:
    // true while they are not, the run then starting by itself.
    bool wait_for_gpu_checks(const std::vector<int>& checked);
    void stop_waiting_for_gpu_checks();
    // The checked rows' and the reference's film grain choices, made before
    // the run: Settings' default, or asked. False when the run does not start
    // now: the question was cancelled, or the saved scores of rows whose
    // choice changed are looked up first (the run then starts by itself).
    bool settle_film_grain(const std::vector<int>& checked);
    // The frame rates the checked rows and the reference still lack, asked for
    // before the run. False when the question was cancelled: the run does not start.
    bool settle_frame_rates(const std::vector<int>& checked);
    bool wait_for_saved_scores();
    void stop_waiting_for_saved_scores();
    // While a run waits for something before it starts: Run off, Cancel on,
    // and the status line saying what (put back after, unless it changed).
    void show_waiting_to_run(const QString& text);
    void stop_showing_waiting_to_run(const QString& text);
    void refresh_metric_cells();
    void on_vship_checked();
    void set_run_ui_active(bool active);
    // Called from the writes' thread: locks run `run`'s saved-scores folders.
    void add_run_folders(int run, std::vector<std::filesystem::path> folders, bool all);
    void on_cancel_clicked();
    void on_pause_clicked();
    void on_job_started(int index);
    void redraw_job_lines();
    void mark_job_over(int index);
    QString job_label(int index) const;
    void update_run_status();
    // The queue's line on the status line during a run: its counts and the
    // time it has taken, "Paused" before them while paused.
    QString queue_line() const;
    std::optional<double> run_elapsed() const;
    QString run_end_message() const;
    QString run_summary(int running, int total) const;
    void pause_free_rates(int index, std::vector<TaskSnapshot>& tasks);
    void on_task_progress(int index, std::vector<TaskSnapshot> tasks);
    void note_fallbacks(int index, const std::vector<TaskSnapshot>& tasks);
    QString with_fallbacks(int index, const QString& detail) const;
    int fallback_count() const;
    void on_run_tick();
    void render_job_progress(int index);
    std::optional<int> row_index_of(const RowData* row_data) const;
    void on_result_updated(int index, const ComparisonResult& result);
    // `failures`: the metrics that failed beside the result's (a video
    // partly failed), known to the row before it is exported.
    std::optional<int> on_job_finished(int index, const ComparisonResult& result, bool final = true,
                                       const MetricFailures& failures = {});
    // The run's record, completed as the run ends (run_record_).
    void complete_run_record();
    // This machine, with the FFmpeg the window found.
    MachineFacts current_machine() const;
    // on_job_finished's part.
    std::shared_ptr<CompletedRun> make_completed_run(const RowData& row_data, const ComparisonResult& result,
                                                     const QString& label, bool final);
    void on_job_partially_failed(int index, const ComparisonResult& result, const QString& message,
                                 const QString& stderr_tail, const MetricFailures& failures);
    void on_job_failed(int index, const QString& message, const QString& stderr_tail);
    void on_all_finished();
    // Sends the run's notification, where Settings > Notifications asks for
    // one (on_all_finished), and says how it went in the status bar and log.
    void notify_run_end();
    // The run has ended, its saves written: on_all_finished (end_count_run
    // for a count run), then the run is let go, and with it its jobs and the
    // results they carry.
    void on_run_ended();

    Settings settings_;
    Settings saved_settings_;  // as settings.json holds them (settings_changed)
    // The process's (session.h): the saved scores' services, set up from
    // settings_ as they change (use_saved_scores, recognise_test_remuxes)
    // and from the FFmpeg found (use_tools).
    Session& session_;
    std::optional<VideoInfo> source_info_;
    // The rows, in the table's order. Held by pointer: work that outlives a
    // reorder (a probe, a run) finds its row by identity or by path, never
    // by position.
    std::vector<std::shared_ptr<RowData>> rows_;
    // The reads of videos under way (start_read), by number, each until its
    // last answer; and whether every video of it has been read (its lane
    // taken), after which it only samples rates, which nothing waits for.
    struct ReadBatch {
        std::shared_ptr<VideoReads> reads;
        bool lane_taken = false;
    };
    std::map<int, ReadBatch> read_batches_;
    int next_read_batch_ = 0;
    // The videos whose saved scores are looked up again once their probe
    // lane ends: reading them changed what the scores are filed under.
    std::vector<std::filesystem::path> probed_lookups_;
    std::optional<int> source_read_;  // the reference's last read: a newer choice cancels its rate sample
    int source_probe_generation_ = 0;
    std::optional<std::filesystem::path> source_reading_;  // the reference being read, until it is
    std::set<int> columns_to_fit_;
    QStringList reference_drop_;  // the files a drag over the reference box carries
    QString reading_text_;        // the status line's "Reading..." while it shows
    bool run_active_ = false;
    int run_number_ = 0;  // counts runs: a run's saved-scores folders, told later, are its own (set_run_ui_active)
    bool defaults_changed_in_run_ = false;  // Settings' defaults changed during a run: applied as it ends
    bool closing_ = false;
    bool frame_compare_sync_due_ = false;  // sync_frame_compare_soon asked, not yet done
    // Since the window was first asked to close: a notification still being
    // sent holds the close this long at most (notification_close_wait_ms).
    QElapsedTimer close_clock_;
    static constexpr qint64 notification_close_wait_ms = 3000;
    bool asking_frame_rates_ = false;           // a frame rate question is open
    bool reference_frame_rate_asked_ = false;   // RowData::frame_rate_asked, for the reference
    // Whether Vship-fast's metrics were last found to run on 5.1.2 here
    // (on_vship_checked).
    bool vship51_in_use_ = false;
    // The window, for the thread that looks for the videos open last time
    // (restore_open_videos), which may outlive it: nullptr once it is gone.
    struct OpenVideosLookup {
        std::mutex mutex;
        MainWindow* window = nullptr;
    };
    std::shared_ptr<OpenVideosLookup> open_videos_lookup_;
    // From restore_open_videos until reopen_videos: the table does not hold
    // the videos open last time yet, so they are not saved over.
    bool open_videos_restoring_ = false;
    // save_open_videos once the window is next idle: one write for every
    // change to the videos that lands in one go.
    QTimer* open_videos_timer_ = nullptr;
    bool syncing_panel_ = false;
    bool syncing_table_ = false;
    bool theme_refresh_due_ = true;  // until the window is built
    std::optional<std::tuple<bool, unsigned, unsigned>> theme_applied_;
    // The contrast theme's colours when the theme was last applied: turning
    // one on or off, or changing it, changes no palette the app set.
    std::optional<theme::SystemColours> contrast_applied_;
    std::optional<int> sort_column_;
    Qt::SortOrder sort_order_ = Qt::AscendingOrder;

    // What a newly added row starts with: each row's own settings are edited
    // in the Options panel.
    VmafOptions default_options_;
    std::set<std::string> default_extra_metric_keys_;
    std::set<std::string> hidden_metrics_;

    // The Options panel, the rows it edits (the selected ones, top to
    // bottom), and the GPUs found here, which it offers.
    OptionsPanel* options_panel_ = nullptr;
    std::vector<int> panel_target_rows_;
    std::vector<GpuVendor> detected_gpu_vendors_;
    // Opens the CVVDP display editor and waits for it (exec); the tests
    // answer it in its place, as a user would.
    std::function<int(CvvdpDisplayDialog&)> run_cvvdp_dialog_;
    // The other dialogs that wait for the user, which the tests answer in
    // the user's place.
    Dialogs dialogs_;

    // The lookup of saved scores under way: the rows it was asked about, and
    // a number each lookup raises, with which the window refuses the answers
    // of one it replaced (they were for the reference and settings then).
    std::optional<Lookup> cache_lookup_;
    int next_lookup_ = 0;  // of every lookup
    std::vector<std::filesystem::path> cache_lookup_paths_;
    // Rows the lookup could tell for a remux of a saved encode only by
    // reading their whole test stream, and the lookup that does so once the
    // others are in (start_stream_check): nothing waits for it, and a run
    // cancels it.
    std::vector<std::filesystem::path> stream_check_paths_;
    std::optional<Lookup> stream_check_;
    std::vector<std::filesystem::path> stream_checking_paths_;  // the rows it reads
    // The status line's text about a stream being read, to be taken down
    // when the reading ends if nothing replaced it.
    QString stream_status_;
    int cache_generation_ = 0;
    FileWrites* file_writes_ = nullptr;
    // Test streams read after their scores are saved: shared with the writes
    // that queue them, which can outlive the window's other members.
    std::shared_ptr<StreamRecords> stream_records_;

    // The run under way, or the last one, by its jobs' indexes. Its jobs'
    // rows are held as rows, not positions, so that a row moved or removed
    // during the run never takes another's result; with the options and
    // display each job started with, and where it saves its scores. The run
    // is under way until it is let go (on_run_ended).
    std::unique_ptr<ComparisonRun> run_;
    std::vector<std::shared_ptr<RowData>> job_rows_;
    // Rows whose after-run export waits for their CVVDP display rows (export_when_whole).
    std::vector<std::shared_ptr<RowData>> auto_export_waiting_;
    std::vector<VmafOptions> job_options_;
    std::vector<CvvdpSettings> job_cvvdp_;
    std::vector<std::optional<SaveTarget>> job_saves_;
    // The checked rows answered by saved scores alone whose frames the run
    // counts after its jobs (RunRequest::saved), each with the result whose
    // copy it counts: a row that has another by then keeps that one.
    struct SavedRow {
        std::shared_ptr<RowData> row;
        std::shared_ptr<CompletedRun> counted;
    };
    std::vector<SavedRow> saved_rows_;
    // Whether the run only counts saved_rows_'s frames (start_count_run), and
    // whether it is counting them now (run_events::CountingSaved).
    bool counting_only_ = false;
    bool counting_saved_ = false;
    QString status_before_count_run_;
    int run_failed_count_ = 0;
    Notifier* notifier_ = nullptr;  // made at the first run-end notification
    int run_partial_count_ = 0;  // videos with some metrics failed, the rest scored
    int run_skipped_ = 0;        // ticked videos left out, as they had every score
    bool run_was_cancelled_ = false;
    // The run's clock, in seconds: started, paused in all, paused since.
    std::optional<double> run_started_at_;
    double paused_total_ = 0;
    std::optional<double> paused_since_;
    // The run's record, completed as it ends, and each job's facts
    // (run_events::JobFacts), for the CompletedRuns it makes.
    std::shared_ptr<RunRecord> run_record_;
    std::vector<std::shared_ptr<const RunFacts>> job_facts_;
    RunHold run_hold_ = RunHold::none;
    QString run_hold_message_;
    // The run's bookkeeping of its videos, by job index; emptied as a run
    // starts (reset).
    struct RunProgress {
        std::vector<int> running;  // in the order they started
        std::set<int> finished;
        // Each video's line: the latest state of its tasks, what it shows
        // apart from its figures, and whether its figures are due on the next
        // tick.
        std::map<int, std::vector<TaskSnapshot>> tasks;
        std::map<int, QStringList> line_parts;  // its metric groups' parts, for the progress button's tooltip
        std::map<int, LineShape> line_shape;
        std::set<int> lines_due;
        // Each video's GPU fallbacks (a GPU route that failed, and where its
        // metrics went instead), as the engine says them (fallback_note): on
        // its row once it is over, and counted in the run's end message.
        std::map<int, std::vector<std::string>> fallbacks;
        // Each running task's recent progress on the run's clock, by job,
        // task and pass: (seconds, frames done).
        std::map<std::tuple<int, std::string, long long>, std::deque<std::pair<double, long long>>> rate_samples;

        void reset() { *this = RunProgress(); }
    };
    RunProgress run_progress_;
    QTimer* run_tick_timer_ = nullptr;
    // apply_best_worst once the window is next idle: one pass over the table
    // for every change that lands in one go (a run's results, the saved
    // scores', rows removed).
    QTimer* best_worst_timer_ = nullptr;
    // Seconds on a steady clock; a clock of their own in the tests.
    std::function<double()> clock_;

    QFrame* ffmpeg_banner_box_ = nullptr;  // the banner: the warning glyph and ffmpeg_banner_
    QLabel* ffmpeg_banner_ = nullptr;
    QPushButton* locate_ffmpeg_button_ = nullptr;
    QPushButton* download_ffmpeg_button_ = nullptr;  // Windows only
    FfmpegDownload* ffmpeg_download_ = nullptr;  // while one runs
    // FFmpeg's setup while it is open: the one dialog for an ffmpeg the app
    // can't use, where what goes wrong on the way is said (issue #239).
    QPointer<FfmpegSetupDialog> ffmpeg_setup_;
    // Opens it (or keeps it open), `problem` on its line; empty: none.
    void open_ffmpeg_setup(const QString& problem = {});
    // What it says is wrong, from tools_status_.
    QString ffmpeg_setup_text(const ToolsStatus& status) const;
    QuietTabWidget* tabs_ = nullptr;
    QGroupBox* files_box_ = nullptr;
    QLineEdit* source_edit_ = nullptr;
    QPushButton* source_browse_button_ = nullptr;
    QLabel* source_info_label_ = nullptr;
    QPushButton* metrics_button_ = nullptr;
    QLabel* metrics_count_label_ = nullptr;  // "x of y shown", beside metrics_button_
    FillColumnTable* distorted_table_ = nullptr;
    CheckableHeaderView* metric_header_ = nullptr;
    QPushButton* remove_all_button_ = nullptr;
    QPushButton* remove_selected_button_ = nullptr;  // locked during a run, the rows' remove marks with it
    QPushButton* start_over_button_ = nullptr;
    // Beside them: an armed button's line, else the resolution tests a new
    // reference removed.
    QLabel* footer_note_ = nullptr;
    // The test videos that do not last as long as the reference: a warning
    // on Calculate metrics' line, which it stops (show_footer_note).
    WarningNote* run_notice_ = nullptr;
    QString length_note_;
    QString length_note_tip_;
    // Calculate metrics refused every ticked video ("Nothing calculated"):
    // on that line instead of the length note, until the button is clicked
    // again or the videos change.
    QString refused_note_;
    QString refused_note_tip_;
    // The resolution tests the last reference chosen removed, the old
    // reference's: said until the table next changes.
    QString removed_note_;
    QString removed_note_tip_;
    // Remove all and Start over are clicked twice (click_twice.h).
    ClickTwice* click_twice_ = nullptr;
    QCheckBox* highlight_check_ = nullptr;
    std::vector<QWidget*> file_action_widgets_;
    QPushButton* run_button_ = nullptr;
    QPushButton* pause_button_ = nullptr;
    QPushButton* cancel_button_ = nullptr;
    QPushButton* load_button_ = nullptr;
    QPushButton* add_files_button_ = nullptr;
    std::map<std::string, QAction*> shortcut_actions_;  // add_shortcuts', by action id (key_bindings.h)
    // The list of the window's keys (shortcuts.h), made when first shown.
    ShortcutsDialog* shortcuts_dialog_ = nullptr;
    // The panels' answers (PanelHosts), made before the panels.
    std::unique_ptr<PanelHosts> hosts_;
    // The videos' colours, shared by the graphs, and Metric Graphs.
    VideoColors* video_colors_ = nullptr;
    GraphPanel* graph_panel_ = nullptr;
    WorstFramesTab* worst_tab_ = nullptr;
    FrameComparePanel* frame_compare_panel_ = nullptr;
    BitratePanel* bitrate_panel_ = nullptr;
    BdRatePanel* bd_rate_panel_ = nullptr;
    // The update check, and the newer release it offers (update_offer.h).
    UpdateOffer* update_offer_ = nullptr;
    TitleBar* title_bar_ = nullptr;          // Windows: the window's own title bar
    TitleButtons* title_buttons_ = nullptr;  // the progress, theme and update buttons
    RunBadge run_badge_;                     // what the progress button shows
    bool ticks_check_due_ = false;           // check_ticks_soon's, until it runs
    // The GPU checks a run is waiting for (wait_for_gpu_checks), while it is,
    // and what the status line said before it waited for something.
    QFutureWatcher<void>* gpu_check_watcher_ = nullptr;
    QString status_before_waiting_;
    // Whether a run asked for waits for the saved scores of rows whose film
    // grain choice changed (settle_film_grain).
    bool run_waits_for_saved_scores_ = false;
    // The Settings tab, and the latest check of FFmpeg, which it shows.
    SavedResultsPanel* saved_results_panel_ = nullptr;
    // Built when first wanted (settings_panel()): nullptr until then. What
    // only shows the settings in it waits, as building it reads them.
    SettingsPanel* settings_panel_ = nullptr;
    ScrollingPage* settings_page_ = nullptr;
    ToolsStatus tools_status_;
    // The rows ticked when the run started, those already scored too: their
    // results go to the graph when it ends.
    std::vector<std::shared_ptr<RowData>> checked_rows_for_run_;
    // The test videos' card's save button (issue #224).
    SaveButton* videos_save_ = nullptr;
    // The tab bar's right end (build_tab_corner), and the indicator there
    // that says how each export went.
    QWidget* tab_corner_ = nullptr;
    ExportIndicator* export_indicator_ = nullptr;
    // The Export button there, and its panel.
    QPushButton* tab_export_button_ = nullptr;
    ExportPanel* export_panel_ = nullptr;
    // Graph exports waiting for their bitrate (export_queue.h).
    ExportQueue* export_queue_ = nullptr;
    QLabel* status_label_ = nullptr;
    JobLines job_lines_;  // one line per running video, under the Run button
    // Last, so that it goes first: no read's or lookup's answer reaches a
    // window being destroyed.
    BackgroundTasks tasks_;
};

}  // namespace vml::app
