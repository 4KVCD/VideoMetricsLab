// The main window (the Python app's vmaf_app/ui/main_window.py): the user
// picks a reference video and one or more test videos, sets the options for
// each, runs the metrics, and browses and compares the results.
//
// The test videos are a table: each row shows the file, its media
// information and its scores. Each row has its own VmafOptions (crop
// handling, model, GPU decoding and so on), not one setting shared by all.
//
// The rows' data and the reference are a RowsModel (rows_model.h).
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

#include <filesystem>
#include <functional>
#include <future>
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

#include "black_bars_ahead.h"
#include "callout.h"
#include "waiting_note.h"
#include "dialogs.h"
#include "export_indicator.h"
#include "export_panel.h"
#include "graph_bundle.h"
#include "job_lines.h"
#include "quick_save.h"
#include "results_export.h"
#include "saved_results_panel.h"
#include "theme.h"
#include "row_additions.h"
#include "row_state.h"
#include "rows_model.h"
#include "saved_lookups.h"
#include "window_run.h"
#include "run_badge.h"
#include "shortcuts.h"
#include "window_reads.h"
#include "worst_frame_list.h"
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
class Exports;
class FrameComparePanel;
struct FrameComparisonEntry;
class FillColumnTable;
class FlowLayout;
class GraphPanel;
class WorstFramesTab;
class Notifier;
class OptionsPanel;
enum class PanelField;  // panel_field.h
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

// Lining up by content's rules for one row (main_window_alignment.cpp),
// against the reference chosen (none: nothing chosen).
// Whether `row_data`'s range is still the one its alignment check set, in
// either unit (frames at `fps`, the reference's): alignment_range_set the
// range alone, alignment_range_kept its leads too.
bool alignment_range_set(const RowData& row_data, double fps);
bool alignment_range_kept(const RowData& row_data, double fps);
// Whether the row's pair is to be checked: its length alone differs from the
// reference's (with Settings' align_by_content), or a lead typed as a time
// asks for a check around it.
bool alignment_due(const RowData& row_data, const std::optional<VideoInfo>& reference, bool align_by_content);
// Settings' align_by_content and align_whole_video.
struct AlignmentSettings {
    bool by_content = true;
    bool whole_video = true;
};
// What start_alignment_checks does for one row, as settle_alignment says.
struct AlignmentStep {
    bool cleared = false;  // the range a check set taken away: of another reference, or around another place
    bool start = false;    // a check to start
    bool apply = false;    // the common length found, to apply as the row's range
};
// The row's check brought in line with the reference and settings now: one
// of another reference, other black bars, another place or other whole reads
// forgotten; one no longer due dropped; during a run (`run_active`), one
// under way put off until its end. Says what is left to do.
AlignmentStep settle_alignment(RowData& row_data, const std::optional<VideoInfo>& reference,
                               AlignmentSettings settings, bool run_active);

// The rows in the order `list` lists them (`row_of`: a path's row, as the
// window finds it), each once, then the rows it does not list in their order.
std::vector<int> listed_order(const ComparisonList& list,
                              const std::function<std::optional<int>(const std::filesystem::path&)>& row_of,
                              int row_count);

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

// How the window keeps the PC from sleeping while a run goes on
// (platform::keep_system_awake). The tests put a stand-in in its place, so
// that no test holds the real request.
void set_keep_awake(std::function<bool(bool awake)> keep_awake);

class MainWindow : public QMainWindow {
    Q_OBJECT

public:
    // With the settings the program read as it started (main.cpp), so that
    // they are read once, and the process's Session (session.h), which must
    // outlive the window. `tools_checked`: check_tools of those settings,
    // begun as the program started, the start's check (check_ffmpeg).
    MainWindow(Settings settings, Session& session, std::future<ToolsStatus> tools_checked = {});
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
    friend class CantStartTest;      // the "Can't start yet" tests (tests/app)
    friend class WindowCloseUnseen;  // a close with no run, held by slow work (tests/app)
    friend class WindowCloseRemembered;  // a close as the remembered videos are reopened (tests/app)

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
    // build_ui's parts, in the order it calls them: the FFmpeg banner's row
    // and the status line, laid out in `root`, then each tab's page.
    void build_banner_row(QVBoxLayout* root);
    void build_status_row(QVBoxLayout* root);
    void build_videos_tab();
    void build_graph_tab();
    void build_worst_frames_tab();
    void build_video_compare_tab();
    void build_bitrate_tab();
    void build_bd_rate_tab();
    void build_saved_results_tab();
    void build_settings_tab();
    // Settings' Export folder, read at each export: every save dialog starts there.
    std::function<std::string()> export_dir_setting() const;
    // The constructor's parts: the settings that decide the session, in the
    // log; and the window's place and size as Settings remember them.
    void log_settings() const;
    bool restore_geometry();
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
    std::vector<QWidget*> add_file_buttons(FlowLayout* buttons);
    QWidget* build_run_panel();
    void theme_changed();
    void apply_theme_colours();
    void close_when_idle();
    // closeEvent's steps. Whether the close goes on: false where a run was
    // to be stopped and the user kept it running.
    bool ask_close_during_run(QCloseEvent* event);
    // The first close: the window's work told to stop.
    void start_closing();
    // Whether the close is held (the event ignored) for work, a write or a
    // notification still to end; the window closes itself once they have.
    bool hold_close(QCloseEvent* event);
    // The window's place and size and the videos, kept where Settings ask.
    void remember_on_close();
    void restart_if_asked();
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
    // Why an action did nothing, plain and fading ("...nothing to run.");
    // `from`, its sender (note_from), replaces that sender's own failure.
    void notify_info(const QString& text, const QString& from = {});
    // Offers to restart the app for a setting that shows only then (`what`
    // says which); during a run, a note kept in the title bar instead.
    void offer_restart(const QString& what);
    QString restart_note_;  // the kept note of a restart to make, taken away if the setting goes back
    bool restart_on_close_ = false;  // Restart now chosen: started again as the window closes
    // Settings imported (Settings > General > Import settings): restarted as
    // for Restart now, without saving the window's place, size and videos
    // over the settings imported.
    bool restart_for_import_ = false;
    dev::Overlay* dev_overlay_ = nullptr;  // with VML_DEV=1 only
    int dev_fake_step_ = 0;                // the faked state next (next_fake_state)
    // The next run started is faked (dev_tools.h): taken by start_run.
    FakeRun fake_run_{};                // none
    bool dev_fake_run_active_ = false;  // the run under way is a faked one
    QPointer<FfmpegSetupDialog> dev_fake_setup_;  // the faked "can't start" setup, while it is shown
    // A failure, kept until clicked; `details`, where set, the whole reason
    // in its tooltip (a file that would not import, a video that would not
    // read).
    void notify_failed(const QString& text, const QString& details = {}, const QString& from = {});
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
    // The tab bar's corner (Export) right after the tab bar in the Tab
    // order, and the status line's indicator after every tab's own controls.
    void put_tab_order_ends();

    // ------------------------------------------------------- Video Compare
    // Makes Video Compare list every row it can show, scored or not.
    void sync_frame_compare();
    // The same, once the events already queued have been handled: saved
    // scores arrive a row at a time, and each sync goes over every row.
    void sync_frame_compare_soon();
    // The Videos list handed to the videos' looks (VideoColors::set_list), as soon as
    // rows change: their slots, the reference gray.
    void sync_video_looks();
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
    // progress, or how it ended, with its panel's details.
    void show_progress_badge();
    // The panel's details during a run: the queue's line (queue_line), after
    // the status line's message while it has one (the counting at the end),
    // then each video in progress with its metric groups' lines, as on its
    // own line.
    QString running_tooltip() const;
    // The panel's details of a run that ended: its end message and counts, and each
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
    // A path typed into the reference box read as the reference (Enter, or
    // the box left; `asked`: as Enter, by Calculate metrics). False where it
    // is no file, which was then said.
    bool on_source_path_entered(bool asked = false);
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
    // Whether the reference has a resolution test of `target` (its width and
    // scaling algorithm) in the list already.
    bool resample_test_added(const ResampleTarget& target) const;
    // A resolution test's row for `entry` (resolution_test_entry's): with
    // `whole_entry`, all of its choices (a comparison file's), else only its
    // target, the rest a new row's.
    void add_resample_row(const ComparisonEntry& entry, bool whole_entry);
    void set_resample_row_info(int row, const ResampleTarget& target);
    // How the window's videos are read: with the tools Settings find, the
    // first frames as `scan` says, and nothing a file does not record.
    ReadRules read_rules(StreamScan scan) const;
    void start_media_probe(const std::vector<std::filesystem::path>& paths);
    // Starts reading `paths` as `scan` says (read_batches_), with `answers`;
    // returns the read's number, by which it is found while it runs.
    int start_read(const QStringList& paths, StreamScan scan, ReadAnswers answers);
    // `answers` as read `batch` gives them: its state in read_batches_ kept,
    // and a run waiting for the videos told (reads_progressed).
    ReadAnswers batch_answers(int batch, ReadAnswers answers);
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
    // Starts the black-bar detection a run would wait for, of each video read whose
    // Black bars detect them, in the background (main_window_rows.cpp).
    void detect_bars_ahead();
    void on_rate_estimated(const RateEstimated& estimated);
    void on_source_lane_probed(int generation);
    // The current rate of `info`'s file, as the reference or a row has it
    // now, into `info`; unchanged when no row or reference is that file.
    void set_row_bitrate(int row, const VideoInfo& info);
    // Asks the frame rate of the videos just added that have none (raw streams
    // that store none), and of the reference.
    void ask_new_frame_rates();
    // The warning on Calculate metrics' line of the test videos whose length
    // is not the reference's (none: no warning), and each one's Media info
    // mark, found again from the rows and the reference as they are now:
    // after videos are added or removed, a new reference, a range edited, or
    // a run.
    // `whole` false: the note alone, for a check's progress (its rows' cells and the checks as they were).
    void refresh_length_note(bool whole = true);
    bool length_note_plain_ = false;  // the length note says only what went well (refresh_length_note)
    // Lining up by content (main_window_alignment.cpp, KI-28): each row whose
    // length alone differs from the reference's (alignment_due) is checked
    // in the background, once for that reference; a check of another
    // reference, or for a row now not due, is stopped. Called from
    // refresh_length_note, as the rows and the reference change.
    void start_alignment_checks();
    bool alignment_due(const RowData& row_data) const;
    void start_alignment_check(const std::shared_ptr<RowData>& row_data);
    void on_alignment_progress(const std::weak_ptr<RowData>& row, int id, double share);
    void on_alignment_ended(const std::weak_ptr<RowData>& row, int id, std::optional<PairAlignment> found,
                            const QString& error, bool cancelled, bool whole_read_needed = false);
    // Its common length set as the row's range, its scores looked up again.
    void apply_common_length(int row, const ComparedRange& range, const AlignmentLeads& leads);
    // What the length note and the Media info cell say of a row's alignment;
    // empty where it has none for this reference.
    QString alignment_line(const RowData& row_data) const;
    // The same line, and what kind of thing it says: a check under way, what went well (said plainly), or a
    // warning.
    struct AlignmentNote {
        enum class Kind { none, checking, good, warning };
        QString text;
        Kind kind = Kind::none;
    };
    AlignmentNote alignment_note(const RowData& row_data) const;
    // Whether the row's range is still the one its check set, in either unit.
    bool alignment_range_kept(const RowData& row_data) const;
    QString alignment_mark(const RowData& row_data) const;
    // Whether a row's alignment is of this reference and still checked.
    bool being_aligned(const RowData& row_data) const;
    // The checks of `checked` rows stopped (Cancel while a run waited for
    // them) are started again: a click on Calculate metrics asks for them.
    void restart_stopped_alignments(const std::vector<int>& checked);
    // Cancel while a run waits for the checks of `checked` rows stops them.
    void stop_alignments(const std::vector<int>& checked);
    // A checked row whose alignment is not sure: said over Calculate metrics,
    // with "Score the common length anyway" where that is safe. Whether one was.
    bool call_for_alignment(const std::vector<int>& checked);
    // Why a row whose alignment found no common length is not compared; empty otherwise.
    // Why a pair isn't lined up when that needs whole reads, turned off (RowAlignment::State::needs_whole_read).
    QString whole_read_note() const;
    // Said after "not found" where the whole reference wasn't searched for want of whole reads.
    QString whole_search_note() const;
    QString alignment_refusal(const RowData& row_data) const;
    // Whether the row's range is the one its alignment set, whatever its leads now are.
    bool alignment_range_set(const RowData& row_data) const;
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
    // The footer's note: Start over's line while it is armed
    // (click_twice_), else the length note.
    void show_footer_note();
    // The rows all removed, and (Start over) the reference cleared too: the
    // window as it starts, but for its settings.
    void remove_all_rows();
    // The Bitrate Viewer follows the Videos list, as Metric Graphs' lines do
    // (BitratePanel::follow_videos): a run's file no longer the reference,
    // a test video or a file a row's scores are of leaves it; with
    // `everything` (Start over), every file leaves.
    void bitrate_viewer_follows_videos(bool everything = false);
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
    // Takes out of `scores` the planes whose columns are not shown (the
    // planes are saved with their metrics), as a row shows them: a run's
    // result, and saved scores found for a row.
    void drop_hidden_planes(MetricResultSet& scores) const;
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
    // remux (lookups_' due rows), after the others; and its end.
    void start_stream_check();
    void cancel_stream_check();
    void on_stream_check_finished(bool was_current);
    // A stream being read said on the status line (only while no run uses
    // it), and taken down once done if it is still what the line says.
    void show_stream_status(const QString& text);
    void end_stream_status();
    void reload_saved_scores(const std::vector<int>& rows);
    // lookups_.interrupt(), and the stream status taken down with the stream
    // check it cancels.
    std::vector<std::filesystem::path> interrupt_lookups();
    void on_cache_lookup_finished(bool was_current);
    // What to look up for `row_data` in the saved scores.
    SavedScoresQuery saved_scores_query(const RowData& row_data) const;
    // Starts `lookup` (look_up_saved_scores) as a task with `answers`;
    // `finished` runs once its last answer has come (lookups_' Start).
    CancelToken start_lookup(SavedScoresLookup lookup, LookupAnswers answers, std::function<void()> finished);
    void on_saved_found(const SavedScoresFound& found);
    void on_other_displays_found(const OtherDisplaysFound& found);
    void show_table_menu(const QPoint& position);
    void recompute_rows(const std::vector<int>& rows, bool forget_saved = true);
    void on_saved_results_cleared();
    void drop_metric_results(int row, const std::vector<std::string>& keys);
    QString cvvdp_elsewhere_note(const RowData& row_data) const;

    // ------------------------------------- the Options panel (main_window_options.cpp)
    void write_panel_options(const VmafOptions& options);
    VmafOptions read_panel_options() const;
    void on_panel_field_edited(PanelField field);
    // on_panel_field_edited's steps.
    void remember_panel_choice(PanelField field, const VmafOptions& panel);
    std::vector<int> apply_field_to_rows(PanelField field, const VmafOptions& panel, double reference_fps);
    std::vector<int> switch_range_unit_of_rows(bool to_frames, double reference_fps);
    void forget_scores_decided_by(PanelField field, const std::vector<int>& changed);
    void on_model_changed(int index);
    void on_scale_direction_combo_changed(int index);
    // `row_data` as a comparison list entry, for the variant builders
    // (comparison_list.h), which the command line's test videos follow too.
    static ComparisonEntry entry_of(const RowData& row_data);
    // The other way: `entry`'s choices given to `row_data` (its file, options,
    // metric ticks, CVVDP display, the rows it is a variant of).
    static void take_entry(RowData& row_data, const ComparisonEntry& entry);
    int add_companion_row(int row, const ComparisonEntry& entry);
    void add_opposite_scale_direction_rows(const std::vector<int>& rows);
    // Whether a row of a path is in the list, for row_additions.h: the
    // paths as they are now, found at once (as row_index_of_path finds one).
    InList rows_in_list() const;
    // Why "Test both" would add nothing for the selected rows (translated),
    // or empty where it adds a row, or there is no reference (its click
    // says so).
    QString test_both_refusal() const;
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
    void add_to_graph(const std::vector<std::shared_ptr<CompletedRun>>& runs);
    // Video Compare at `frame` of the pair `identity` (a graph line's), or
    // why it cannot show it; with Worst frames' `list` to step through, if
    // opened from it.
    void show_in_video_compare(const std::string& identity, int frame, const WorstFrameList& list);

    // ------------------------ comparison files (main_window_comparison_file.cpp)
    void on_save_comparison();
    // The rows as a comparison list, with the metrics shown ticked, its
    // paths absolute: what Save comparison writes.
    ComparisonList list_of_rows() const;
    void on_open_comparison();
    void open_comparison(const std::filesystem::path& file);
    // Shows the metrics `list` asks for that Add/remove metrics hides, and
    // says which: the window calculates only the metrics it shows.
    void show_metrics_of(const ComparisonList& list);
    // The videos among files dropped on the window; a comparison file
    // dropped alone is opened.
    std::vector<std::filesystem::path> videos_of_drop(const QStringList& paths);
    void add_listed_variants();

    // -------------------------------------- saved runs (main_window_run_files.cpp)
    void on_load_saved_run();
    void load_saved_run(const std::filesystem::path& path);
    // The row of `path` that an imported run replaces removed, and its line
    // from Metric Graphs.
    void remove_replaced_row(const std::filesystem::path& path);
    void adopt_source_from_run(const ComparisonResult& result);
    void read_details_of_loaded_run(const ComparisonResult& result);
    void take_read_details_of_file(const Probed& probed);
    bool offer_to_switch_source(const ComparisonResult& result);
    bool offer_to_take_reference_film_grain(const ComparisonResult& result);
    std::vector<ExportedRun> exported_runs() const;

    // ------------------------------------- exports (main_window_exports.cpp)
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
    // The list of keys (F1), for the tab open; it follows the tab while open
    // (on_tab_changed).
    void show_shortcuts();
    TabKeys tab_keys(int index) const;
    // The scored test videos of the reference the Videos tab compares with,
    // in its order; a row's, when it is one of them.
    std::vector<BundleVideo> scored_videos() const;
    std::optional<BundleVideo> scored_video(const RowData& row_data) const;
    // The row whose scored video (scored_video) is Metric Graphs' line
    // `identity`; none for a line of a saved run loaded, or of a row whose
    // result is not one to export.
    std::optional<int> row_of_graph(const std::string& identity) const;
    // The rows of Metric Graphs' selected lines (row_of_graph), in its order.
    std::vector<int> graph_selection_rows() const;
    // The Saved results tab's exports of the comparisons it read.
    void export_saved_results(SavedResultsPanel::Export kind, const std::vector<LoadedSavedResult>& results);
    // The rules of the weak segment profile in use (Settings > Weak segments).
    SegmentRules saved_weak_rules() const;
    // The rules the archive finds weak segments by: the Export panel's
    // Weak segments by (the profile in use until another is picked).
    SegmentRules archive_rules() const;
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
    // The Videos card's save button: the selected rows' results (else every
    // scored row's), what it would save, and why it cannot.
    void save_rows_results();
    QString rows_save_text() const;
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
    // Settings > Storage > After each run, for a video just scored: what
    // Exports include, next to it or in the export folder.
    void export_automatically(const RowData& row_data);
    // The same once `row_data`'s entry is whole: a video's own row, or the
    // row a CVVDP display row scores for (its entry lists the display's
    // scores), exported once it and each display row of its in the run have
    // ended. Until then it waits in auto_export_waiting_, which the run's
    // end exports as they are (a display that failed or was cancelled).
    void export_when_whole(const RowData& row_data);
    // Export results' entries of `rows` (exported_runs).
    std::vector<ExportedRun> runs_of(const std::vector<int>& rows) const;
    // The results document of `runs` with the Videos tab's reference, made
    // off the window's thread (document_preparer).
    PrepareDocument runs_document(std::vector<ExportedRun> runs) const;
    // Saved Results' `results`' (saved_results_document).
    PrepareDocument saved_document(const std::vector<LoadedSavedResult>& results) const;
    // A file's bitrate statistics for the reports (BitrateLookup): a saved
    // comparison's as its bitrate was saved with it, else as the Bitrate tab
    // has read the file, else as a run file recorded them.
    std::optional<BitrateStats> bitrate_stats_of(const std::filesystem::path& file, bool reference,
                                                 const ComparisonResult& result,
                                                 const std::optional<std::filesystem::path>& saved_folder) const;
    BitrateLookup bitrate_lookup() const;
    // The saved bitrates' statistics loaded for the reports, by content
    // (saved_bitrate_stats): a reference of many saved comparisons is read
    // once. Kept for the session: a file's content has the same bitrate.
    mutable SavedBitrateStats saved_bitrate_stats_;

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
    // asked: Calculate metrics clicked or F5 pressed; false for a run that
    // waited and now starts by itself (the reference box is not read then).
    void on_run_clicked(bool asked);
    // on_run_clicked's parts.
    bool ready_to_run(const std::vector<int>& checked);
    void show_already_scored(const std::vector<int>& checked, long long count);
    // What stops a click, said over the control clicked (`anchor`), with
    // its fix (Callout): from the Videos tab, which a shortcut from another
    // tab switches to.
    Callout* call_out(QWidget* anchor, const QString& title, const QString& text,
                      std::optional<Callout::Action> action = std::nullopt,
                      std::vector<Callout::Outlined> outlined = {});
    // No reference: Browse..., the Reference box edged.
    void call_for_reference(QWidget* anchor);
    // No row checked (Check all, the tick boxes edged), or no row at all
    // (Add files).
    void call_for_checks();
    void check_all_rows();
    // Checked row `row` has no metric to calculate: Add/remove metrics, its
    // row edged.
    void call_for_metrics(int row);
    std::optional<std::vector<VmafJob>> plan_jobs(const std::vector<int>& rows,
                                                  std::vector<std::shared_ptr<RowData>>& job_rows);
    std::variant<VmafJob, QString> job_for(const RowData& row_data) const;
    // The rows at table positions `rows`.
    std::vector<std::shared_ptr<RowData>> rows_at(const std::vector<int>& rows) const;
    void begin_run(const std::vector<int>& checked, std::vector<std::shared_ptr<RowData>> job_rows,
                   long long already_scored);
    void start_run(std::vector<VmafJob> jobs);
    // A run that only counts its saved rows' frames, every checked row having
    // its scores; and its end (on_run_ended).
    void start_count_run(const std::vector<int>& checked);
    void end_count_run();
    // Where the run's job `row_data` saves its scores, as the run starts: none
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
    // Whether the run waits for videos still being read: the reference, or a
    // checked row's video (being_read: one its read has still to answer
    // for), videos_awaited of them, said beside
    // the buttons; reads_progressed starts the run once none is left, and
    // stop_waiting_for_reads drops the run asked for.
    bool wait_for_reads(const std::vector<int>& checked);
    bool being_read(const RowData& row_data) const;
    int videos_awaited(const std::vector<int>& checked) const;
    void show_videos_awaited(int count);
    void reads_progressed();
    void stop_waiting_for_reads();
    void stop_waiting_for_saved_scores();
    // While a run waits for something before it starts: Run off, Cancel on,
    // and the status line saying what (put back after, unless it changed).
    void show_waiting_to_run(const QString& text);
    void stop_showing_waiting_to_run(const QString& text);
    // A run waiting to start is dropped: the videos it was asked of are no
    // longer those listed (a row added or removed, another reference).
    void drop_waiting_run();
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
    void update_run_status();
    // The queue's line on the status line during a run: its counts and the
    // time it has taken, "Paused" before them while paused.
    QString queue_line() const;
    QString run_end_message() const;
    void on_task_progress(int index, std::vector<TaskSnapshot> tasks);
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
    // The run's record, completed as the run ends (WindowRun::complete_record).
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
    // `not_started`: the rows a cancelled run never reached.
    void notify_run_end(const std::set<const RowData*>& not_started);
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
    // The Videos list's rows, in the table's order, and the reference.
    RowsModel rows_;
    // The reads of videos under way (start_read), by number, each until its
    // last answer; and whether every video of it has been read (its lane
    // taken), after which it only samples rates, which nothing waits for.
    // The videos it has still to answer for (as start_read was given them):
    // what a run waits for (being_read).
    struct ReadBatch {
        std::shared_ptr<VideoReads> reads;
        bool lane_taken = false;
        std::set<QString> unread;
    };
    std::map<int, ReadBatch> read_batches_;
    int next_read_batch_ = 0;
    // The videos whose saved scores are looked up again once their probe
    // lane ends: reading them changed what the scores are filed under.
    std::vector<std::filesystem::path> probed_lookups_;
    std::optional<int> source_read_;  // the reference's last read: a newer choice cancels its rate sample
    int source_probe_generation_ = 0;
    std::optional<std::filesystem::path> source_reading_;  // the reference being read, until it is
    // A comparison file being opened: its variants and resolution tests wait
    // until the reference and their videos are read (add_listed_variants),
    // and what could not be added is said then. Gone with the rows, the
    // reference, or another reference chosen meanwhile.
    struct OpeningList {
        ComparisonList list;
        std::vector<std::filesystem::path> not_added;
    };
    std::optional<OpeningList> opening_list_;
    std::set<int> columns_to_fit_;
    QStringList reference_drop_;  // the files a drag over the reference box carries
    QString reading_text_;        // the status line's "Reading..." while it shows
    bool run_active_ = false;
    int run_number_ = 0;  // counts runs: a run's saved-scores folders, told later, are its own (set_run_ui_active)
    bool defaults_changed_in_run_ = false;  // Settings' defaults changed during a run: applied as it ends
    // A place or size remembered on its own was fitted inside the screen
    // before the window had its frame: fitted again, by its frame, once it
    // is first shown (setVisible).
    bool fit_frame_due_ = false;
    bool closing_ = false;
    // Closing with no run to stop: the window is invisible while the app's own work winds down (closeEvent).
    bool closing_unseen_ = false;
    // When that close began (clock_): still busy unseen_close_limit_s later,
    // the window is shown again and says it is finishing up.
    double closing_since_ = 0.0;
    static constexpr double unseen_close_limit_s = 1.0;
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
    // What Settings gave default_options_ last (options_from_settings): an
    // edit there changes only what it changed (on_default_settings_changed).
    VmafOptions settings_options_;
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

    // The lookups of saved scores under way, and which answers still apply
    // (they were for the reference and settings when asked). The stream
    // check runs once the others are in (start_stream_check): nothing waits
    // for it, and a run cancels it.
    SavedLookups lookups_{[this](SavedScoresLookup lookup, LookupAnswers answers, std::function<void()> finished) {
        return start_lookup(std::move(lookup), std::move(answers), std::move(finished));
    }};
    // The status line's text about a stream being read, to be taken down
    // when the reading ends if nothing replaced it.
    QString stream_status_;
    FileWrites* file_writes_ = nullptr;
    // Made with file_writes_ and the indicator, before the panels (their save
    // buttons ask it); destroyed after the members whose ends may export.
    ExportIndicator* export_indicator_ = nullptr;  // laid out by build_ui, in the status line
    std::unique_ptr<Exports> exports_;
    // Test streams read after their scores are saved: shared with the writes
    // that queue them, which can outlive the window's other members.
    std::shared_ptr<StreamRecords> stream_records_;

    // The run under way, or the last one: under way until it is let go
    // (on_run_ended). Its bookkeeping (jobs, counts, clock, record, how far
    // each video has got) is run_book_'s.
    std::unique_ptr<ComparisonRun> run_;
    WindowRun run_book_;
    // Rows whose after-run export waits for their CVVDP display rows (export_when_whole).
    std::vector<std::shared_ptr<RowData>> auto_export_waiting_;
    // Whether the run counts its saved rows' frames now (run_events::CountingSaved).
    bool counting_saved_ = false;
    QString status_before_count_run_;
    Notifier* notifier_ = nullptr;  // made at the first run-end notification
    RunHold run_hold_ = RunHold::none;
    QString run_hold_message_;
    // Each video's line, by job index: what it shows apart from its figures,
    // its metric groups' parts (for the progress button's panel), and
    // whether its figures are due on the next tick. Emptied as a run starts.
    struct RunLines {
        std::map<int, QStringList> line_parts;
        std::map<int, LineShape> line_shape;
        std::set<int> lines_due;
    };
    RunLines run_lines_;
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
    int shown_tab_ = tab_videos;  // the tab open before on_tab_changed's (the window opens on Videos)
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
    // Start over is clicked twice (click_twice.h).
    ClickTwice* click_twice_ = nullptr;
    QCheckBox* highlight_check_ = nullptr;
    std::vector<QWidget*> file_action_widgets_;
    QPushButton* run_button_ = nullptr;
    QPushButton* pause_button_ = nullptr;
    QPushButton* cancel_button_ = nullptr;
    QPushButton* load_button_ = nullptr;
    QPushButton* add_files_button_ = nullptr;
    QPushButton* add_resample_button_ = nullptr;
    std::map<std::string, QAction*> shortcut_actions_;  // add_shortcuts', by action id (key_bindings.h)
    // The list of the window's keys (shortcuts.h), made when first shown.
    QPointer<ShortcutsDialog> shortcuts_dialog_;  // the list of keys while open (F1), deleted when closed
    bool shortcuts_show_all_ = false;             // its Show all tabs, for the session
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
    // A run asked for while the videos it needs were still being read, and
    // the line beside the buttons that says it will start (wait_for_reads).
    bool run_waits_for_reads_ = false;
    WaitingNote* reads_note_ = nullptr;
    // The Settings tab, and the latest check of FFmpeg, which it shows.
    SavedResultsPanel* saved_results_panel_ = nullptr;
    // Built when first wanted (settings_panel()): nullptr until then. What
    // only shows the settings in it waits, as building it reads them.
    SettingsPanel* settings_panel_ = nullptr;
    ScrollingPage* settings_page_ = nullptr;
    ToolsStatus tools_status_;
    // The start's check of the tools, begun before the window (main.cpp);
    // taken by the first check_ffmpeg, which then asks afresh.
    std::future<ToolsStatus> tools_checked_;
    // The test videos' card's save button (issue #224).
    SaveButton* videos_save_ = nullptr;
    // The tab bar's right end (build_tab_corner).
    QWidget* tab_corner_ = nullptr;
    // The Export button there, and its panel.
    QPushButton* tab_export_button_ = nullptr;
    ExportPanel* export_panel_ = nullptr;
    // Graph exports waiting for their bitrate (export_queue.h).
    ExportQueue* export_queue_ = nullptr;
    ElidedLabel* status_label_ = nullptr;  // the status line's left part (show_status)
    JobLines job_lines_;  // one line per running video, under the Run button
    // The alignment checks, one at a time: each reads both videos at two
    // places at once, and a share serving a long reference takes few readers.
    // Before tasks_, so that it outlives them: tasks_ goes first and cancels
    // its checks, so a check still queued never runs and one under way ends
    // its FFmpeg, rather than the pool running them to the end as it goes.
    TaskPool alignment_pool_{1};
    BlackBarsAhead bars_ahead_;  // the detections detect_bars_ahead starts
    // Last, so that it goes first: no read's or lookup's answer reaches a
    // window being destroyed.
    BackgroundTasks tasks_;
    int next_alignment_id_ = 0;
    bool alignment_setting_ = true;  // Settings' align_by_content as last followed
    bool alignment_whole_setting_ = true;  // and its align_whole_video
};

}  // namespace vml::app
