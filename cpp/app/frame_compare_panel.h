// Video Compare tab: frame-by-frame and real-time synchronized playback comparison of source and
// test videos with zoom, seek bar, per-frame scores, worst-frame stepping, looping, still export,
// and HDR display handling. Playable pairs use VideoCompareView; resolution tests and unplayable
// pairs fall back to FFmpeg/native still extraction (frame_extract.h).
#pragma once

#include <QElapsedTimer>
#include <QImage>
#include <QPixmap>
#include <QPoint>
#include <QPointer>
#include <QString>
#include <QStringList>
#include <QTimer>
#include <QWidget>

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "app_hide.h"
#include "background_tasks.h"
#include "label_widgets.h"
#include "quick_save.h"
#include "display_hdr.h"
#include "file_checks.h"
#include "frame_drag.h"
#include "frame_loop.h"
#include "kept_stills.h"
#include "known_black_bars.h"
#include "playback_status.h"
#include "tab_widgets.h"
#include "video_names.h"
#include "worst_stepper.h"
#include "vml/cancel.h"
#include "vml/frame_extract.h"
#include "vml/platform/system.h"
#include "vml/results.h"
#include "vml/still_pairs.h"
#include "widgets.h"
#include "zoom.h"

class QCheckBox;
class QComboBox;
class QDoubleSpinBox;
class QHBoxLayout;
class QLabel;
class QLineEdit;
class QPushButton;
class QSlider;
class QSpinBox;
class QStackedWidget;
class QTimer;
class QBoxLayout;
class QVBoxLayout;

class QKeyEvent;

namespace vml::app {

class BandSlider;
class ElidedLabel;
class WrappingLabel;
class KeyGuide;
class PlayPauseButton;
class TextPanel;

// One selectable source/test video pair (scores optional: unscored pairs can still be inspected).
struct FrameComparisonEntry {
    std::string identity;
    QString label;
    FrameComparison comparison;
    std::shared_ptr<const ComparisonResult> scores;
    // Stable Videos-tab row key (survives `identity` changes when scores are added/cleared).
    std::string row;
};

// Parses seconds, M:SS, or H:MM:SS(.sss) into seconds; throws std::invalid_argument on invalid text.
double parse_timestamp(const QString& value);

// Still-frame viewer supporting shared Zoom, mouse pan, and empty/status message overlays.
class FrameView : public PannableFrame {
    Q_OBJECT

public:
    explicit FrameView(Zoom& zoom, QWidget* parent = nullptr);

    void set_message(const QString& message, bool with_keys = true);
    void show_empty(const QString& message);
    void set_image(const QImage& image);
    void zoom_changed();
    const QImage& image() const { return image_; }

protected:
    void paintEvent(QPaintEvent* event) override;
    void resizeEvent(QResizeEvent* event) override;

private:
    void fit_screen_text();
    void show_look();

    Zoom& zoom_;
    QWidget* screen_text_ = nullptr;
    QLabel* label_ = nullptr;
    KeyGuide* key_guide_ = nullptr;
    bool empty_ = false;
    QImage image_;
    QPixmap scaled_;  // Cached smoothly-scaled pixmap at last paint size for fast panning
};

// Background still-frame extraction job.
struct FrameExtractJob {
    int generation;
    std::string ffmpeg;
    FrameComparison comparison;
    long long frame;
    std::vector<FrameSide> sides;
    PreviewColorSettings colors;
};

// Background black-bar detection job for a pair's uncached sides.
struct CropDetectJob {
    std::string ffmpeg;
    VideoInfo source;
    VideoInfo distorted;
    KnownBlackBars::OfFile known_source;
    KnownBlackBars::OfFile known_distorted;
    bool test_full_frame;
};

// Background PNG still-pair export job (always HDR->SDR 8-bit PNG at `size`).
struct StillSaveJob {
    std::string ffmpeg;
    FrameComparison comparison;
    std::vector<StillPair> pairs;
    std::filesystem::path folder;
    StillSize size = StillSize::compared;
    PreviewColorMode mode;
    std::string metric_score;  // Optional worst-frame label for single-pair exports
};

class FramePanelTest;
class VideoCompareView;

class FrameComparePanel : public QWidget {
    Q_OBJECT

public:
    // Host callbacks provided by MainWindow.
    class Host {
    public:
        virtual ~Host() = default;
        // Current FFmpeg executable path (may change in Settings).
        virtual std::string ffmpeg() const = 0;
        // Default output folder for quick-saving stills (Settings > Storage > Export folder).
        virtual QString export_folder() const = 0;
        // Prompts the user for an output folder (returns empty if cancelled).
        virtual QString choose_folder() = 0;
        // Prompts the user for a text file of timestamps (returns empty if cancelled or unsupported).
        virtual QString choose_times_file() { return {}; }
    };

    // Constructs the Video Compare panel using saved `color_mode`/`decoded_videos` settings and `pool`
    // for background frame extraction, black-bar detection, and still exports.
    FrameComparePanel(PreviewColorMode color_mode, int decoded_videos, TaskPool& pool, Host& host,
                      QWidget* parent = nullptr);
    // Cancels pending background tasks and joins playback decoder threads before destruction.
    ~FrameComparePanel() override;

    // Replaces the selectable video pairs, preserving the current selection if still present.
    void set_runs(std::vector<FrameComparisonEntry> entries);
    // Applies the filename shortening rule from Settings > Window > Video names.
    void set_video_name_rule(const VideoNameRule& rule);
    const FrameComparisonEntry* current_entry() const;
    // Seeks to and displays `frame`.
    void set_frame(long long frame);
    // Selects the pair matching `identity` and seeks to `frame` (deferred until shown if hidden).
    // Returns `no_pair` if not listed, or `past_end` if `frame` exceeds last_frame().
    enum class OpenAt { shown, no_pair, past_end };
    OpenAt open_at(const std::string& identity, long long frame);
    // Highest frame index available in Video Compare.
    long long last_frame() const;
    // Attaches a Worst Frames stop list starting at `index` for Previous/Next worst stepping.
    // Other pairs or metrics build their own worst-first list locally.
    void set_worst_list(WorstFrameList list, std::size_t index);
    void clear_worst_list();
    // Highlights `key` in the metric pills if present (for cross-tab sync; does not emit metric_chosen).
    void prefer_metric(const std::string& key);
    // Sets the dip count limit used when building local worst-frame lists.
    void set_worst_count(int count);
    // Sets the active weak-segment profile rules used when no precomputed list was supplied.
    void set_segment_rules(SegmentRules rules);
    // Switches Previous/Next worst stepping between Worst Frames (false) and Weak Segments (true).
    void set_segments_stepped(bool segments);
    bool segments_stepped() const { return stepper_.segments(); }
    // Saves `pairs` as PNGs into `folder` at `size` in the background, emitting stills_progress() and
    // still_saved() / still_failed(). Returns false if a save is already running or no pair is loaded.
    bool save_stills_at(const std::filesystem::path& folder, std::vector<StillPair> pairs, StillSize size);
    // Cancels an in-progress still export, discarding the active pair while keeping already-written files.
    void stop_saving_stills();
    // Sets the loop lead-in/lead-out durations in seconds (from saved settings).
    void set_loop_seconds(double before, double after);
    // Sets whether looping is enabled (from saved settings).
    void set_loop_on(bool on);
    // Switches to the next (+1) or previous (-1) test video.
    void cycle_distorted(int direction);
    // Sets how many test videos stay actively decoded for instant switching.
    void set_decoded_videos(int count);
    // Pre-warms playback resources on tab hover; releases them if the tab isn't opened within release_after_ms.
    void prepare_playback();
    // Returns true while any frame extract, black-bar detect, still export, or playback thread is active.
    bool busy() const;
    // Cancels all pending and running work (called when closing the window).
    void cancel();

    // Plain-text playback diagnostics shown in and copied from the Advanced info popup.
    QString advanced_info_text() const;

    // The controls, for the window's tests.
    QPushButton* previous_video_button = nullptr;
    QComboBox* video_combo = nullptr;
    QPushButton* next_video_button = nullptr;
    QComboBox* zoom_combo = nullptr;
    QComboBox* color_mode_combo = nullptr;
    ElidedLabel* color_status_label = nullptr;
    QComboBox* source_resolution_combo = nullptr;
    QPushButton* advanced_info_button = nullptr;
    ElidedLabel* showing_label = nullptr;
    FrameView* viewer = nullptr;
    PlayPauseButton* play_button = nullptr;
    QCheckBox* audio_checkbox = nullptr;
    QPushButton* previous_frame_button = nullptr;
    QSpinBox* frame_spin = nullptr;
    QLineEdit* timestamp_edit = nullptr;
    QPushButton* next_frame_button = nullptr;
    BandSlider* timeline = nullptr;
    // Issue #24: the worst frames, the loop, the stills. The metrics of the
    // pair shown as pills (a hidden bar's tabs, as Worst Frames' are), over
    // Previous / Next worst: shown while the pair is scored.
    QWidget* metric_row_ = nullptr;
    QTabBar* metric_bar_ = nullptr;
    TabPills* metric_pills_ = nullptr;
    // What Previous / Next worst step through: one of the two checked.
    QPushButton* worst_frames_choice = nullptr;
    QPushButton* weak_segments_choice = nullptr;
    QPushButton* previous_worst_button = nullptr;
    QLabel* worst_label = nullptr;
    QPushButton* next_worst_button = nullptr;
    QCheckBox* loop_checkbox = nullptr;
    QDoubleSpinBox* loop_before_spin = nullptr;
    QDoubleSpinBox* loop_after_spin = nullptr;
    // The loop's seconds in frames of the pair shown (refresh_loop_frames).
    QSpinBox* loop_before_frames_spin = nullptr;
    QSpinBox* loop_after_frames_spin = nullptr;
    // The sentence's words, and the frames the loop plays (refresh_loop_text).
    QLabel* loop_from_label = nullptr;
    QLabel* loop_before_to_label = nullptr;
    QLabel* loop_after_label = nullptr;
    QLabel* loop_range_label = nullptr;
    SaveButton* save_still_button = nullptr;
    // Previous / Next worst and where the list is: shown while the pair shown
    // is scored (update_worst_row).
    QWidget* worst_row_ = nullptr;
    WrappingLabel* detail_label = nullptr;
    QLabel* guide_label = nullptr;
    // The playback view, made when a pair first plays.
    VideoCompareView* video_view = nullptr;

signals:
    // Emitted when the user changes the HDR/color display mode (e.g., "display_aware").
    void color_mode_changed(const QString& mode);
    // Emitted when loop lead-in/lead-out durations change.
    void loop_seconds_changed(double before, double after);
    // Emitted when the Loop checkbox is toggled.
    void loop_changed(bool on);
    // Emitted when still export completes (or stops with partial files written) vs fails.
    void still_saved(const QStringList& files);
    void still_failed(const QString& error);
    // Progress update after `written` of `total` still pairs have been saved.
    void stills_progress(int written, int total);
    // Always emitted when a still export job ends (saved, failed, or cancelled).
    void stills_finished();
    // Emitted when Previous/Next worst steps to `frame`, allowing Worst Frames to sync its selection.
    void worst_stop_shown(const std::string& identity, const std::string& metric, int frame, bool segment);
    // Emitted when the user clicks a metric pill (not on programmatic sync).
    void metric_chosen(const std::string& key);

protected:
    void showEvent(QShowEvent* event) override;
    void hideEvent(QHideEvent* event) override;
    bool eventFilter(QObject* watched, QEvent* event) override;
    // Tracks key-release while holding the "show reference" shortcut, regardless of focus.
    void watch_source_hold();
    // Handles Video Compare shortcuts (key_bindings.h); returns nullopt if key is unbound.
    std::optional<bool> on_compare_key(const QKeyEvent& key);
    // Dispatches a Video Compare key or mouse action by binding ID.
    void run_compare_action(std::string_view id);
    // Handles mouse gestures over the video/still viewer; returns true if consumed.
    bool on_video_mouse(QObject* watched, QEvent* event);
    // Refreshes shortcut labels in the hint line and button tooltips.
    void show_keys();
    // Moves keyboard focus to the controls below the viewer when entering the tab.
    void focus_controls();
    // Restores focus from a combo box after mouse selection so tab shortcuts keep working.
    void give_back_focus_after_choice();
    // Handles a single left-click on the viewer (press and release without drag).
    void on_video_click();
    std::optional<QPoint> click_from_;  // Left-button press position until release
    WheelNotches wheel_notches_;        // Accumulates smooth-scroll wheel notches
    QTimer click_timer_;                // Fires single-click action once double-click window expires
    // Set when a single-click toggled reference preview immediately; cleared if a double-click follows.
    bool source_shown_by_click_ = false;

private:
    friend class FramePanelTest;  // the panel's tests (tests/app)

    // Its files' identities from file_checks_.
    PairKey pair_key(const FrameComparisonEntry& entry) const;
    // FileChecks' reread of `path`, on the pool.
    void reread_file(const std::filesystem::path& path);
    // While shown, the current pair's files not known to be there are
    // looked for again every refresh_seconds (missing_timer_), off the
    // window's thread; once both are, the pair is shown again, as a tab
    // switch does. Watch: started where the pair is shown.
    void watch_missing_files();
    void look_for_missing_files();
    void missing_files_looked_at();
    bool current_files_known() const;

    // The constructor's parts: the panel's rows, top to bottom, added to
    // `root`, and its timers.
    void add_video_row(QBoxLayout* root);
    void add_colour_row(QBoxLayout* root);
    void add_view(QVBoxLayout* root);
    void add_seek_rows(QBoxLayout* root);
    void add_labels(QVBoxLayout* root);
    void add_inspect_row(QBoxLayout* root);
    void make_timers();
    // Issue #24's tools (frame_compare_inspect.cpp).
    void step_worst(int direction);
    // The pills, the list stepped through and the row for the pair shown.
    void update_worst_row(bool order_changed = false);
    void sync_metric_pills(const ComparisonResult& scores, const std::string& key);
    // The worst label's least width and the buttons' tooltips (frame_compare_inspect.cpp).
    void fit_worst_label();
    void show_worst_tips();
    // The pair shown's frame rate, 0 with none (the loop's frame boxes).
    double loop_fps() const;
    // The Loop row's seconds, for the pair shown.
    LoopSpan loop_span() const;
    // The loop's frame boxes from its seconds, at the pair shown's frame
    // rate; empty and unusable where it has none.
    // The tab's last frame with `shown` the pair shown (tab_last_frame), and
    // the frame boxes and timeline brought to the current pair's.
    long long tab_last_frame(const FrameComparisonEntry* shown) const;
    void apply_last_frame();
    void refresh_loop_frames();
    // The row's frame numbers and tooltips, the range it plays and its band
    // on the timeline, for the loop's centre now; its boxes usable only while
    // Loop is ticked.
    void refresh_loop_text();
    void on_loop_toggled(bool on);
    void loop_jump_to_start();
    void loop_jump_to(long long frame);
    void follow_loop(long long frame);
    void restart_loop_at_end();
    // The frame pair shown now at `size`, to save: no folder yet. None without a pair.
    std::optional<StillSaveJob> shown_still(StillSize size) const;
    // `still`, as PNG, in `folder`.
    void save_still(std::optional<StillSaveJob> still, const QString& folder);
    void release_held();
    void set_showing_source(bool showing);
    void select_video(std::size_t index);
    void on_video_selected(int index);
    void on_zoom_chosen(int index);
    void apply_zoom(std::optional<double> factor);
    void show_zoom();
    void on_color_mode_changed(int index);
    void on_timestamp_committed();
    void sync_seek_widgets(std::optional<long long> maximum = std::nullopt);
    // The Timestamp box's red border and error tooltip taken away, where shown.
    void clear_timestamp_error();
    void update_enabled_state();
    void update_labels();
    // shown_names_ from the entries: the title's names where the whole ones
    // do not fit (the video list keeps the whole names).
    void name_videos();
    void update_frame_line() { update_frame_line(is_video_mode()); }
    void update_frame_line(bool video);
    void update_color_status(bool video);
    // The frame's scores as the frame line writes them (rich text): the
    // metric chosen in the pills first and bold, then the others.
    QString score_text(const FrameComparisonEntry& entry) const;
    PreviewColorSettings color_settings() const;
    bool refresh_display_hdr();
    void on_display_maybe_changed();
    std::optional<StillKey> still_key(FrameSide side) const;
    const QImage* current_image() const;
    void reload_current_pair();
    void show_or_request();
    void show_still();
    void request_current_frames();
    bool show_kept_frame(const StillKey& key);
    void show_chosen_video();
    void apply_auto_crop(FrameComparisonEntry& entry) const;
    void ensure_auto_crop(const FrameComparisonEntry* entry);
    // `compared`: the pair's compared boxes as the task found them; none:
    // from the files' boxes alone.
    void on_auto_crop_ready(const PairKey& key, const VideoInfo& source, const VideoInfo& distorted,
                            const DetectedCrops& files, const std::optional<DetectedCrops>& compared = std::nullopt);
    void on_frame_ready(int generation, int side, const QImage& image);
    void on_frame_failed(int generation, int side, const QString& error);
    void cancel_frame_extracts();
    // The tasks' work, on a pool thread: each tells `panel` through `post`.
    static void extract_frames(const FrameExtractJob& job, FrameComparePanel* panel, const BackgroundTasks::Post& post,
                               const CancelToken& cancel);
    static void detect_crops(const PairKey& key, const CropDetectJob& job, FrameComparePanel* panel,
                             const BackgroundTasks::Post& post, const CancelToken& cancel);
    static void save_stills(const StillSaveJob& job, FrameComparePanel* panel, const BackgroundTasks::Post& post,
                            const CancelToken& cancel);
    // Starts `job` in the background (still_save_).
    void run_still_save(StillSaveJob job);
    FrameSide shown_side() const { return showing_source_ ? FrameSide::source : FrameSide::distorted; }
    // Playback (the pairs that can play).
    bool is_video_mode() const;
    VideoCompareView& ensure_video_view();
    void load_current_video(std::optional<bool> playing = std::nullopt);
    void on_play_clicked();
    // Why the pair shown can't be played, once Play was asked for (empty: no
    // longer, another is shown).
    void show_unplayable_error(const QString& why);
    void on_video_position_changed(int position_ms);
    void show_video_position();
    void on_video_playing_changed(bool playing);
    void on_video_status_changed(const PlaybackStatus& status);
    // The number in this tab, from 1, of the test video the view plays as its
    // `number`th; nothing once its row is gone.
    std::optional<int> number_in_tab(int number) const;
    // Playback's part of the frame line; empty while nothing was said of it.
    QString concise_playback_status() const;
    // Advanced info's panel (TextPanel), under its button; kept up to date
    // while it is open.
    void open_advanced_info();

    TaskPool& pool_;
    Host& host_;
    int decoded_videos_;
    std::vector<FrameComparisonEntry> entries_;
    // Each entry's label shortened (video_names.h), in entries_' order: the
    // title over the video where the whole label does not fit.
    std::vector<QString> shown_names_;
    VideoNameRule name_rule_;
    std::size_t current_index_ = 0;
    long long frame_ = 0;
    bool showing_source_ = false;
    int generation_ = 0;
    CancelToken frame_extract_;  // the frames asked for last: those before were cancelled
    KnownBlackBars black_bars_;
    bool window_filters_installed_ = false;
    // Hold to see the source's key watched on the application while it is held (watch_source_hold).
    QObject* source_hold_watch_ = nullptr;
    PreviewColorMode color_mode_;
    platform::DisplayHdrInfo display_hdr_;
    // Asked again once, 200 ms later, when the display could not be known
    // yet (a window shown before it is on a screen): once per show.
    bool display_retried_ = false;
    // The displays' settings changing (macOS), which re-asks; a member, gone
    // before the timers it starts.
    std::unique_ptr<DisplayWatch> display_watch_;
    std::unique_ptr<AppHideWatch> app_hide_watch_;
    KeptStills stills_;
    Zoom zoom_;
    QStackedWidget* content_stack_ = nullptr;
    QTimer* seek_timer_ = nullptr;
    QTimer* display_timer_ = nullptr;
    QTimer* position_timer_ = nullptr;
    QLineEdit* frame_spin_edit_ = nullptr;  // the frame box's text
    // Whether the Frame box and the Timestamp box are being edited: from a
    // key or a click in their text until Enter or the focus leaves
    // (eventFilter). The frame played is not written over them meanwhile.
    bool frame_typing_ = false;
    bool time_typing_ = false;
    // Off screen for a while, everything the tab holds is let go of
    // (hideEvent); the GPU's device again later if it was being made for a
    // start meanwhile.
    QTimer* release_timer_ = nullptr;
    QTimer* missing_timer_ = nullptr;  // watch_missing_files
    std::string missing_watched_;      // the identity of the pair it watches
    enum class ReleaseStage { everything, device };
    ReleaseStage release_stage_ = ReleaseStage::everything;
    // For the log: since when the tab is off screen with its videos (valid
    // from hideEvent to showEvent), and whether they were let go of since.
    // Not release_stage_: prepare_playback resets it while off screen.
    QElapsedTimer off_screen_since_;
    bool videos_released_ = false;
    // Shown and not hidden since (showEvent, hideEvent): a minimized window
    // hides it too, though isVisible() stays true.
    bool on_screen_ = false;
    bool timestamp_error_ = false;  // the Timestamp box shows a time it couldn't read
    // Playback moving the seek widgets, which must not seek it back.
    bool syncing_video_position_ = false;
    std::optional<PlaybackStatus> playback_status_;  // as the view said it last; nothing yet: none
    // The rows of the test videos the view plays, in its order (row_key).
    std::vector<std::string> played_rows_;
    // What show_unplayable_error was given, in English. Apart from the player's
    // status, which goes on being the pair's it has.
    QString unplayable_;
    QPointer<TextPanel> advanced_info_panel_;
    WorstStepper stepper_;  // what Previous / Next worst step through
    FrameLoop loop_;
    // restart_loop_at_end is under way (it is not entered again).
    bool restarting_loop_ = false;
    std::optional<CancelToken> still_save_;  // the stills being saved, if any
    // What is known of the pairs' files (whether each is there, its identity),
    // and its answer to whether a file is there, for playback.
    mutable FileChecks file_checks_{[this](const std::filesystem::path& path) { reread_file(path); }};
    std::function<bool(const std::filesystem::path&)> found_ = [this](const std::filesystem::path& path) {
        return file_checks_.facts(path).found;
    };
    // Last, so that it goes first: no task's call reaches a panel being destroyed.
    BackgroundTasks tasks_;
};

}  // namespace vml::app
