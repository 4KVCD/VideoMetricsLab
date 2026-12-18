// Bitrate Viewer tab: analyzes video packets via ffprobe and plots bitrate per frame, per second,
// or per GOP. Populated automatically from finished scoring runs or manually by adding files.
#pragma once

#include <QColor>
#include <QPixmap>
#include <QSize>
#include <QString>
#include <QTableWidget>
#include <QWidget>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "background_tasks.h"
#include "export_indicator.h"
#include "label_widgets.h"
#include "quick_save.h"
#include "dialogs.h"
#include "export_image.h"
#include "panel_exports.h"
#include "theme.h"
#include "vml/bitrate.h"
#include "vml/bitrate_store.h"
#include "vml/cancel.h"
#include "vml/video.h"

class QCheckBox;
class QDragEnterEvent;
class QDropEvent;
class QLabel;
class QProgressBar;
class QPushButton;
class QRadioButton;
class QTableWidget;
class QTableWidgetItem;
class QBoxLayout;
class QVBoxLayout;

namespace vml::app {

class ChartWidget;
class FrameControls;
class VideoColors;

// Plot aggregation mode: per frame size, per second bitrate, or per GOP bitrate.
enum class BitrateView { frame, second, gop };

// Analysis lifecycle state of a file in the Bitrate tab.
enum class BitrateState { ready, queued, reading, packets_read, complete, failed, stopped };

// One video entry in the Bitrate tab, including its probe info, packet data, and cached plots.
struct BitrateEntry {
    std::filesystem::path path;
    // Disambiguated display label when multiple files share a filename (empty = use filename).
    QString label;
    VideoLook look;                   // Line colour and dash style from VideoColors
    std::filesystem::path look_path;  // Path key used to query VideoColors
    int series = 0;                   // ChartWidget series id
    std::optional<VideoInfo> info;
    std::shared_ptr<const BitrateData> data;
    std::shared_ptr<const std::vector<std::uint8_t>> frame_types;  // Per-frame I/P/B types, if read
    std::string read_as;  // File identity when `data` was read, to detect overwrites
    bool enabled = true;
    bool reference = false;  // True for a run's reference video (used for export naming)
    // True if added manually (Add files / drag-and-drop); preserved across follow_videos() until Start over.
    bool by_hand = false;
    BitrateState state = BitrateState::ready;
    long long packets_read = 0;
    QString error;
    // Cached plots keyed by (view, adjust_start_to_zero).
    std::map<std::pair<BitrateView, bool>, std::shared_ptr<const BitratePlot>> plots;
    // Summary statistics for the active frame range, if one is selected.
    std::optional<BitrateSummary> range_summary;
};

// Result of analyzing a single video file on a worker thread.
struct BitrateAnalyzed {
    QString path;
    VideoInfo info;
    std::shared_ptr<const BitrateData> data;
    std::shared_ptr<const std::vector<std::uint8_t>> frame_types;
    std::string read_as;
};

// Queued analysis job: file path and optional pre-probed VideoInfo.
using BitrateJob = std::pair<std::filesystem::path, std::optional<VideoInfo>>;

class BitratePanel : public QWidget {
    Q_OBJECT

public:
    // Window services queried on each bitrate scan.
    class Host {
    public:
        virtual ~Host() = default;
        virtual std::string ffprobe() const = 0;
        // Saved results folder used to cache/reload bitrate data (empty disables caching).
        virtual std::filesystem::path store_folder() const = 0;
    };

    BitratePanel(VideoColors* colors, TaskPool& pool, PanelExports& exports, Host& host, QWidget* parent = nullptr);
    ~BitratePanel() override;

    // Adds unique file paths to the table; with `analyze`, queues new or unread files for scanning.
    void add_files(const std::vector<std::filesystem::path>& paths,
                   const std::map<std::filesystem::path, VideoInfo>& infos = {}, bool analyze = false);
    // Adds pre-probed videos (first is treated as reference) and starts scanning them.
    void add_and_analyze(const std::vector<VideoInfo>& infos);
    // Syncs run-added entries with `listed`, stashing removed entries in `set_aside_` so re-adding
    // them avoids re-scanning. If `everything` is true (Start over), clears all entries and cache.
    void follow_videos(const std::vector<std::filesystem::path>& listed, bool everything = false);
    bool busy() const { return tasks_.busy(); }
    TaskPool& pool() const { return pool_; }
    void cancel();
    // Renders the export PNG: title, chart, and summary table of plotted lines.
    QPixmap render_export_image();
    QPixmap render_export_image(QSize size);

    std::optional<BitrateState> state_of(const std::filesystem::path& path) const;
    std::shared_ptr<const BitrateData> data_of(const std::filesystem::path& path) const;
    // Returns true if `path` needs scanning (unlisted, unread, stopped, or modified on disk; not failed).
    bool wants_reading(const std::filesystem::path& path) const;
    // Keyed list of analyzed entries used for offscreen export rendering (graph_bundle.h).
    using Files = std::vector<std::pair<QString, BitrateEntry>>;
    // Collects analyzed entries for `paths` (using `saved` overrides where provided) for export rendering.
    Files files_to_draw(const std::vector<std::filesystem::path>& paths,
                        const std::map<std::filesystem::path, std::optional<SavedBitrate>>& saved = {}) const;
    // Filters `files` to those matching `paths`, in `paths`'s order (deduplicated).
    static Files files_at(const Files& files, const std::vector<std::filesystem::path>& paths);
    // Populates an offscreen panel with `files` without scanning, numbering duplicate filenames.
    void show_files(Files files);

    // Dialog hooks (overridden in tests).
    Dialogs dialogs;

    QPushButton* add_button = nullptr;
    QPushButton* remove_button = nullptr;
    QPushButton* analyze_button = nullptr;
    QTableWidget* table = nullptr;
    QRadioButton* frame_radio = nullptr;
    QRadioButton* second_radio = nullptr;
    QRadioButton* gop_radio = nullptr;
    QCheckBox* adjust_start_checkbox = nullptr;
    QCheckBox* difference_box = nullptr;
    QCheckBox* frame_types_box = nullptr;
    QLabel* frame_types_legend = nullptr;
    QPushButton* reset_zoom_button = nullptr;
    // Saves the graph as PNG; its Save as... menu also exports raw bitrate data.
    SaveButton* graph_save = nullptr;
    ChartWidget* chart = nullptr;
    ReadoutLabel* hover_label = nullptr;
    FrameControls* frame_controls = nullptr;
    QLabel* range_label = nullptr;
    QLabel* status_label = nullptr;
    QProgressBar* progress = nullptr;

protected:
    void dragEnterEvent(QDragEnterEvent* event) override;
    void dropEvent(QDropEvent* event) override;

private:
    void add_file_controls(QBoxLayout* root);
    void add_table(QBoxLayout* root);
    void add_plot_controls(QBoxLayout* root);
    void add_chart(QBoxLayout* root);
    void add_frame_controls(QVBoxLayout* root);
    void add_status_row(QVBoxLayout* root);

    friend class BitratePanelTest;

    const BitrateEntry* listed(const QString& key) const;
    BitrateEntry* listed(const QString& key);
    int row_for_key(const QString& key) const;
    void show_files_left();
    void on_add_files();
    void on_remove_selected();
    void on_calculate_or_stop();
    void on_analyze_checked();
    void queue_keys(const std::vector<QString>& keys, const QString& failed = {});
    bool to_be_read(const QString& key) const { return scan_ && scan_->unread.contains(key); }
    bool stopping() const { return scan_ && scan_->stopping; }
    void start_pending(const QString& failed = {});
    void on_file_started(const QString& path);
    void on_progress(const QString& path, long long done, long long total);
    void on_analyzed(const BitrateAnalyzed& analyzed);
    void on_failed(const QString& path, const QString& error);
    void show_failed(BitrateEntry& entry, const QString& error);
    void on_frame_rate_wanted(const BitrateAnalyzed& wanted);
    void ask_frame_rates(QString failed);
    void on_scan_finished();
    // Worker-thread scan over `jobs` using ffprobe and optional `store` cache, posting updates to `panel`.
    static void scan(const std::string& ffprobe, const std::vector<BitrateJob>& jobs,
                     const std::filesystem::path& store, BitratePanel* panel, const BackgroundTasks::Post& post,
                     const CancelToken& cancel);
    void rebuild_table();
    void refresh_table_values();
    void refresh_table_rows(const std::vector<int>& rows);
    QTableWidgetItem* cell(int row, int column);
    void set_table_row(int row, const BitrateEntry& entry);
    std::optional<BitrateSummary> shown_summary(const BitrateEntry& entry) const;
    QString export_title() const;
    ExportTable export_table() const;
    std::function<QPixmap(const QString& title)> graph_picture() const;
    void on_table_item_changed(QTableWidgetItem* item);
    void choose_video_color(int row);
    void on_video_looks_changed();
    void update_buttons();
    BitrateView view() const;
    std::shared_ptr<const BitratePlot> entry_plot(BitrateEntry& entry) const;
    void refresh_plot();
    void refresh_difference();
    void show_frame_types_box();
    struct ReadoutPoint {
        std::size_t index = 0;
        std::size_t frame = 0;
    };
    void write_readout(double time, const std::vector<std::optional<ReadoutPoint>>& points,
                       std::optional<int> asked_frame);
    void on_hovered(double time);
    void on_hover_left();
    void on_frame_requested(int frame);
    std::optional<int> frame_at(double time) const;
    std::optional<double> time_of_frame(int frame) const;
    std::optional<int> frame_at_time(double seconds, bool at_or_after) const;
    void on_range_dragged(double start, double now, bool finished);
    void on_range_changed(bool finished);
    void update_range_summary(BitrateEntry& entry) const;
    void refresh_highlight();
    void refresh_range_label();
    void on_export_png();
    // Exports bitrate data for plotted files as JSON (one per video) or CSV (frame/second/GOP tables).
    void on_export_data(const std::string& format);
    void fill_graph_menu(QMenu& menu);
    QString png_name() const;
    std::vector<QuickFile> data_files_of(const std::vector<std::string>& formats) const;

    VideoColors* colors_;
    PanelExports& exports_;
    Host& host_;
    Files entries_;                            // Keyed by normalized full path, in insertion order
    std::map<QString, BitrateEntry> set_aside_; // Stashed entries from follow_videos() for fast re-add
    std::vector<QString> pending_;             // Queued path keys
    std::vector<QString> frame_rates_wanted_;  // Raw streams awaiting user frame-rate input
    TaskPool& pool_;
    struct Scan {
        CancelToken cancel;
        std::set<QString> unread;  // Keys still pending in this scan
        bool stopping = false;
        QString failed{};          // Last failed file across chained scans
    };
    std::optional<Scan> scan_;
    bool populating_ = false;
    bool view_ticked_when_pressed_ = false;  // Tracks re-clicks on active view radio to reset zoom
    int next_series_ = 0;
    struct DrawnPlot {
        QString name;
        std::shared_ptr<const BitratePlot> plot;
        std::shared_ptr<const std::vector<std::uint8_t>> frame_types;  // Frame view only
        std::shared_ptr<const BitrateData> data;
        double start = 0;  // Stream time corresponding to chart x = 0
    };
    std::vector<DrawnPlot> current_plots_;
    bool range_chosen() const;
    double value_scale_ = 1;  // Display divisor matching `value_unit_`
    QString value_unit_ = QStringLiteral("kb/s");
    std::shared_ptr<const BitratePlot> difference_;
    QString difference_label_;
    // Declared last so it destroys first, cancelling in-flight scans before members tear down.
    BackgroundTasks tasks_;
};

}  // namespace vml::app
