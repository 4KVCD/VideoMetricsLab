// The Bitrate Viewer tab (the Python app's vmaf_app/ui/bitrate_panel.py and
// bitrate_worker.py): a list of videos of its own, each read packet by
// packet with ffprobe, and graphs of their bitrate per frame, per second or
// per group of pictures. It works apart from the Videos tab: a finished run
// adds its videos here, and files can be added here alone.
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

// The graph chosen: each frame's size, or the bitrate over each second or
// each group of pictures.
enum class BitrateView { frame, second, gop };

// How far a file in the Bitrate tab has got.
enum class BitrateState { ready, queued, reading, packets_read, complete, failed, stopped };

// One file in the Bitrate tab: its path, colour, details, packets, whether
// its line is shown, how far it has got, and its graphs worked out so far.
struct BitrateEntry {
    std::filesystem::path path;
    // Its name where its file's is not enough: the second of one file name
    // in an export's panel, numbered (show_files). Empty: its file's name.
    QString label;
    VideoLook look;                   // its line's colour and style (VideoColors)
    std::filesystem::path look_path;  // the path it is asked by: its key's, for one read for an export
    int series = 0;                   // its line's key on the chart
    std::optional<VideoInfo> info;
    std::shared_ptr<const BitrateData> data;
    std::shared_ptr<const std::vector<std::uint8_t>> frame_types;  // read_frame_types: a type per frame, or none
    std::string read_as;  // the file's identity (file_identity) when `data` was read: its name may be used again
    bool enabled = true;
    bool reference = false;  // a run's reference (add_and_analyze): its exported plot is named after its test video
    // Added here (Add files, a drop), not by a run: it stays when the
    // Videos list loses its file (follow_videos), and goes only at Start over.
    bool by_hand = false;
    BitrateState state = BitrateState::ready;
    long long packets_read = 0;  // while it is read
    QString error;               // why it could not be, once failed
    // By graph, and whether the start is moved to 0.
    std::map<std::pair<BitrateView, bool>, std::shared_ptr<const BitratePlot>> plots;
    // The frame range's figures (frames_summary), worked out when the range
    // or the packets change; nothing without a range or any of its frames.
    std::optional<BitrateSummary> range_summary;
};

// One file a scan has read: its details and its packets.
struct BitrateAnalyzed {
    QString path;
    VideoInfo info;
    std::shared_ptr<const BitrateData> data;
    std::shared_ptr<const std::vector<std::uint8_t>> frame_types;
    std::string read_as;  // BitrateEntry::read_as
};

// A file a scan reads: its path, and its details when known already.
using BitrateJob = std::pair<std::filesystem::path, std::optional<VideoInfo>>;

class BitratePanel : public QWidget {
    Q_OBJECT

public:
    // What the panel asks of the window besides its exports (PanelExports),
    // each asked for each scan.
    class Host {
    public:
        virtual ~Host() = default;
        // The program reading the files.
        virtual std::string ffprobe() const = 0;
        // The saved results' folder, whose saved bitrate (bitrate_store.h) a
        // file's reading looks in first and is saved to; empty: none.
        virtual std::filesystem::path store_folder() const = 0;
    };

    // `colors`: the session's video colours, shared with Metric Graphs.
    // `pool`: where the files are read (the Session's work).
    // `exports`: what its exports ask of the window (panel_exports.h).
    BitratePanel(VideoColors* colors, TaskPool& pool, PanelExports& exports, Host& host, QWidget* parent = nullptr);
    ~BitratePanel() override;

    // Adds files to the list, each once. With `analyze`, the new ones and
    // those without results are read; `infos` are details already read.
    void add_files(const std::vector<std::filesystem::path>& paths,
                   const std::map<std::filesystem::path, VideoInfo>& infos = {}, bool analyze = false);
    // Adds videos read already, and reads their packets (a finished run's:
    // the first is its reference).
    void add_and_analyze(const std::vector<VideoInfo>& infos);
    // The Videos list changed, as Metric Graphs' lines follow it: a file a
    // run added that is not in `listed` (the reference, the test videos and
    // the files their scores are of) leaves; files added here stay. With
    // `everything` (Start over), every file leaves. What was read of a file
    // that leaves is kept: added again, unchanged, it is not read again;
    // Start over forgets it all, as the tab opens.
    void follow_videos(const std::vector<std::filesystem::path>& listed, bool everything = false);
    // Whether a scan runs, or one stopped has yet to end.
    bool busy() const { return tasks_.busy(); }
    // Where its files are read: a panel drawn apart from it is given it too.
    TaskPool& pool() const { return pool_; }
    // Stops the analysis, keeping finished results.
    void cancel();
    // What Export graph as PNG saves: the graph with its title (the graph chosen, the
    // frame range, the frame types' colours while marked) and a table of
    // the lines drawn, keyed by their colours, with the table's figures.
    QPixmap render_export_image();
    // render_export_image with the chart drawn at `size`; its own size is put back.
    QPixmap render_export_image(QSize size);

    // How far `path` has got: complete once read; nothing when not listed.
    std::optional<BitrateState> state_of(const std::filesystem::path& path) const;
    // The packets read of the file at `path`, where the tab has read them;
    // else none.
    std::shared_ptr<const BitrateData> data_of(const std::filesystem::path& path) const;
    // Whether an export needs `path` read (add_and_analyze): not listed, not
    // read yet or stopped, or read from a file another has replaced since
    // (an encode made again under its name). A file that could not be read
    // is not tried again.
    bool wants_reading(const std::filesystem::path& path) const;
    // Files read, each with its key, as an export draws them apart from the
    // tab (graph_bundle.h).
    using Files = std::vector<std::pair<QString, BitrateEntry>>;
    // `paths` as the tab has read them now (their packets, details and
    // colours; the first as the reference). Those it has not read are left
    // out. A path of `saved` is given as its saved bitrate instead, or left
    // out where it has none, under its file's path (its SavedBitrate's
    // info), not the export's key for it (BundleVideo's bitrate_key), in the
    // key's colour.
    Files files_to_draw(const std::vector<std::filesystem::path>& paths,
                        const std::map<std::filesystem::path, std::optional<SavedBitrate>>& saved = {}) const;
    // Those of `files` at `paths`, in their order, each once.
    static Files files_at(const Files& files, const std::vector<std::filesystem::path>& paths);
    // Lists `files` (a new panel's), reading nothing. Two of one file name:
    // the second and on are numbered.
    void show_files(Files files);

    // Its questions and messages; the tests answer them.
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
    // The graph card's save button (issues #224, #261): the graph as PNG;
    // the bitrate data of the files drawn is its Save as... menu's.
    SaveButton* graph_save = nullptr;
    ChartWidget* chart = nullptr;
    ReadoutLabel* hover_label = nullptr;
    // Go to frame and the frame range, shared with Metric Graphs, and what
    // the table's figures are of while a range is chosen.
    FrameControls* frame_controls = nullptr;
    QLabel* range_label = nullptr;
    QLabel* status_label = nullptr;
    QProgressBar* progress = nullptr;

protected:
    void dragEnterEvent(QDragEnterEvent* event) override;
    void dropEvent(QDropEvent* event) override;

private:
    // The constructor's parts: the panel's rows, top to bottom, added to
    // `root`.
    void add_file_controls(QBoxLayout* root);
    void add_table(QBoxLayout* root);
    void add_plot_controls(QBoxLayout* root);
    void add_chart(QBoxLayout* root);
    void add_frame_controls(QVBoxLayout* root);
    void add_status_row(QVBoxLayout* root);

    friend class BitratePanelTest;  // the panel's tests (tests/app)

    // The file listed under `key` (path_key); none once it has gone.
    const BitrateEntry* listed(const QString& key) const;
    BitrateEntry* listed(const QString& key);
    int row_for_key(const QString& key) const;
    // Files have gone from the list: the table and the graph without them.
    void show_files_left();
    void on_add_files();
    void on_remove_selected();
    void on_calculate_or_stop();
    void on_analyze_checked();
    // `failed`: the file whose failure is still to be said at the end
    // (Scan::failed), of the scan before.
    void queue_keys(const std::vector<QString>& keys, const QString& failed = {});
    // Whether the scan running has yet to read the file of `key`.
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
    // Reads `jobs` in turn on a pool thread, each file's details first with
    // ffprobe when not known, and tells `panel` through `post`. `store`: the
    // saved results' folder, where the bitrate read is saved and found again
    // (bitrate_store.h); empty: none.
    static void scan(const std::string& ffprobe, const std::vector<BitrateJob>& jobs,
                     const std::filesystem::path& store, BitratePanel* panel, const BackgroundTasks::Post& post,
                     const CancelToken& cancel);
    void rebuild_table();
    void refresh_table_values();
    void refresh_table_rows(const std::vector<int>& rows);  // rebuild_table for these rows
    QTableWidgetItem* cell(int row, int column);
    void set_table_row(int row, const BitrateEntry& entry);
    // The figures the table shows for `entry`: the frame range's while one
    // is chosen, else the whole video's; none before it is read.
    std::optional<BitrateSummary> shown_summary(const BitrateEntry& entry) const;
    // The exported image's title and table (render_export_image).
    QString export_title() const;
    ExportTable export_table() const;
    // The graph as shown now, under a title.
    std::function<QPixmap(const QString& title)> graph_picture() const;
    void on_table_item_changed(QTableWidgetItem* item);
    void choose_video_color(int row);
    // Every file's look asked for again (VideoColors::looks_changed).
    void on_video_looks_changed();
    void update_buttons();
    BitrateView view() const;
    std::shared_ptr<const BitratePlot> entry_plot(BitrateEntry& entry) const;
    void refresh_plot();  // the lines drawn again, the zoom kept
    void refresh_difference();  // the Difference band and box, for the lines drawn
    void show_frame_types_box();  // usable in the frame graph; its legend while ticked
    // One drawn line's point in the readout: its index on the line, and the
    // frame it shows.
    struct ReadoutPoint {
        std::size_t index = 0;
        std::size_t frame = 0;
    };
    // The readout at `time`: a line for each drawn line's point (in
    // current_plots_' order), or for one without, that it lacks
    // `asked_frame` (Go to frame), and the difference.
    void write_readout(double time, const std::vector<std::optional<ReadoutPoint>>& points,
                       std::optional<int> asked_frame);
    void on_hovered(double time);
    void on_hover_left();
    // Go to frame: each drawn line at its own frame `frame`.
    void on_frame_requested(int frame);
    // The frame the first drawn line shows at `time`, as the readout counts
    // it; nothing with no line drawn.
    std::optional<int> frame_at(double time) const;
    // The time boxes' timeline (FrameControls::Timeline): a frame's time on
    // the graph, the first drawn line's that has it; and the first line's
    // frame at a time, the first at it or after or the last at it or before.
    std::optional<double> time_of_frame(int frame) const;
    std::optional<int> frame_at_time(double seconds, bool at_or_after) const;
    void on_range_dragged(double start, double now, bool finished);
    // The range changed (FrameControls::range_changed): shaded at once; its
    // figures in the table once `finished`.
    void on_range_changed(bool finished);
    void update_range_summary(BitrateEntry& entry) const;
    // The range shaded on the graph, as the first drawn line with its first
    // frame places it: from that frame's start to its last frame's end.
    void refresh_highlight();
    void refresh_range_label();
    void on_export_png();
    // The bitrate data of each file drawn, in `format` ("json": one file a
    // video; "csv": the command line's three, frames, seconds and groups of
    // pictures), into a folder the user picks (Save as...).
    void on_export_data(const std::string& format);
    void fill_graph_menu(QMenu& menu);
    QString png_name() const;
    // The data files of the files drawn, in `formats`.
    std::vector<QuickFile> data_files_of(const std::vector<std::string>& formats) const;

    VideoColors* colors_;
    PanelExports& exports_;
    Host& host_;
    // The files, in the order added, each with its key (its full path, in
    // one case).
    Files entries_;
    // Files that left with what was read of them (follow_videos), by key:
    // taken back by add_files while the file is the same; emptied at Start
    // over.
    std::map<QString, BitrateEntry> set_aside_;
    std::vector<QString> pending_;  // queued, in order
    std::vector<QString> frame_rates_wanted_;  // to be asked for once the scan ends
    TaskPool& pool_;
    // The scan running.
    struct Scan {
        CancelToken cancel;
        // Its files still to be read. One read already is as any other file:
        // made again while the others are read, it is queued for the next scan.
        std::set<QString> unread;
        bool stopping = false;
        // The last file that could not be read, of this scan or the ones it
        // followed without a pause; none if all were.
        QString failed{};
    };
    std::optional<Scan> scan_;
    bool populating_ = false;
    // Whether the plot view pressed last was ticked already: a click on it
    // then shows all of it again, as a click on another view does.
    bool view_ticked_when_pressed_ = false;
    int next_series_ = 0;
    // The lines drawn, in the table's order: each file's name and graph.
    // The lines drawn; frame_types only for a frame graph's.
    struct DrawnPlot {
        QString name;
        std::shared_ptr<const BitratePlot> plot;
        std::shared_ptr<const std::vector<std::uint8_t>> frame_types;
        std::shared_ptr<const BitrateData> data;  // its frames' times, in the file's time
        double start = 0;                         // the file's time at the graph's 0
    };
    std::vector<DrawnPlot> current_plots_;
    // Whether a range is chosen, in frames or (other frame rates) in seconds.
    bool range_chosen() const;
    // The graph's values are divided by this and shown in this unit (see
    // refresh_plot).
    double value_scale_ = 1;
    QString value_unit_ = QStringLiteral("kb/s");
    // The Difference band drawn, in the lines' unit, and its label; none
    // while the box is off or the graph does not show exactly two lines.
    std::shared_ptr<const BitratePlot> difference_;
    QString difference_label_;
    // Last, so that it goes first: no scan's call reaches a panel being destroyed.
    BackgroundTasks tasks_;
};

}  // namespace vml::app
