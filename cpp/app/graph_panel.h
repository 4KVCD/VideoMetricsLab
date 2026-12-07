// The Metric Graphs tab (the Python app's vmaf_app/ui/graph_panel.py): each
// metric's score over time, for several runs at once.
//
// Several runs (encodes compared with the same or different references) are
// drawn as lines of their own colours, with one readout for the same frame
// in all of them, and a table comparing them. Each metric has a page of its
// own, as their scales differ (0-100, decibels, 0-1); the table of lines and
// statistics above them is shared, as it is the same set of runs.
#pragma once

#include <QColor>
#include <QFont>
#include <QPixmap>
#include <QString>
#include <QWidget>

#include <chrono>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "export_image.h"
#include "export_indicator.h"
#include "series_colors.h"
#include "quick_save.h"
#include "dialogs.h"
#include "panel_exports.h"
#include "results_export.h"
#include "theme.h"
#include "video_names.h"
#include "vml/metrics.h"
#include "vml/results.h"
#include "vml/stats.h"
#include "vml/segment_profiles.h"
#include "vml/weak_frames.h"
#include "widgets.h"
#include "worst_frame_list.h"

class QCheckBox;
class QLabel;
class QTableWidget;
class QTableWidgetItem;
class QTabWidget;

namespace vml {
class WriteQueue;
}  // namespace vml

namespace vml::app {

class ChartWidget;
class TabPills;
class FileWrites;
class FrameControls;
class VideoColors;

// Where a frame scored +infinity (XPSNR's or PSNR-HVS-M's identical frame:
// MetricDefinition::can_be_infinite) is drawn: above every real score, or a
// perfect frame would dip below merely good ones. For drawing only: the
// scores, statistics, readout and exports keep infinity.
inline constexpr double infinity_plot_db = 123.0;

// One run on the graph: its result, name, colour, whether it is shown, and
// the figures its table row shows.
struct SeriesEntry {
    std::shared_ptr<const ComparisonResult> result;
    // The line's whole name: the video's, and " (without film grain)" where
    // it was scored so. Exports, file names and tooltips use it.
    QString label;
    QColor color;
    bool visible = true;
    std::string identity;
    // Each metric's figure for the whole run (its frames' mean, or the
    // whole-video score), by key; nothing where the run has none. Kept here,
    // as the table shows them all at once while pages are built when first
    // shown.
    std::map<std::string, std::optional<double>> means;
    // Frames scoring +inf, by metric, where there are any.
    std::map<std::string, long long> identical;
    // The video's name alone (label without the film grain note), and the
    // label as the window shows it: the name shortened with the other lines'
    // (video_names.h). Empty until the panel sets it.
    QString name{};
    QString shown{};
    // Whether the pages show this result: a line added or given a new result
    // is drawn when the panel's view is brought up to date
    // (GraphPanel::refresh_view).
    bool drawn = false;
    // Its line's style, with `color` its look (VideoColors).
    LineDash dash = LineDash::solid;
};

// The video a result's line takes its look from (VideoColors): the recorded
// test video, but the real file for a scale direction companion (the test
// video it compares the other way), which shares that video's look.
std::filesystem::path color_path(const ComparisonResult& result);

// The label the window shows for the line (SeriesEntry::shown, else its label).
inline const QString& shown_label(const SeriesEntry& entry) { return entry.shown.isEmpty() ? entry.label : entry.shown; }

// One run's line on one metric's page: its statistics and points (the
// result's own arrays, or ones made for the line, which `owner` keeps).
struct MetricCurve {
    ScoreStats stats;
    std::span<const float> values;
    std::span<const int> frames;
    std::span<const double> times;
    std::shared_ptr<const void> owner;
    QString label;
    bool visible = true;
    // A per-second line (CVVDP): each second's start; each point is drawn at
    // the middle of its second. Empty for a per-frame line.
    std::vector<double> starts;
    // The run's other metrics with any score, in the app's order, for the
    // readout after the "|": with the same frame numbers as this line (the
    // usual case, read by index) or not (a subsampled one, by frame), or a
    // per-second one (CVVDP), read as the second the frame is in: `frames`
    // are the seconds' first frames, and `seconds_end` the frame after the
    // last second (its start and a typical second's length: a ranged run's
    // seconds can end before its frames do).
    struct Other {
        const MetricDefinition* metric = nullptr;
        std::span<const int> frames;
        std::span<const float> values;
        bool same_frames = false;
        bool by_second = false;
        int seconds_end = std::numeric_limits<int>::max();
    };
    std::vector<Other> others;
};

// How the readout over the graph is shown (Settings > Appearance > Readout:
// Settings' graph_readout, graph_readout_corner and graph_readout_flip).
struct ReadoutStyle {
    enum class Corner { upper_left, upper_right, lower_left, lower_right };
    // Only the metric shown: the time, and each line's frame and score,
    // without the line's other metrics or each line's own time.
    bool compact = false;
    Corner corner = Corner::upper_left;
    // While the pointer is over it, it moves to the plot's other side.
    bool flip = false;
    bool operator==(const ReadoutStyle&) const = default;
};
// The style the settings' values name; one not known, its default.
ReadoutStyle readout_style(const std::string& readout, const std::string& corner, bool flip);

// One metric's page: its chart, a note when no line has its data, and the
// readout of the frame under the pointer.
class MetricPage : public QWidget {
    Q_OBJECT

public:
    explicit MetricPage(const MetricDefinition& metric, QWidget* parent = nullptr);

    const MetricDefinition& definition() const { return *metric_; }
    ChartWidget& chart() { return *chart_; }

    // The run's line on this page, from its data now, or none when it has
    // none for this metric.
    void set_curve(int series_id, const SeriesEntry& entry);
    void remove_curves(const std::vector<int>& series_ids);
    // Gives the lines the new ids `renumbered` names (old to new), the
    // panel's order (GraphPanel::apply_order).
    void renumber(const std::map<int, int>& renumbered);
    void set_visible(int series_id, bool visible);
    // The line's name as shown changed (GraphPanel::refresh_view).
    void set_label(int series_id, const QString& label);
    const MetricCurve* curve(int series_id) const;
    const std::map<int, MetricCurve>& curves() const { return curves_; }
    // Whether the tab names a metric (GraphPanel::show_metric_names): while
    // it names none, the note that no line has this metric's data is not
    // shown either, as it names the metric.
    void set_metric_named(bool named);
    // The readout's mode and place; the readout shown is written again.
    void set_readout_style(const ReadoutStyle& style);
    // Whether the readout is up over the chart (shown while it reads a
    // frame), on a page that may itself be out of sight.
    bool readout_shown() const;

    // Changes to several lines at once: while one lasts, the readout is
    // sized and the difference and the highlight drawn once, when it ends,
    // not at each line (each sizing measures every line's readout text).
    class Batch {
    public:
        explicit Batch(MetricPage& page) : page_(page) { ++page_.batch_depth_; }
        ~Batch() { page_.end_batch(); }
        Batch(const Batch&) = delete;
        Batch& operator=(const Batch&) = delete;

    private:
        MetricPage& page_;
    };

    // The pointer at time `x`, value `y`: the frames to report, and the
    // crosshair on the moment chosen.
    void on_hover(double x, double y, const std::map<int, SeriesEntry>& entries);
    // Each shown line's frame that the readout reports for the pointer at
    // time `x`, value `y` (the graph's right-click: that frame in Video
    // Compare); none when no line is shown.
    std::vector<std::pair<const SeriesEntry*, int>> frames_at(double x, double y,
                                                              const std::map<int, SeriesEntry>& entries) const;
    // Every shown line at exactly `frame`; whether any has it.
    bool show_frame(int frame, const std::map<int, SeriesEntry>& entries);
    // The readout written again for the point it shows (the last hover or
    // Go to frame), for the lines shown now: after a line is shown or
    // hidden. The crosshair and the view stay where they are.
    void refresh_readout(const std::map<int, SeriesEntry>& entries);
    // The frame numbers the shown lines span, for the Go to frame box.
    std::pair<int, int> frame_range() const;

    // Draws the difference of the two shown lines, the first (in the
    // table's order) minus the second, in a band under them, while exactly
    // two are shown (difference_possible).
    void set_difference(bool on);
    bool difference_possible() const { return difference_pair().has_value(); }
    // The series ids of the two shown lines, in the table's order, when
    // exactly two are shown: the pair the band draws.
    std::optional<std::pair<int, int>> difference_pair() const;

    // Shades frames `frames.first` to `frames.second` (nothing: none), as
    // the first shown line (in the table's order) with a point among them
    // places them in time.
    void set_selected_frames(std::optional<std::pair<int, int>> frames);
    // The frame at time `time` on the first shown line, for a range dragged
    // across the chart: its nearest point's, or within a per-second line's
    // second, the frame that far into it. Nothing when no line is shown.
    std::optional<int> frame_at(double time) const;
    // The first shown line's frames in time, for the time boxes
    // (FrameControls::Timeline): a frame's time, and the frame at a time,
    // the first at it or after or the last at it or before, within half a
    // millisecond. A per-second line (CVVDP) places a frame between its
    // seconds' first frames.
    std::optional<double> time_of_frame(int frame) const;
    std::optional<int> frame_at_time(double seconds, bool at_or_after) const;

protected:
    void resizeEvent(QResizeEvent* event) override;
    // The chart's resizes: the readout's panel placed again.
    bool eventFilter(QObject* watched, QEvent* event) override;

private:
    friend class GraphPanelTest;  // the graph's tests (tests/app)

    bool erase_curves(const std::vector<int>& series_ids);
    // A Batch ending: what it put off, done once the last one on the page ends.
    void end_batch();
    void set_frame_curve(int series_id, const SeriesEntry& entry);
    void set_timeline_curve(int series_id, const SeriesEntry& entry);
    void refresh_difference();
    void refresh_highlight();
    void update_no_data_label();
    void fit_hover_label();
    // The readout's panel in the plotting area's corner (style_.corner, or
    // the other side's while flipped_), sized to its text.
    void place_readout();
    // Where the panel goes in `corner`, `size` large: inside the plot by a margin.
    QRect readout_place(ReadoutStyle::Corner corner, QSize size) const;
    // Where a panel `size` large goes while flipped: the other side, or above
    // or below where it is too wide to clear the pointer that way.
    ReadoutStyle::Corner flipped_corner(QSize size) const;
    // The pointer at `position` on the chart (none: it left): with style_.flip,
    // the panel moves to the other side while the pointer is over its own place.
    void follow_pointer(std::optional<QPoint> position);
    void fit_readout_margins();
    std::vector<QString> visible_labels() const;
    QString readout_prefix(const QString& label, int frame, double time) const;
    // Go to frame's first line in the compact readout: the frame and its time.
    static QString compact_frame_line(int frame, double time);
    std::vector<const MetricDefinition*> extra_columns() const;
    void refresh_readout_layout();
    // Where a line's other metrics go on to rows of their own, and how far
    // those rows are indented.
    struct ReadoutRows {
        std::vector<std::size_t> breaks{0};  // the first of columns_ on each row: {0} while they fit on one
        int indent = 0;                      // the most, in characters, for every line
        bool operator==(const ReadoutRows&) const = default;
    };
    ReadoutRows readout_rows() const;
    QString wrapped(const QString& text) const;
    QString readout_row(const QString& prefix, std::optional<double> value,
                        const std::map<std::string, std::optional<double>>& others) const;
    static std::map<std::string, std::optional<double>> other_values(const MetricCurve& curve, int frame,
                                                                      std::size_t index);
    QString readout_missing_frame(const QString& label, int frame) const;
    // The readout's text: its first line (the time or frame), then a line
    // for each of `videos` videos, then any others (the Δ line).
    void set_hover_text(const QString& text, std::size_t videos = 0);
    // hover_text_ as shown: wrapped to the page's width, and, where it is
    // taller than the plot, cut after the last whole video that fits, with
    // a line that says how many more there are.
    QString fitted_readout() const;
    void hover_readout(double x, double y, const std::map<int, SeriesEntry>& entries, bool place_cursor);
    bool frame_readout(int frame, const std::map<int, SeriesEntry>& entries, bool place_cursor);
    std::size_t find_hover_index(const MetricCurve& curve, double x, double y, double half_window) const;
    // A line's point.
    struct HoverPoint {
        const MetricCurve* curve = nullptr;
        std::size_t index = 0;
    };
    std::optional<HoverPoint> find_shared_hover_point(const std::vector<const MetricCurve*>& shown, double x, double y,
                                                      double x_per_pixel) const;
    // A line's row in the readout: its run, line and point.
    using ReadoutPick = std::tuple<const SeriesEntry*, const MetricCurve*, std::size_t>;
    // The shown lines' rows for the pointer at time `x`, value `y`, in the
    // table's order (none when no line is shown), and where the crosshair
    // goes: nothing for the first row's point.
    struct ReadoutPicks {
        std::vector<ReadoutPick> picks;
        std::optional<double> cursor_time;
    };
    ReadoutPicks readout_picks(double x, double y, const std::map<int, SeriesEntry>& entries) const;
    std::optional<QString> delta_row(const ReadoutPick& first, const ReadoutPick& second) const;

    const MetricDefinition* metric_;
    // Hover snaps to the worst frame nearby: a dip for VMAF, a peak for
    // Butteraugli. The search works on sign * value, so lowest means worst.
    float sign_;
    QString placeholder_;
    std::map<int, MetricCurve> curves_;  // by series, only lines with data
    bool metric_named_ = true;           // set_metric_named
    bool difference_on_ = false;
    // Batches open, and what they put off until the last ends.
    int batch_depth_ = 0;
    bool fit_due_ = false;
    bool difference_due_ = false;
    bool highlight_due_ = false;
    std::optional<std::pair<int, int>> selected_frames_;
    QString hover_text_;
    std::size_t hover_videos_ = 0;  // the videos' lines in it (set_hover_text)
    ReadoutStyle style_{.compact = false, .corner = ReadoutStyle::Corner::upper_left, .flip = false};
    bool flipped_ = false;  // on the side opposite style_.corner's (follow_pointer)
    // What the readout shows, for refresh_readout: nothing (the hint), the
    // pointer's place, or a frame asked for.
    struct HoverAt {
        double x = 0;
        double y = 0;
    };
    struct FrameAt {
        int frame = 0;
    };
    std::variant<std::monostate, HoverAt, FrameAt> readout_of_;
    // The readout's monospaced font, which the label takes from the first
    // hover on; the placeholder before it is in the window's.
    QFont readout_font_;
    bool showing_readout_ = false;
    // The readout's columns, worked out when the lines change, not at each
    // move of the pointer.
    int series_width_ = 0;
    int main_width_ = 0;
    std::vector<std::pair<const MetricDefinition*, int>> columns_;
    // The rows of a line's other metrics now (readout_rows).
    ReadoutRows rows_;
    ChartWidget* chart_ = nullptr;
    QLabel* no_data_label_ = nullptr;
    ReadoutLabel* hover_label_ = nullptr;
    QFrame* readout_panel_ = nullptr;  // hover_label_'s, over the chart, while it reads a frame (place_readout)
};

// The line of a run file on Metric Graphs, by the file it was read from:
// one line for it however it is imported, on Metric Graphs or the Videos
// tab, and however often.
std::string saved_run_identity(const std::filesystem::path& file);

// The tab: one page per metric a line has, and the table of lines and
// statistics.
class GraphPanel : public QWidget {
    Q_OBJECT

public:
    // What the tab asks of the window besides its exports (PanelExports).
    class Host {
    public:
        virtual ~Host() = default;
        // The statistics' right-click archive, as the Videos table's: what it
        // includes (exported_items of the Settings), and whether a line's
        // video (its identity) can be exported on its own, asked as the menu
        // opens.
        virtual std::vector<std::string> export_items() const = 0;
        virtual bool video_exportable(const std::string& identity) const = 0;
        // The identities of the Videos tab's rows' lines. A line with a row
        // is hidden with its tick box and goes with its row; only a line of
        // none (Import run file... here, Saved Results' Open) has a remove
        // mark in the statistics table (issue #257).
        virtual std::vector<std::string> row_identities() const = 0;
    };

    // `colors` are shared with the Bitrate tab, so a video has one colour.
    // Its exports are written on `writes` (the Session's).
    GraphPanel(VideoColors* colors, WriteQueue& writes, PanelExports& exports, Host& host, QWidget* parent = nullptr);
    // Waits for the exports left: one cut short would leave half a file.
    ~GraphPanel() override;

    // A run to show: its line is updated when one with `identity` is shown
    // already.
    struct Run {
        std::shared_ptr<const ComparisonResult> result;
        QString label;  // empty: the test video's name
        std::string identity;  // empty: the test video's path
        // Given by runs() only: the line's name as the window shows it (the
        // Video names setting: SeriesEntry::shown). add_run ignores it.
        QString shown{};
    };
    void add_run(const Run& run);
    // add_run for each, with the table and the frame range brought up to
    // date once.
    void add_runs(const std::vector<Run>& runs);

    // Removes lines: of a test video, of a row (its identity), or several at
    // once, each by identity or, for one not found, by the path beside it.
    bool remove_by_path(const std::filesystem::path& distorted);
    bool remove_by_identity(const std::string& identity);
    void remove_by_identities(const std::vector<std::string>& identities,
                              const std::vector<std::filesystem::path>& paths = {});
    // Removes lines by series.
    void remove_runs(const std::vector<int>& series_ids);
    // Shows or hides a line on every page; its row stays, to show it again.
    void set_series_visible(int series_id, bool visible);

    // Lists the lines in the order of `identities`, the Videos table's; lines
    // not among them (results added here) follow, in the order they came.
    void set_order(std::vector<std::string> identities);
    // How the lines' names are shown (Settings > Window > Video names).
    void set_video_name_rule(const VideoNameRule& rule);
    // The lines' runs, in the table's order.
    std::vector<Run> runs() const;

    // The metric to show when a run has it (Settings.graph_metric).
    void set_preferred_metric(const std::string& key);
    // A run's look on the graphs (its video's: VideoColors), for the other
    // tabs that draw it (Worst Frames).
    VideoLook look_of(const ComparisonResult& result);
    // The readout's mode and place, on every page (Settings > Appearance > Readout).
    void set_readout_style(const ReadoutStyle& style);
    // The frames highlighted (Highlight range), the Worst Frames tab's too;
    // nothing: none.
    std::optional<std::pair<int, int>> highlighted_frames() const { return selected_frames(); }
    // Whether any run is shown.
    bool empty() const { return entries_.empty(); }

    // The window's theme changed: the table's colours are set per cell.
    void refresh_theme();

    // The chart of the metric shown, with a title, a legend keyed by the
    // lines' colours and the statistics: what an exported PNG holds. Titled
    // `title`, or export_title() where it is empty.
    QPixmap render_export_image(const QString& title = {});
    // render_export_image of metric `key`'s page, with only the lines whose
    // identities are `identities` drawn (all of them when empty), the chart
    // drawn at `size`. The page shown, the lines shown and the chart's size
    // are put back after. For an export drawn apart from the tab
    // (graph_bundle.h).
    QPixmap render_export_image(const std::string& key, const std::vector<std::string>& identities, QSize size);
    // The metrics any line has scores of, in the app's order: those with a
    // tab and a column in the table, and those the export covers.
    std::vector<std::string> scored_metrics() const;

    // The dialogs that wait for the user, which the tests answer.
    Dialogs dialogs;
    // The identities of the lines selected in the statistics table, in its
    // order (the tab bar's Export panel's "the selected videos").
    std::vector<std::string> selected_identities();
    // The statistics' save button, the tab's own one-click save.
    SaveButton* stats_save() const { return stats_save_; }

signals:
    // The metric the user chose to look at.
    void metric_changed(const QString& key);
    // The statistics' right-click menu, as the Videos table's: a line's
    // video's export, of what Settings' Exports include.
    void video_export_requested(const std::string& identity);
    // The graph's right-click: frame `frame` of a line's video in Video
    // Compare.
    void video_compare_requested(const std::string& identity, int frame);
    // A line added, given other scores or removed: runs() changed.
    void lines_changed();

protected:
    // Brings the view up to date with the lines changed while hidden.
    void showEvent(QShowEvent* event) override;

private:
    friend class GraphPanelTest;  // the graph's tests (tests/app)

    PanelExports& exports_;
    Host& host_;

    MetricPage* build_page(const MetricDefinition& metric);
    void on_tab_changed(int index);
    // The tab shown built, in place of its stand-in, when first shown.
    void build_current_page();
    void update_metric_hint();
    // The tabs (and the table's mean columns) brought up to date with the
    // metrics the lines have, and the preferred metric shown if a line has
    // it, else the first that one has; whether the tabs changed.
    bool select_available_metric();
    // Whether the pills and the graphs' axes name the metrics: not while no
    // line has a score (the tab then holds the preferred metric's page alone).
    void show_metric_names(bool named);

public:
    // A run started or ended (MainWindow::set_run_ui_active): with nothing
    // scored, the hint says the graphs are on their way rather than asking
    // for a run.
    void set_run_active(bool active);

private:
    void set_metric_tabs(std::vector<const MetricDefinition*> shown, const MetricDefinition& current);
    // The table's columns: the series, a mean per shown metric, the
    // selected metric's statistics, the remove button.
    int mean_column_end() const { return 1 + static_cast<int>(shown_metrics_.size()); }
    bool is_mean_column(int column) const { return column >= 1 && column < mean_column_end(); }
    QWidget* build_action_bar();
    void on_frame_requested(int frame);
    void on_range_dragged(MetricPage* page, double start, double now, bool finished);
    // The frames whose statistics the table gives and the pages shade: the
    // range's two ends in order, or nothing for the whole video.
    std::optional<std::pair<int, int>> selected_frames() const;
    // The range changed (FrameControls::range_changed): every page shades it;
    // once `finished`, the table gives its statistics.
    void on_range_changed(bool finished);
    void refresh_page_controls();
    void cap_panel_heights();
    const MetricDefinition& current_metric() const;
    void setup_stats_table();
    QTableWidgetItem* series_name_item(const SeriesEntry& entry) const;
    void choose_video_color(int row);
    // Every line's look asked for again (VideoColors::looks_changed).
    void on_video_looks_changed();
    std::optional<int> series_id_at_row(int row) const;
    void on_stats_cell_clicked(int row, int column);
    // Whether the line of `identity` can be removed here: one of no Videos
    // row (Host::row_identities).
    bool removable(const std::string& identity) const;
    void on_stats_header_clicked(int column);
    void show_metric_detail(int index);
    void on_stats_item_changed(QTableWidgetItem* item);
    bool add_series(const Run& run);
    void series_changed();
    // The lines changed in a way the view shows: brought up to date now if
    // the tab is on screen, else when it is shown (showEvent) or read.
    void view_changed();
    // The pages, the table and the readouts brought up to date with the
    // lines, once for every change since the last time.
    void refresh_view();
    bool apply_order();
    void set_visible(int series_id, bool visible);
    void refresh_stats_table();
    // Every line's SeriesEntry::shown, from the lines there now (the pages
    // take it in refresh_view).
    void refresh_shown_names();
    // The lines drawn on the page's chart, each with its statistics (of the
    // frame range when one is chosen) and, for a per-video metric (CVVDP),
    // its whole-video score (none for a range): what the statistics table
    // shows and its exports hold.
    struct ShownStats {
        const SeriesEntry* entry;
        ScoreStats stats;
        std::optional<double> whole;
    };
    std::vector<ShownStats> shown_stats();
    // shown_stats as the table shows them: its headings, and (label, colour,
    // cells) a line.
    ExportTable export_table();
    void on_add_saved_run();
    void on_export_png();
    // Difference as CSV..., while the band shows one.
    void on_export_difference();
    // Statistics as CSV... / as JSON...: the statistics table as shown (the
    // page's metric, the lines drawn, the frame range); the CSV each cell's
    // text, the JSON the numbers under the score summary's keys.
    void export_statistics(bool json);
    // The name the page's exports suggest: the one test video shown, or the
    // reference when the lines are of several.
    QString export_stem() const;
    // The page in view's difference pair (MetricPage::difference_pair).
    std::optional<std::pair<int, int>> shown_difference_pair() const;
    void show_stats_menu(const QPoint& position);
    // The tab's export items (docs/ARCHITECTURE.md, "Exports"): the
    // archive of the table's `row`'s video (a line's, or none) and of all
    // the videos, then the quick grabs of what the page shows. The
    // statistics' right-click menu has them all but the graph; the graph's,
    // the graph and the difference; the Export menu, all but a row's video.
    struct StatsMenu {
        std::string identity;  // the row's line's, if any
        QAction* this_video = nullptr;
        QAction* graph = nullptr;
        QAction* statistics_csv = nullptr;
        QAction* statistics_json = nullptr;
        QAction* difference = nullptr;  // while the band shows a difference
    };
    void fill_stats_menu(QMenu& menu, int row, StatsMenu& items, bool graph = false) const;
    // The quick grabs alone: the graph (`graph`), the statistics
    // (`statistics`), and the difference while the band shows one.
    void add_quick_grabs(QMenu& menu, StatsMenu& items, bool graph, bool statistics) const;
    // Each of `items` doing what it says.
    void connect_menu(const StatsMenu& items);
    // The graph's right-click at `position` on `page`'s chart: the frame
    // there in Video Compare, inside the plotting area, then the quick grabs.
    void fill_graph_menu(QMenu& menu, MetricPage& page, const QPoint& position, StatsMenu& items);
    void show_graph_menu(MetricPage& page, const QPoint& position);
    // The statistics' file name without extension, and their text as JSON
    // or CSV (export_statistics' and the save button's).
    QString statistics_stem() const;
    std::string statistics_text(bool json);
    // The save buttons' one-click saves, into the export folder.
    void save_statistics();
    void save_graph();
    // Whether the page shown draws a graph, and its PNG's name.
    bool shown_graph() const;
    QString png_name() const;
    // The exported image's own title: the metric shown, with its notes.
    QString export_title() const;
    // The difference of the lines `pair`: its file's name, and its writing
    // to `path`, said with the files `with` once written.
    QString difference_name(const std::pair<int, int>& pair) const;
    void write_difference(const std::pair<int, int>& pair, const QString& path);

    VideoColors* colors_;
    // By series: ids rise as runs are added, and are given again in the
    // order wanted (apply_order).
    std::map<int, SeriesEntry> entries_;
    VideoNameRule name_rule_;
    // The lines' identities in the order wanted, the Videos table's.
    std::vector<std::string> order_;
    int next_id_ = 0;
    std::string preferred_metric_ = "vmaf";
    ReadoutStyle readout_style_{.compact = false, .corner = ReadoutStyle::Corner::upper_left, .flip = false};
    bool selecting_available_metric_ = false;
    bool populating_stats_ = false;  // the table is being filled: its edits are not the user's
    // The pages, table and readouts are behind the lines (view_changed).
    bool view_stale_ = false;
    FileWrites* file_writes_ = nullptr;
    // The save buttons of the statistics' card and the graph's (issue #224).
    SaveButton* stats_save_ = nullptr;
    SaveButton* graph_save_ = nullptr;
    ElidedLabel* graph_hint_ = nullptr;  // how to read the graph, on the card's title line

    QLabel* stats_hint_ = nullptr;
    QTableWidget* stats_table_ = nullptr;
    RemoveMarkDelegate* remove_marks_ = nullptr;  // the remove column's, moved to it as columns change
    QTabWidget* tabs_ = nullptr;
    TabPills* metric_pills_ = nullptr;  // tabs_' tabs, in rows that wrap (its own bar hidden)
    QLabel* metric_label_ = nullptr;    // "Metric", before the pills, shown with them
    bool metrics_named_ = false;  // show_metric_names: none named until a line has scores
    bool run_active_ = false;     // set_run_active
    std::map<std::string, MetricPage*> pages_;
    // The metrics with a tab and a mean column, in the app's order: those
    // some line has scores of (scored_metrics), or while none has any, the
    // preferred one alone. Never empty.
    std::vector<const MetricDefinition*> shown_metrics_;
    // Go to frame and the frame range (issue #17), shared with the Bitrate tab.
    FrameControls* frame_controls_ = nullptr;
    // The Difference box: on for every page (not saved), drawn where a page
    // shows exactly two lines.
    bool difference_on_ = false;
    QCheckBox* difference_box_ = nullptr;
    ElidedLabel* metric_hint_ = nullptr;  // the note under the graph: one line, whole in its tooltip
};

}  // namespace vml::app
