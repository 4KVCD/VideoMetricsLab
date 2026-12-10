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
#include <QPixmap>
#include <QString>
#include <QWidget>

#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "export_image.h"
#include "export_indicator.h"
#include "metric_page.h"
#include "series_colors.h"
#include "quick_save.h"
#include "dialogs.h"
#include "panel_exports.h"
#include "results_export.h"
#include "tab_widgets.h"
#include "table_widgets.h"
#include "theme.h"
#include "video_names.h"
#include "vml/metrics.h"
#include "vml/results.h"
#include "vml/stats.h"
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

// The video a result's line takes its look from (VideoColors): the recorded
// test video, but the real file for a scale direction companion (the test
// video it compares the other way), which shares that video's look.
std::filesystem::path color_path(const ComparisonResult& result);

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
    // The export items of the tab's menus (docs/ARCHITECTURE.md, "Exports"),
    // those a menu has. The statistics' right-click menu: the archive of the
    // table's `row`'s video (a line's, or none), then the statistics and the
    // difference; their Save button's, those two; the graph's right-click
    // menu, the graph and the difference.
    struct StatsMenu {
        std::string identity;  // the row's line's, if any
        QAction* this_video = nullptr;
        QAction* graph = nullptr;
        QAction* statistics_csv = nullptr;
        QAction* statistics_json = nullptr;
        QAction* difference = nullptr;  // while the band shows a difference
    };
    void fill_stats_menu(QMenu& menu, int row, StatsMenu& items) const;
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
    // The difference of two lines: its file's name, and its writing to
    // `path`, said once written.
    QString difference_name(const std::pair<int, int>& pair) const;
    void write_difference(std::shared_ptr<const ComparisonResult> first, std::shared_ptr<const ComparisonResult> second,
                          const QString& path);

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
