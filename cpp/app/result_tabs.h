// The result tabs kept in step with the Videos list (the Python app's
// _sync_graph): Metric Graphs' lines, Worst Frames' videos and Video
// Compare's pairs, in the table's order, the videos' looks, and the metric
// shown on the three, kept the same where Settings ask (Synchronize metric
// focus across tabs).
#pragma once

#include <QObject>
#include <QString>

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "graph_panel.h"
#include "rows_model.h"
#include "vml/settings.h"

class QTabWidget;

namespace vml::app {

class FrameComparePanel;
struct FrameComparisonEntry;
class VideoColors;
class WorstFramesTab;
struct WorstFrameList;

// A row's entry in Video Compare, scored or not, against `reference` (the
// Videos tab's); nothing while it cannot be shown.
std::optional<FrameComparisonEntry> frame_comparison_entry(const RowData& row_data,
                                                           const std::optional<VideoInfo>& reference);
// A finished run as a line of Metric Graphs.
GraphPanel::Run graph_run_of(const std::shared_ptr<CompletedRun>& run);

class ResultTabs : public QObject {
public:
    // What the result tabs need of their window.
    struct Window {
        const RowsModel& rows;  // the Videos list, in the table's order, and its reference
        Settings& settings;     // graph_metric, sync_metric_across_tabs
        std::function<void()> settings_changed;  // saves them (MainWindow::settings_changed)
        QTabWidget& tabs;
        GraphPanel& graph;
        WorstFramesTab& worst;
        FrameComparePanel& compare;
        VideoColors& colors;
        std::function<void(const QString&)> notify_info;
        // The rows as Video Compare now lists them (each sync): the videos
        // remembered for the next start follow them.
        std::function<void()> rows_shown;
    };

    // Made once the three tabs are: keeps the metric chosen on each in step.
    explicit ResultTabs(Window window);

    // Every row's result on the graph.
    void sync_graph();
    // The Worst Frames tab given the graph's lines and its highlighted
    // frames, as they are now.
    void sync_worst_frames();
    void add_to_graph(const std::vector<std::shared_ptr<CompletedRun>>& runs);
    // Video Compare at `frame` of the pair `identity` (a graph line's), or
    // why it cannot show it; with Worst frames' `list` to step through, if
    // opened from it.
    void show_in_video_compare(const std::string& identity, int frame, const WorstFrameList& list);
    // Makes Video Compare list every row it can show, scored or not.
    void sync_frame_compare();
    // The same, once the events already queued have been handled: saved
    // scores arrive a row at a time, and each sync goes over every row.
    void sync_frame_compare_soon();
    // The Videos list handed to the videos' looks (VideoColors::set_list), as soon as
    // rows change: their slots, the reference gray.
    void sync_video_looks();
    // The tab `index` opened: Metric Graphs, Worst Frames or Video Compare
    // brought up to date.
    void opened(int index);
    // The tab `index` opened, beside Video Compare: its playback prepared.
    void prepare_video_compare(int index);
    // Synchronize metric focus across tabs turned on: Worst Frames and Video
    // Compare take Metric Graphs' metric (the one remembered).
    void metric_sync_turned_on();

private:
    // A metric chosen on the tab `from`: Metric Graphs' is always the one
    // shown next time; another tab's only with the sync on. With it on, the
    // other tabs show it where a line or the pair has it.
    void metric_chosen(int from, const std::string& key);

    Window window_;
    bool frame_compare_sync_due_ = false;  // sync_frame_compare_soon asked, not yet done
};

}  // namespace vml::app
