// Keeps the result tabs (Metric Graphs, Worst Frames, Video Compare) synchronized
// with the Videos table: row order, video colors, and optionally the active metric
// when Settings > Synchronize metric focus across tabs is enabled.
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

// Builds a Video Compare entry for `row_data` (scored or unscored) against `reference`,
// or std::nullopt if the pair is not ready to display.
std::optional<FrameComparisonEntry> frame_comparison_entry(const RowData& row_data,
                                                           const std::optional<VideoInfo>& reference);
// Converts a CompletedRun into a GraphPanel::Run entry.
GraphPanel::Run graph_run_of(const std::shared_ptr<CompletedRun>& run);

class ResultTabs : public QObject {
public:
    // References and callbacks from MainWindow needed to coordinate the result tabs.
    struct Window {
        const RowsModel& rows;  // Video list in table order, plus the reference
        Settings& settings;     // Uses graph_metric and sync_metric_across_tabs
        std::function<void()> settings_changed;  // Persists settings (MainWindow::settings_changed)
        QTabWidget& tabs;
        GraphPanel& graph;
        WorstFramesTab& worst;
        FrameComparePanel& compare;
        VideoColors& colors;
        std::function<void(const QString&)> notify_info;
        // Called after each Video Compare sync so RememberedVideos stays up to date.
        std::function<void()> rows_shown;
    };

    // Connects metric-selection signals across the three result tabs.
    explicit ResultTabs(Window window);

    // Pushes every scored row's result to Metric Graphs.
    void sync_graph();
    // Syncs Metric Graphs, then updates Worst Frames with the graph's lines and highlighted range.
    void sync_worst_frames();
    void add_to_graph(const std::vector<std::shared_ptr<CompletedRun>>& runs);
    // Opens Video Compare at `frame` for `identity`, attaching `list` for worst-frame stepping
    // when opened from Worst Frames, or shows an info notice if the pair/frame is unavailable.
    void show_in_video_compare(const std::string& identity, int frame, const WorstFrameList& list);
    // Syncs all displayable rows (scored or unscored) to Video Compare, VideoColors, and graph order.
    void sync_frame_compare();
    // Coalesced version of sync_frame_compare() deferred to the next event loop turn;
    // updates video colors immediately so concurrent lookups get stable slots.
    void sync_frame_compare_soon();
    // Updates VideoColors slot assignments from the current Videos list (reference gets gray).
    void sync_video_looks();
    // Refreshes the newly opened result tab (`index`).
    void opened(int index);
    // Pre-warms Video Compare playback when switching to an adjacent or frame-jumping tab.
    void prepare_video_compare(int index);
    // Propagates the remembered graph metric to Worst Frames and Video Compare when sync is enabled.
    void metric_sync_turned_on();

private:
    // Handles a metric selection on tab `from`, persisting it and syncing the other tabs if enabled.
    void metric_chosen(int from, const std::string& key);

    Window window_;
    bool frame_compare_sync_due_ = false;  // True while a deferred sync_frame_compare() is queued
};

}  // namespace vml::app
