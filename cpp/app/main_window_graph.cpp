// The window's side of Metric Graphs (the Python app's _sync_graph,
// _open_or_update_graph): the rows' results on the graph.
#include "main_window.h"

#include "quick_save.h"
#include "worst_frames_tab.h"

#include <QTabWidget>

#include <algorithm>
#include <atomic>
#include <string>
#include <utility>

#include "frame_compare_panel.h"
#include "graph_panel.h"
#include "i18n.h"
#include "settings_panel.h"
#include "widgets.h"

namespace vml::app {

std::string new_graph_identity() {
    static std::atomic<long long> next{0};
    return "run:" + std::to_string(++next);
}

void MainWindow::on_tab_changed(int index) {
    // Video Compare left: the tab opened is drawn now, before anything else.
    // Its video is a native window over the window's own picture, which is
    // not drawn under it: there, the picture still held the tab open before
    // Video Compare. The tab switch has hidden that window already, and
    // until the new tab was drawn at the next pass of the event loop, the
    // old tab showed through for a frame or two (KI-24).
    const int left = std::exchange(shown_tab_, index);
    if (left == tab_frame_compare && index != tab_frame_compare) {
        if (QWidget* page = tabs_->currentWidget()) {
            page->repaint();
        }
    }
    // The tab just opened, brought up to date.
    if (index == tab_graph) {
        sync_graph();
    } else if (index == tab_worst_frames) {
        sync_worst_frames();
    } else if (index == tab_frame_compare) {
        sync_frame_compare();
    } else if (index == tab_saved_results) {
        saved_results_panel_->refresh();
    } else if (index == tab_settings) {
        settings_panel().refresh_status();  // built the first time it is opened
    }
    // The list of keys, open (not modal), lists the new tab's.
    if (shortcuts_dialog_ != nullptr && shortcuts_dialog_->isVisible()) {
        shortcuts_dialog_->show_tab(tab_keys(index));
    }
    // Its save buttons greyed or not for what it shows now: what they save
    // may have changed while another tab was open.
    if (QWidget* page = tabs_->widget(index)) {
        for (SaveButton* save : page->findChildren<SaveButton*>()) {
            save->refresh();
        }
    }
    // Ctrl+Tab and Ctrl+Shift+Tab reach Video Compare from the tabs beside
    // it without the pointer crossing its tab, so those tabs prepare its
    // playback as the pointer over its tab does (released again if it is not
    // opened within FrameComparePanel's release_after_ms): its first pair
    // then comes about 125 ms after it opens rather than about 285 ms. Worst
    // Frames is beside it since it became a tab, and its double-click opens
    // a frame there; Metric Graphs, one tab further, opens frames there too.
    if (index == tab_graph || index == tab_worst_frames || index == tab_bitrate) {
        frame_compare_panel_->prepare_playback();
    }
}

void MainWindow::sync_worst_frames() {
    // The graph's lines, every row's result among them (sync_graph), as
    // the tab's videos, and the frames highlighted there.
    sync_graph();
    std::vector<WeakFramesVideo> videos;
    for (const GraphPanel::Run& run : graph_panel_->runs()) {
        videos.push_back({run.identity, run.label, run.result, run.shown, graph_panel_->look_of(*run.result)});
    }
    worst_tab_->set_videos(std::move(videos));
    worst_tab_->set_range(graph_panel_->highlighted_frames());
}

void MainWindow::sync_graph() {
    // Every row's result on the graph. add_runs updates a line of the same
    // identity rather than adding another, leaves one already showing its
    // result alone, and brings the table up to date once, so this is safe at
    // every visit to the tab.
    std::vector<GraphPanel::Run> runs;
    for (const std::shared_ptr<RowData>& row_data : rows_) {
        if (const std::shared_ptr<CompletedRun>& run = row_data->completed_run) {
            runs.push_back({std::shared_ptr<const ComparisonResult>(run, &run->result), run->label, run->graph_identity});
        }
    }
    graph_panel_->add_runs(runs);
}

void MainWindow::add_to_graph(const std::vector<std::shared_ptr<CompletedRun>>& runs) {
    // The runs on the graph; the tab open stays.
    std::vector<GraphPanel::Run> lines;
    for (const std::shared_ptr<CompletedRun>& run : runs) {
        lines.push_back({std::shared_ptr<const ComparisonResult>(run, &run->result), run->label, run->graph_identity});
    }
    graph_panel_->add_runs(lines);
}

void MainWindow::show_in_video_compare(const std::string& identity, int frame, const WorstFrameList& list) {
    sync_frame_compare();  // the rows' pairs as they are now
    switch (frame_compare_panel_->open_at(identity, frame)) {
    case FrameComparePanel::OpenAt::shown: {
        // Worst frames' list, from the stop opened, to step through there.
        const auto stop = std::find_if(list.stops.begin(), list.stops.end(),
                                       [frame](const WorstFrameList::Stop& each) { return each.frame == frame; });
        if (stop == list.stops.end()) {
            frame_compare_panel_->clear_worst_list();
        } else {
            frame_compare_panel_->set_worst_list(list, static_cast<std::size_t>(stop - list.stops.begin()));
        }
        tabs_->setCurrentIndex(tab_frame_compare);
        return;
    }
    // Why the click did nothing, where the window says so (the tab bar's
    // indicator, fading): no window to close.
    case FrameComparePanel::OpenAt::no_pair:
        // A line added from a results file, or one whose row is gone.
        notify_info(app::tr("Video Compare shows the videos of the Videos tab: this line's video is not one of "
                            "them. Add it there to see its frames."));
        return;
    case FrameComparePanel::OpenAt::past_end:
        notify_info(app::tr("Video Compare's frames end at {last}, the end of its shortest video: frame "
                            "{frame} is past it.",
                            {{"last", frame_compare_panel_->last_frame()}, {"frame", frame}}));
        return;
    }
}

}  // namespace vml::app
