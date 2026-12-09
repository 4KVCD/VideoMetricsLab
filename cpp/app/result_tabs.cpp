#include "result_tabs.h"

#include <QTabWidget>
#include <QTimer>

#include <algorithm>
#include <utility>

#include "frame_compare_panel.h"
#include "i18n.h"
#include "main_window.h"
#include "series_colors.h"
#include "window_helpers.h"
#include "worst_frames_tab.h"
#include "vml/crop_detect.h"
#include "vml/options.h"
#include "vml/still_pairs.h"

// The text is app::tr's (i18n.h): inside a QObject, a bare tr() is Qt's own,
// which shows the English.
namespace vml::app {

std::optional<FrameComparisonEntry> frame_comparison_entry(const RowData& row_data,
                                                           const std::optional<VideoInfo>& reference) {
    // One entry for a row, scored or not.
    if (const std::shared_ptr<CompletedRun>& run = row_data.completed_run) {
        // A finished run knows the geometry it really used, with the black
        // bars it found.
        FrameComparison comparison = FrameComparison::from_result(run->result);
        comparison.source_info = reference ? *reference : run->result.source_info;
        comparison.distorted_info = row_data.video_info ? *row_data.video_info : run->result.distorted_info;
        read_with_shared_colours(comparison);
        comparison.frame_count = std::max(comparison.frame_count, whole_video_frames(comparison, row_data.options));
        return FrameComparisonEntry{run->graph_identity, run->label, std::move(comparison),
                                    std::shared_ptr<const ComparisonResult>(run, &run->result),
                                    row_data.frame_identity};
    }
    if (!reference) {
        return std::nullopt;  // nothing to compare against yet
    }
    const VmafOptions& options = row_data.options;
    const std::optional<ResampleTarget>& resample = options.resample_test;
    if (!resample && !row_data.video_info) {
        return std::nullopt;  // the test file has not been read yet
    }
    // The crops a run applies are known only once it has run: auto
    // detection measures the video. None and Manual are known now, so they
    // are exact; auto is previewed uncropped, and says so.
    FrameComparison comparison;
    comparison.source_info = *reference;
    comparison.distorted_info = resample ? *reference : *row_data.video_info;
    read_with_shared_colours(comparison);
    comparison.scale_direction = options.scale_direction;
    comparison.scale_algorithm = options.scale_algorithm;
    comparison.resample_target = resample;
    comparison.fps = comparison.distorted_info.fps;
    comparison.frame_count = whole_video_frames(comparison, options);
    comparison.auto_crop_pending = detects_black_bars(options.crop_mode);
    comparison.test_full_frame = options.crop_mode == CropMode::source_only;
    if (!resample) {
        comparison.source_lead = std::max(0LL, options.source_lead_frames);
        comparison.distorted_lead = std::max(0LL, options.test_lead_frames);
    }
    if (options.crop_mode == CropMode::manual) {
        try {
            comparison.source_crop = box_from_edges(options.manual_source_crop, comparison.source_info, "the source");
            // A resolution test's test video is the source's own picture.
            comparison.distorted_crop =
                resample ? comparison.source_crop
                         : box_from_edges(options.manual_test_crop, comparison.distorted_info, "the test video");
        } catch (const CropEntryError&) {
            // Shown uncropped: the row's run says why the crop cannot be cut.
            comparison.source_crop.reset();
            comparison.distorted_crop.reset();
        }
    }
    return FrameComparisonEntry{row_data.frame_identity, text_of(row_data.path.stem()), std::move(comparison),
                                nullptr, row_data.frame_identity};
}

GraphPanel::Run graph_run_of(const std::shared_ptr<CompletedRun>& run) {
    return {std::shared_ptr<const ComparisonResult>(run, &run->result), run->label, run->graph_identity, {}};
}

ResultTabs::ResultTabs(Window window) : window_(std::move(window)) {
    // A metric chosen on any of the three tabs (Metric Graphs' is the one
    // shown next time). Metric Graphs says one only when its own metric tab
    // changes, which needs a scored line: none while the window is built.
    connect(&window_.graph, &GraphPanel::metric_changed, this,
            [this](const QString& key) { metric_chosen(tab_graph, key.toStdString()); });
    connect(&window_.worst, &WorstFramesTab::metric_chosen, this,
            [this](const std::string& key) { metric_chosen(tab_worst_frames, key); });
    connect(&window_.compare, &FrameComparePanel::metric_chosen, this,
            [this](const std::string& key) { metric_chosen(tab_frame_compare, key); });
}

void ResultTabs::metric_chosen(int from, const std::string& key) {
    // A metric chosen on Worst Frames or Video Compare, with Synchronize
    // metric focus across tabs: Metric Graphs' too, and the one shown next
    // time; then the other tab's (shown there where a line or the pair has
    // it). Metric Graphs' own is remembered either way.
    Settings& settings = window_.settings;
    if (from != tab_graph && !settings.sync_metric_across_tabs) {
        return;
    }
    settings.graph_metric = key;
    window_.settings_changed();
    if (from != tab_graph) {
        window_.graph.set_preferred_metric(key);  // says it back (metric_changed) where a line shows it
    }
    if (!settings.sync_metric_across_tabs) {
        return;
    }
    if (from != tab_worst_frames) {
        window_.worst.prefer_metric(key);
    }
    if (from != tab_frame_compare) {
        window_.compare.prefer_metric(key);
    }
}

void ResultTabs::metric_sync_turned_on() {
    window_.worst.prefer_metric(window_.settings.graph_metric);
    window_.compare.prefer_metric(window_.settings.graph_metric);
}

void ResultTabs::opened(int index) {
    if (index == tab_graph) {
        sync_graph();
    } else if (index == tab_worst_frames) {
        sync_worst_frames();
    } else if (index == tab_frame_compare) {
        sync_frame_compare();
    }
}

void ResultTabs::prepare_video_compare(int index) {
    // Ctrl+Tab and Ctrl+Shift+Tab reach Video Compare from the tabs beside
    // it without the pointer crossing its tab, so those tabs prepare its
    // playback as the pointer over its tab does (released again if it is not
    // opened within FrameComparePanel's release_after_ms): its first pair
    // then comes about 125 ms after it opens rather than about 285 ms. Worst
    // Frames is beside it since it became a tab, and its double-click opens
    // a frame there; Metric Graphs, one tab further, opens frames there too.
    if (index == tab_graph || index == tab_worst_frames || index == tab_bitrate) {
        window_.compare.prepare_playback();
    }
}

void ResultTabs::sync_worst_frames() {
    // The graph's lines, every row's result among them (sync_graph), as
    // the tab's videos, and the frames highlighted there.
    sync_graph();
    GraphPanel& graph = window_.graph;
    std::vector<WeakFramesVideo> videos;
    for (const GraphPanel::Run& run : graph.runs()) {
        videos.push_back({run.identity, run.label, run.result, run.shown, graph.look_of(*run.result)});
    }
    window_.worst.set_videos(std::move(videos));
    window_.worst.set_range(graph.highlighted_frames());
}

void ResultTabs::sync_graph() {
    // Every row's result on the graph. add_runs updates a line of the same
    // identity rather than adding another, leaves one already showing its
    // result alone, and brings the table up to date once, so this is safe at
    // every visit to the tab.
    std::vector<GraphPanel::Run> runs;
    for (const std::shared_ptr<RowData>& row_data : window_.rows) {
        if (const std::shared_ptr<CompletedRun>& run = row_data->completed_run) {
            runs.push_back(graph_run_of(run));
        }
    }
    window_.graph.add_runs(runs);
}

void ResultTabs::add_to_graph(const std::vector<std::shared_ptr<CompletedRun>>& runs) {
    // The runs on the graph; the tab open stays.
    std::vector<GraphPanel::Run> lines;
    for (const std::shared_ptr<CompletedRun>& run : runs) {
        lines.push_back(graph_run_of(run));
    }
    window_.graph.add_runs(lines);
}

void ResultTabs::show_in_video_compare(const std::string& identity, int frame, const WorstFrameList& list) {
    FrameComparePanel& compare = window_.compare;
    sync_frame_compare();  // the rows' pairs as they are now
    switch (compare.open_at(identity, frame)) {
    case FrameComparePanel::OpenAt::shown: {
        // Worst frames' list, from the stop opened, to step through there.
        const auto stop = std::find_if(list.stops.begin(), list.stops.end(),
                                       [frame](const WorstFrameList::Stop& each) { return each.frame == frame; });
        if (stop == list.stops.end()) {
            compare.clear_worst_list();
        } else {
            compare.set_worst_list(list, static_cast<std::size_t>(stop - list.stops.begin()));
        }
        window_.tabs.setCurrentIndex(tab_frame_compare);
        return;
    }
    // Why the click did nothing, where the window says so (the tab bar's
    // indicator, fading): no window to close.
    case FrameComparePanel::OpenAt::no_pair:
        // A line added from a results file, or one whose row is gone.
        window_.notify_info(app::tr("Video Compare shows the videos of the Videos tab: this line's video is not one "
                                    "of them. Add it there to see its frames."));
        return;
    case FrameComparePanel::OpenAt::past_end:
        window_.notify_info(app::tr("Video Compare's frames end at {last}, the end of its shortest video: frame "
                                    "{frame} is past it.",
                                    {{"last", compare.last_frame()}, {"frame", frame}}));
        return;
    }
}

void ResultTabs::sync_frame_compare() {
    // Every row of the table the tab can show, in the table's order: not
    // only scored rows, on purpose. Seeing a source and an encode side by
    // side is useful in itself: to check framing, to find a scene worth
    // measuring, or to see whether an encode is the same content at all,
    // before a feature-length calculation. Metric Graphs lists its lines in
    // the table's order too: called after every change to the rows, this
    // keeps both in step with it.
    frame_compare_sync_due_ = false;
    std::vector<FrameComparisonEntry> entries;
    std::vector<std::string> graph_order;
    for (const std::shared_ptr<RowData>& row_data : window_.rows) {
        if (std::optional<FrameComparisonEntry> entry = frame_comparison_entry(*row_data, window_.rows.reference())) {
            entries.push_back(std::move(*entry));
        }
        if (row_data->completed_run) {
            graph_order.push_back(row_data->completed_run->graph_identity);
        }
    }
    window_.compare.set_runs(std::move(entries));
    sync_video_looks();
    window_.graph.set_order(std::move(graph_order));
    window_.rows_shown();  // the rows removed, reordered or given a new reference
}

void ResultTabs::sync_video_looks() {
    // The videos' looks follow the list: each row its slot, the reference
    // gray. Each row by the path its line's look is asked by (color_path):
    // its result's once scored; else its own path, or for a scale direction
    // companion the video it compares the other way.
    const RowsModel& rows = window_.rows;
    std::vector<std::filesystem::path> tests;
    for (const std::shared_ptr<RowData>& row_data : rows) {
        if (row_data->completed_run) {
            tests.push_back(color_path(row_data->completed_run->result));
        } else if (row_data->media_path &&
                   row_data->path ==
                       synthetic_scale_direction_variant_path(*row_data->media_path, row_data->options.scale_direction)) {
            tests.push_back(*row_data->media_path);
        } else {
            tests.push_back(row_data->path);
        }
    }
    window_.colors.set_list(rows.reference() ? std::optional(rows.reference()->path) : std::nullopt, tests);
}

void ResultTabs::sync_frame_compare_soon() {
    // The looks at once: a lookup before the sync (a saved result found, a
    // bitrate read) would otherwise give a slot by who asked first.
    sync_video_looks();
    if (frame_compare_sync_due_) {
        return;
    }
    frame_compare_sync_due_ = true;
    QTimer::singleShot(0, this, [this] {
        if (frame_compare_sync_due_) {
            sync_frame_compare();
        }
    });
}

}  // namespace vml::app
