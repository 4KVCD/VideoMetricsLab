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

// Use app::tr (from i18n.h) rather than bare QObject::tr(), which falls back to English.
namespace vml::app {

std::optional<FrameComparisonEntry> frame_comparison_entry(const RowData& row_data,
                                                           const std::optional<VideoInfo>& reference) {
    // Build a Video Compare entry for a row whether or not it has been scored.
    if (const std::shared_ptr<CompletedRun>& run = row_data.completed_run) {
        // A completed run already has the exact geometry and detected black-bar crops.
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
        return std::nullopt;  // No reference loaded yet
    }
    const VmafOptions& options = row_data.options;
    const std::optional<ResampleTarget>& resample = options.resample_test;
    if (!resample && !row_data.video_info) {
        return std::nullopt;  // Test file probe has not finished yet
    }
    // Auto-detected crops are only known after a run; preview auto-crop modes uncropped
    // with a notice, while None and Manual crops are applied exactly.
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
    comparison.leads = options.pair_leads();
    if (options.crop_mode == CropMode::manual) {
        try {
            comparison.source_crop = box_from_edges(options.manual_source_crop, comparison.source_info, "the source");
            // Resolution tests compare the source against a resampled version of itself.
            comparison.distorted_crop =
                resample ? comparison.source_crop
                         : box_from_edges(options.manual_test_crop, comparison.distorted_info, "the test video");
        } catch (const CropEntryError&) {
            // Preview uncropped; running the row will report the invalid crop error.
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
    // Keep metric selection in sync across the three result tabs. Metric Graphs only
    // emits metric_changed once it has a scored line, so nothing fires during construction.
    connect(&window_.graph, &GraphPanel::metric_changed, this,
            [this](const QString& key) { metric_chosen(tab_graph, key.toStdString()); });
    connect(&window_.worst, &WorstFramesTab::metric_chosen, this,
            [this](const std::string& key) { metric_chosen(tab_worst_frames, key); });
    connect(&window_.compare, &FrameComparePanel::metric_chosen, this,
            [this](const std::string& key) { metric_chosen(tab_frame_compare, key); });
}

void ResultTabs::metric_chosen(int from, const std::string& key) {
    // Persist Metric Graphs' choice unconditionally; persist and propagate Worst Frames
    // and Video Compare choices only when cross-tab metric sync is enabled.
    Settings& settings = window_.settings;
    if (from != tab_graph && !settings.sync_metric_across_tabs) {
        return;
    }
    settings.graph_metric = key;
    window_.settings_changed();
    if (from != tab_graph) {
        window_.graph.set_preferred_metric(key);  // Emits metric_changed if a line has this metric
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
    // Pre-warm Video Compare playback when switching to adjacent tabs or tabs that jump
    // into Video Compare (Worst Frames, Metric Graphs, Bitrate Viewer), since keyboard
    // navigation bypasses tab hover. Playback releases automatically after release_after_ms.
    if (index == tab_graph || index == tab_worst_frames || index == tab_bitrate) {
        window_.compare.prepare_playback();
    }
}

void ResultTabs::sync_worst_frames() {
    // Refresh Metric Graphs first so Worst Frames mirrors its current lines and highlighted range.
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
    // Sync every scored row to Metric Graphs. add_runs() updates matching identities in
    // place and skips unchanged results, so calling this on every tab visit is cheap.
    std::vector<GraphPanel::Run> runs;
    for (const std::shared_ptr<RowData>& row_data : window_.rows) {
        if (const std::shared_ptr<CompletedRun>& run = row_data->completed_run) {
            runs.push_back(graph_run_of(run));
        }
    }
    window_.graph.add_runs(runs);
}

void ResultTabs::add_to_graph(const std::vector<std::shared_ptr<CompletedRun>>& runs) {
    // Add runs to Metric Graphs without switching the active tab.
    std::vector<GraphPanel::Run> lines;
    for (const std::shared_ptr<CompletedRun>& run : runs) {
        lines.push_back(graph_run_of(run));
    }
    window_.graph.add_runs(lines);
}

void ResultTabs::show_in_video_compare(const std::string& identity, int frame, const WorstFrameList& list) {
    FrameComparePanel& compare = window_.compare;
    sync_frame_compare();  // Ensure Video Compare has the latest row pairs
    switch (compare.open_at(identity, frame)) {
    case FrameComparePanel::OpenAt::shown: {
        // Attach the Worst Frames list starting at the selected frame so the user can step through it.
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
    // Show a non-blocking status notice explaining why the frame could not be opened.
    case FrameComparePanel::OpenAt::no_pair:
        // Occurs for imported graph lines or rows that were removed from the Videos tab.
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
    // Populate Video Compare with every displayable row (including unscored rows, so users
    // can inspect framing or check alignment before running a long calculation), and align
    // Metric Graphs' line order with the Videos table.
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
    window_.rows_shown();  // Notify listeners (e.g. RememberedVideos) of the updated row list
}

void ResultTabs::sync_video_looks() {
    // Assign VideoColors slots in table order (reference gets gray) using the same path
    // key each graph line looks up: result color_path once scored, media_path for
    // scale-direction companions, or the row's own path otherwise.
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
    // Update video colors immediately so any saved-score or bitrate lookup before the
    // deferred sync gets the right slot rather than first-come-first-served.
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
