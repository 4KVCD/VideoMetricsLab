// The window's side of the Video Compare tab: which pairs it lists, and where
// black bars found are kept.
#include <QTimer>
#include <QtGlobal>

#include <algorithm>
#include <atomic>

#include "frame_compare_panel.h"
#include "graph_panel.h"
#include "series_colors.h"
#include "main_window.h"
#include "window_helpers.h"
#include "vml/crop_detect.h"
#include "vml/ffmpeg_run.h"
#include "vml/metric_cache.h"
#include "vml/options.h"
#include "vml/still_pairs.h"

namespace vml::app {

std::string new_frame_identity() {
    static std::atomic<long long> next{0};
    return "row:" + std::to_string(++next);
}

void MainWindow::sync_frame_compare() {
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
    for (const std::shared_ptr<RowData>& row_data : rows_) {
        if (std::optional<FrameComparisonEntry> entry = frame_comparison_entry(*row_data)) {
            entries.push_back(std::move(*entry));
        }
        if (row_data->completed_run) {
            graph_order.push_back(row_data->completed_run->graph_identity);
        }
    }
    frame_compare_panel_->set_runs(std::move(entries));
    sync_video_looks();
    graph_panel_->set_order(std::move(graph_order));
    open_videos_changed();  // the rows removed, reordered or given a new reference
}

void MainWindow::sync_video_looks() {
    // The videos' looks follow the list: each row its slot, the reference
    // gray. Each row by the path its line's look is asked by (color_path):
    // its result's once scored; else its own path, or for a scale direction
    // companion the video it compares the other way.
    std::vector<std::filesystem::path> tests;
    for (const std::shared_ptr<RowData>& row_data : rows_) {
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
    video_colors_->set_list(rows_.reference() ? std::optional(rows_.reference()->path) : std::nullopt, tests);
}

void MainWindow::sync_frame_compare_soon() {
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

std::optional<FrameComparisonEntry> MainWindow::frame_comparison_entry(const RowData& row_data) const {
    // One entry for a row, scored or not.
    if (const std::shared_ptr<CompletedRun>& run = row_data.completed_run) {
        // A finished run knows the geometry it really used, with the black
        // bars it found.
        FrameComparison comparison = FrameComparison::from_result(run->result);
        comparison.source_info = rows_.reference() ? *rows_.reference() : run->result.source_info;
        comparison.distorted_info = row_data.video_info ? *row_data.video_info : run->result.distorted_info;
        read_with_shared_colours(comparison);
        comparison.frame_count = std::max(comparison.frame_count, whole_video_frames(comparison, row_data.options));
        return FrameComparisonEntry{run->graph_identity, run->label, std::move(comparison),
                                    std::shared_ptr<const ComparisonResult>(run, &run->result),
                                    row_data.frame_identity};
    }
    if (!rows_.reference()) {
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
    comparison.source_info = *rows_.reference();
    comparison.distorted_info = resample ? *rows_.reference() : *row_data.video_info;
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

}  // namespace vml::app
