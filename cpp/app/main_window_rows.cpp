// MainWindow test-video rows: adding, probing, resample tests, status/cell
// updates, length/alignment notes, ordering, sorting, and removal.
#include "main_window.h"
#include "run_waits.h"
#include "result_tabs.h"
#include "remembered_videos.h"
#include "vml/comparison_list.h"
#include "vml/gpu_frames.h"

#include "bitrate_panel.h"
#include "click_twice.h"
#include "quick_save.h"

#include <QtConcurrent/QtConcurrentRun>
#include <QDialog>
#include <QScopedValueRollback>
#include <QTimer>

#include <algorithm>
#include <cmath>
#include <functional>
#include <utility>

#include "app_dialog.h"
#include "ffmpeg_presence.h"
#include "formatting.h"
#include "graph_panel.h"
#include "i18n.h"
#include "resample_target_dialog.h"
#include "theme.h"
#include "vml/ffmpeg_tools.h"
#include "vml/film_grain_scoring.h"
#include "vml/geometry.h"
#include "vml/metric_cache.h"
#include "vml/vship.h"
#include "vml/vship_run.h"
#include "window_helpers.h"

namespace vml::app {

// --------------------------------------------------------------- Test videos

int MainWindow::add_table_row(const std::filesystem::path& path) {
    waits_->drop();
    // Appending at the end invalidates any active column sort order.
    videos_->clear_sort();
    // Seed each new row with an independent copy of the current defaults.
    auto row_data = std::make_shared<RowData>();
    row_data->path = path;
    row_data->options = default_options_;
    row_data->extra_metric_keys = default_extra_metric_keys_;
    // Presets define only the display; resize_to_display starts off per row.
    const CvvdpPreset preset = new_row_cvvdp_preset();
    row_data->cvvdp.display = preset.settings.display;
    row_data->cvvdp_preset = preset.name;
    row_data->cvvdp_automatic = cvvdp_default_automatic();
    const int row = videos_->append(std::move(row_data));
    set_row_metrics(row);
    return row;
}

void MainWindow::on_list_changed(VideosTable::ListChange change) {
    if (change != VideosTable::ListChange::added) {
        on_table_selection_changed();  // Immediately update panel row indices.
    }
    if (change == VideosTable::ListChange::removed) {
        refresh_length_note();
        // Defer downstream cleanup until idle so an import that replaces a row
        // doesn't drop its colour or remove it from the Bitrate Viewer in between.
        rows_removed_timer_.start();
        return;
    }
    // Keep Video Compare, Metric Graphs, and remembered videos in table order.
    result_tabs_->sync_frame_compare_soon();
}

void MainWindow::refresh_metric_cells() {
    // Refresh every row's metric cells after a GPU probe updates metric availability.
    for (int row = 0; row < static_cast<int>(rows_.size()); ++row) {
        set_row_metrics(row);
    }
    videos_->schedule_best_worst();
}

void MainWindow::on_vship_checked() {
    // Refresh metric availability after a Vship probe finishes. If Vship-fast
    // fell back to Vship 5.1.2 (vship_build_in_use), re-check saved scores for
    // Vship-fast rows (skipping while a run is active).
    refresh_metric_cells();
    const bool vship51_in_use = vship_build_in_use(VshipBuild::fast) == VshipBuild::stock;
    if (vship51_in_use && !vship51_in_use_) {
        if (run_active_) {
            return;
        }
        std::vector<int> rows;
        for (int row = 0; row < static_cast<int>(rows_.size()); ++row) {
            const DeviceChoices& devices = rows_[static_cast<std::size_t>(row)]->options.devices;
            if (std::ranges::any_of(metrics_with_a_device(), [&devices](std::string_view key) {
                    return is_vship_metric(key) && devices.of(key) == MetricDevice::gpu;
                })) {
                rows.push_back(row);
            }
        }
        reload_saved_scores(rows);
    }
    vship51_in_use_ = vship51_in_use;
}

void MainWindow::set_row_metrics(int row) {
    const RowData& row_data = *rows_[static_cast<std::size_t>(row)];
    const QString cvvdp_elsewhere = cvvdp_elsewhere_note(row_data);
    videos_->show_metric_cells(row, [&](const MetricColumn& metric) {
        return metric_cell_look(row_data, metric, metrics_, cvvdp_elsewhere);
    });
    videos_->schedule_best_worst();
    refresh_row_state(row);
    set_row_black_bars(row);
    set_row_scaling(row);
}

void MainWindow::refresh_row_state(int row) {
    // Update the row's status styling on its filename cell.
    const RowData& row_data = *rows_[static_cast<std::size_t>(row)];
    videos_->show_name(row, name_look(row_data, metrics_.row_state(row_data)));
}

void MainWindow::set_row_black_bars(int row, bool probe_failed) {
    videos_->show_bars(row, black_bars_look(*rows_[static_cast<std::size_t>(row)], probe_failed));
}

void MainWindow::set_row_scaling(int row) {
    videos_->show_scaling(row, resize_mismatch(*rows_[static_cast<std::size_t>(row)], rows_.reference()));
}

void MainWindow::set_row_info(int row, const std::optional<VideoInfo>& info, const QString& error) {
    if (!error.isEmpty() || !info) {
        set_row_status(row, RowState::failed, error);
        // Clear any previous length warning on probe failure.
        videos_->show_info(row, InfoLook{.text = app::tr("Probe failed"),
                                         .tooltip = error,
                                         .warns = false,
                                         .foreground = {CellForeground::Write::brush, theme::color("failed")}});
        videos_->show_bitrate(row, QString());
        videos_->show_scaling(row, ScalingNote{});
        set_row_black_bars(row, true);
    } else {
        // Include duration alongside media info, matching the reference label.
        const QString length = length_string(*info);
        // Clear the grey probing placeholder colour so the probed row looks active.
        videos_->show_info(row, InfoLook{.text = media_info_string(*info) +
                                                 (length.isEmpty() ? QString() : "  (" + length + ")"),
                                         .tooltip = std::nullopt,
                                         .warns = std::nullopt,
                                         .foreground = {CellForeground::Write::clear, QColor()}});
        set_row_bitrate(row, *info);
        RowData& row_data = *rows_[static_cast<std::size_t>(row)];
        row_data.video_info = info;
        // Pre-check repeated packet timestamps in the background so Video Compare's
        // native player knows before first playback whether to count frames.
        if (!info->is_raw_stream() && !timestamps_repeat_known(info->path) && !ffmpeg_->tools().ffprobe.path.empty()) {
            (void)QtConcurrent::run([ffprobe = ffmpeg_->tools().ffprobe.path, path = info->path] {
                timestamps_repeat_early(ffprobe, path);
            });
        }
        if (row_data.completed_run && !row_data.options.resample_test) {
            // Refresh cached metadata with the current probe reading (on_saved_found
            // may have populated completed_run before probing finished).
            row_data.completed_run->result.distorted_info.take_current_reading(*info);
        }
        mark_row_length(row);  // Update tooltip with film grain and length comparison.
        set_row_scaling(row);
        if (row_data.analysis_status == RowState::reading) {
            row_data.analysis_status.reset();
            set_row_metrics(row);
        }
        set_row_black_bars(row);
    }
    // Refit content columns to the new probe text while keeping them user-resizable.
    videos_->refit_content_columns();
}

void MainWindow::set_row_status(int row, RowState state, const QString& detail) {
    RowData& row_data = *rows_[static_cast<std::size_t>(row)];
    row_data.analysis_status = state;
    row_data.status_detail = detail;
    refresh_row_state(row);
}

void MainWindow::on_add_distorted() {
    const QStringList paths =
        dialogs_.open_files_at(app::tr("Select test videos"), video_dialog_dir("test"));
    if (paths.isEmpty() || too_late_to_change()) {
        return;
    }
    remember_video_dir("test", path_of(paths.front()));
    std::vector<std::filesystem::path> chosen;
    for (const QString& path : paths) {
        chosen.push_back(path_of(path));
    }
    add_test_videos(chosen);
    show_metrics_hint();
}

void MainWindow::on_files_dropped_on_table(const QStringList& paths) {
    if (run_active_ || paths.isEmpty()) {
        return;
    }
    const std::vector<std::filesystem::path> videos = videos_of_drop(paths);
    if (!videos.empty()) {
        remember_video_dir("test", videos.front());
        add_test_videos(videos);
        show_metrics_hint();
    }
}

void MainWindow::add_test_videos(const std::vector<std::filesystem::path>& paths) {
    // Append new rows immediately and probe metadata / look up saved scores in
    // the background. For paths already listed, offer a film-grain twin row.
    std::vector<std::filesystem::path> added;
    std::vector<std::filesystem::path> listed;
    for (const std::filesystem::path& path : paths) {
        const auto same = [&path](const std::filesystem::path& other) { return same_path(path, other); };
        if (std::any_of(rows_.begin(), rows_.end(), [&same](const auto& row) { return same(row->path); })) {
            listed.push_back(path);
            continue;
        }
        if (std::any_of(added.begin(), added.end(), same)) {
            continue;
        }
        added.push_back(path);
    }
    const int first_added = static_cast<int>(rows_.size());  // Rows append at the end.
    for (const std::filesystem::path& path : added) {
        const int row = add_table_row(path);
        set_row_status(row, RowState::reading);
    }
    if (!added.empty()) {
        // Select the first added row if nothing is selected so the Options panel populates.
        videos_->select_if_none(first_added);
        start_media_probe(added);
        start_cache_lookup(added);
    }
    offer_film_grain_twins(listed);
}

void MainWindow::on_add_resample_test() {
    // Prompt for a resolution test target, or show a callout if none can be added.
    if (!rows_.reference()) {
        call_for_reference(add_resample_button_);
        return;
    }
    const Size reference(rows_.reference()->width, rows_.reference()->height);
    if (!resolution_test_possible(*rows_.reference())) {
        call_out(add_resample_button_, app::tr("No smaller size to test"),
                 app::tr("This reference is already as small as the smallest resolution test ({width} pixels wide).",
                         {{"width", resample_smallest_width(reference)}}));
        return;
    }
    // Default to the current scale algorithm; disable targets already in the list.
    ResampleTargetDialog dialog(reference, default_options_.scale_algorithm, this,
                                [this](const ResampleTarget& target) { return resample_test_added(target); });
    if (dialog.exec() == QDialog::Accepted && !too_late_to_change()) {
        add_resample_test(dialog.target());
    }
}

bool MainWindow::resample_test_added(const ResampleTarget& target) const {
    return rows_.reference() &&
           row_index_of_path(
               resolution_test_entry(ComparisonEntry{}, *rows_.reference(), target.width, target.scaler).entry.path);
}

void MainWindow::add_resample_test(const ResampleTarget& target) {
    // Add a resolution test row for `target` on the current reference.
    const ComparisonEntry entry =
        resolution_test_entry(ComparisonEntry{}, *rows_.reference(), target.width, target.scaler).entry;
    if (resample_test_added(target)) {
        // Normally unreachable from the dialog (which disables duplicates), kept as a guard.
        dialogs_.inform(app::tr("Already added"),
                        app::tr("A {label} resolution test for this reference is already in the list.",
                                {{"label", QString::fromStdString(target.label + " " + target.scaler)}}));
        return;
    }
    add_resample_row(entry, false);
}

void MainWindow::add_resample_row(const ComparisonEntry& entry, bool whole_entry) {
    const int row = add_table_row(entry.path);
    RowData& row_data = *rows_[static_cast<std::size_t>(row)];
    // Resolution tests decode only the reference and generate the distorted video
    // in the filter graph, so saved scores key off the reference path + target options.
    if (whole_entry) {
        take_entry(row_data, entry);
    } else {
        row_data.media_path = entry.media_path;
        row_data.options.resample_test = entry.options.resample_test;
    }
    row_data.video_info = *rows_.reference();
    set_resample_row_info(row, *row_data.options.resample_test);
    set_row_metrics(row);  // Redraw metric cells now that video_info is set.
    videos_->select_if_none(row);  // Match add_test_videos selection behavior.
    start_cache_lookup({entry.path});
}

void MainWindow::set_resample_row_info(int row, const ResampleTarget& target) {
    // Display the downscale/upscale target sizes and FFmpeg scaler name.
    const VideoInfo& info = *rows_.reference();
    RowData& row_data = *rows_[static_cast<std::size_t>(row)];
    row_data.options.scale_algorithm = target.scaler;  // Shown in the Options panel.
    // If completed, use the cropped content size that was actually scaled.
    const std::shared_ptr<CompletedRun>& run = row_data.completed_run;
    const Size picture = run ? content_size(run->result.source_info, run->result.source_crop) : Size(info.width, info.height);
    const int down_h = resample_down_height(target.width, picture);
    videos_->show_info(row, InfoLook{.text = app::tr("Downscale to {down}, upscale back to {back}",
                                                     {{"down", size_text(target.width, down_h)},
                                                      {"back", size_text(picture.first, picture.second)}}) +
                                             " (" + QString::fromStdString(target.scaler) + ")",
                                     .tooltip = std::nullopt,
                                     .warns = std::nullopt,
                                     .foreground = {}});
    mark_row_length(row);  // Refresh tooltip.
    videos_->show_bitrate(row, "N/A");
    set_row_black_bars(row);
    videos_->refit_content_columns();  // Match set_row_info.
}

ReadRules MainWindow::read_rules(StreamScan scan) const {
    ReadRules rules;
    rules.ffprobe = find_tool("ffprobe", settings_);
    rules.ffmpeg = find_tool("ffmpeg", settings_);
    rules.scan = scan;
    return rules;
}

int MainWindow::start_read(const QStringList& paths, StreamScan scan, ReadAnswers answers) {
    const int batch = next_read_batch_++;
    // Callbacks run asynchronously on this thread, after `read_batches_[batch]` exists.
    read_batches_[batch].unread = std::set<QString>(paths.begin(), paths.end());
    read_batches_[batch].reads = read_videos(paths, session_.videos(), read_rules(scan), tasks_.post(),
                                             batch_answers(batch, std::move(answers)));
    return batch;
}

ReadAnswers MainWindow::batch_answers(int batch, ReadAnswers answers) {
    // Notify waiting runs after each probe completes, deferred via singleShot so
    // starting a run (which may open dialogs) doesn't run inside a probe callback.
    const auto progressed = [this] {
        if (waits_->waiting_for_reads()) {
            QTimer::singleShot(0, this, [this] { reads_progressed(); });
        }
    };
    answers.probed = [this, batch, progressed, then = std::move(answers.probed)](const Probed& probed) {
        if (const auto found = read_batches_.find(batch); found != read_batches_.end()) {
            found->second.unread.erase(probed.path);
        }
        if (then) {
            then(probed);
        }
        progressed();
    };
    answers.lane_probed = [this, batch, progressed, then = std::move(answers.lane_probed)] {
        if (const auto found = read_batches_.find(batch); found != read_batches_.end()) {
            found->second.lane_taken = true;
            found->second.unread.clear();  // Includes any cancelled reads.
        }
        if (then) {
            then();
        }
        progressed();
    };
    answers.finished = [this, batch, then = std::move(answers.finished)] {
        read_batches_.erase(batch);
        if (then) {
            then();
        }
    };
    return answers;
}

bool MainWindow::reading_videos() const {
    return std::any_of(read_batches_.begin(), read_batches_.end(),
                       [](const auto& item) { return !item.second.lane_taken; });
}

bool MainWindow::reading_videos(std::optional<int> batch) const {
    const auto found = batch ? read_batches_.find(*batch) : read_batches_.end();
    return found != read_batches_.end() && !found->second.lane_taken;
}

void MainWindow::cancel_read(std::optional<int> batch) {
    if (const auto found = batch ? read_batches_.find(*batch) : read_batches_.end(); found != read_batches_.end()) {
        found->second.reads->cancel();
    }
}

void MainWindow::stop_background_reads() {
    for (auto& [number, batch] : read_batches_) {
        batch.reads->cancel();
    }
    tasks_.cancel_all();  // Cancel pending saved-score lookups.
    bars_ahead_.cancel();
}

void MainWindow::start_media_probe(const std::vector<std::filesystem::path>& paths) {
    // Intentionally does not cancel earlier probes: a file's probed metadata
    // remains valid regardless of subsequent UI actions.
    if (paths.empty()) {
        return;
    }
    QStringList texts;
    for (const std::filesystem::path& path : paths) {
        texts.append(text_of(path));
    }
    start_read(texts, StreamScan::every_codec,
               {.probed = [this](const Probed& probed) { on_probed(probed); },
                .lane_probed = [this] { on_lane_probed(); },
                .rate_estimated = [this](const RateEstimated& estimated) { on_rate_estimated(estimated); }});
    show_reading(ntr("Reading {count} video...", "Reading {count} videos...", static_cast<long long>(paths.size())));
}

void MainWindow::on_probed(const Probed& probed) {
    const std::optional<int> row = row_index_of_path(path_of(probed.path));
    if (!row) {
        return;  // Row was removed while the probe was in flight.
    }
    // Probing can discover film grain, which changes the cache lookup token.
    // If the token changed since the initial lookup, invalidate any mismatched
    // scores and queue a re-lookup when the probe lane finishes.
    const RowData& row_data = *rows_[static_cast<std::size_t>(*row)];
    const auto token = [&] {
        return lookup_token(rows_.reference()->path, row_data.identity_path(), analysis_request_of(row_data));
    };
    const std::optional<std::string> asked = rows_.reference() ? std::optional(token()) : std::nullopt;
    std::optional<VideoInfo> info = probed.info;
    // If this video was re-added while its film-grain twin is still in the
    // table, force the opposite film-grain choice so both rows don't match.
    const auto twin = std::find_if(rows_.begin(), rows_.end(), [&row_data](const auto& other) {
        return other->film_grain_twin_of && other->video_info && same_path(*other->film_grain_twin_of, row_data.path);
    });
    const std::optional<bool> twin_other =
        twin != rows_.end() ? std::optional(effective_film_grain(*(*twin)->video_info).scoring != GrainScoring::with)
                            : std::nullopt;
    const std::optional<bool> with =
        film_grain_choice_on_read(row_data.film_grain_from_list, twin_other, settings_.film_grain_default);
    if (info && with && film_grain_choosable(*info)) {
        info->with_film_grain = *with;  // Initial choice until overridden.
    }
    set_row_info(*row, info, info ? QString() : probed.error);
    // Keep Video Compare up to date while it is visible (coalesced per batch).
    if (tabs_->currentIndex() == tab_frame_compare) {
        result_tabs_->sync_frame_compare_soon();
    }
    if (asked && token() != *asked) {
        invalidate_completed_results({*row});
        probed_lookups_.push_back(row_data.path);
    }
}

void MainWindow::on_lane_probed() {
    if (!probed_lookups_.empty()) {
        start_cache_lookup(std::exchange(probed_lookups_, {}));
    }
    if (reading_videos()) {
        return;  // Another probe batch is still running.
    }
    add_listed_variants();
    detect_bars_ahead();
    if (!run_active_) {
        end_reading();
    }
    on_table_selection_changed();
    // Defer prompting so a modal dialog's event loop cannot re-enter this slot.
    QTimer::singleShot(0, this, [this] { ask_new_frame_rates(); });
}

void MainWindow::detect_bars_ahead() {
    // Pre-detect black bars in the background for videos with Auto crop mode
    // (and the reference if any row or the default uses Auto).
    if (ffmpeg_->tools().ffmpeg.path.empty()) {
        return;  // FFmpeg unavailable; runs cannot start either.
    }
    std::vector<VideoInfo> wanted;
    bool reference_wanted = detects_black_bars(default_options_.crop_mode);
    for (const std::shared_ptr<RowData>& row_data : rows_) {
        reference_wanted = reference_wanted || detects_black_bars(row_data->options.crop_mode);
        if (row_data->video_info && !row_data->options.resample_test &&
            row_data->options.crop_mode == CropMode::automatic) {
            wanted.push_back(*row_data->video_info);
        }
    }
    if (reference_wanted && rows_.reference()) {
        wanted.insert(wanted.begin(), *rows_.reference());
    }
    bars_ahead_.detect(ffmpeg_->tools().ffmpeg.path, wanted, default_options_.scale_algorithm);
}

void MainWindow::on_rate_estimated(const RateEstimated& estimated) {
    const RowsModel::RateTaken taken = rows_.take_rate(estimated.estimate);
    if (taken.reference) {
        show_source_label();
    }
    if (run_ != nullptr) {
        run_->rate_sampled(estimated.estimate);  // Forward to the active run for saved results.
    }
    for (const std::size_t index : taken.rows) {
        if (!rows_[index]->options.resample_test) {  // Resolution tests keep "N/A" bitrate.
            set_row_bitrate(static_cast<int>(index), *rows_[index]->video_info);
        }
    }
}

void MainWindow::set_row_bitrate(int row, const VideoInfo& info) {
    videos_->show_bitrate(row, bitrate_string(info), bitrate_note(info));
}

void MainWindow::ask_new_frame_rates() {
    // Prompt once per added raw video with an unknown frame rate; loops in case
    // more videos finish probing while a dialog is open. Cancelling defers
    // remaining prompts until Calculate metrics (settle_frame_rates).
    if (asking_frame_rates_ || run_active_ || closing_) {
        return;
    }
    while (true) {
        const bool reference =
            rows_.reference() && rows_.reference()->frame_rate_unknown() && !reference_frame_rate_asked_;
        reference_frame_rate_asked_ = reference_frame_rate_asked_ || reference;
        std::vector<std::filesystem::path> videos;
        for (const std::shared_ptr<RowData>& row_data : rows_) {
            if (!row_data->options.resample_test && row_data->video_info &&
                row_data->video_info->frame_rate_unknown() && !row_data->frame_rate_asked) {
                row_data->frame_rate_asked = true;
                videos.push_back(row_data->path);
            }
        }
        if (!reference && videos.empty()) {
            refresh_length_note();  // Update length warnings with newly entered rates.
            return;
        }
        ask_frame_rates(reference, videos);
    }
}

void MainWindow::refresh_length_note(bool whole) {
    // Recompute the length/alignment summary notice beside Calculate metrics
    // and update each row's Media info warning/tooltip. When `whole` is true,
    // also clears any stale run-refusal note and starts content alignment checks.
    if (whole) {
        refused_note_.clear();  // Progress-only updates (whole == false) preserve an active refusal note.
        refused_note_tip_.clear();
        start_alignment_checks();
    }
    const QString length = rows_.reference() ? length_string(*rows_.reference()) : QString();
    QStringList lines;
    std::optional<std::pair<QString, double>> only;  // Single mismatched video, if only one.
    QString only_aligned;                            // Single alignment line, if only one.
    bool any_length = false;                         // True if any length mismatch lacks content alignment.
    // Counts for videos undergoing or finished with content alignment.
    int checking = 0;
    int checked_percent = 100;
    int good = 0;
    int warned = 0;
    for (int row = 0; row < static_cast<int>(rows_.size()); ++row) {
        if (whole) {
            mark_row_length(row);
        }
        const RowData& row_data = *rows_[static_cast<std::size_t>(row)];
        if (const AlignmentNote aligned = alignment_note(row_data); !aligned.text.isEmpty()) {
            lines.append(aligned.text);
            only_aligned = lines.size() == 1 ? aligned.text : QString();
            only.reset();
            checking += aligned.kind == AlignmentNote::Kind::checking ? 1 : 0;
            good += aligned.kind == AlignmentNote::Kind::good ? 1 : 0;
            warned += aligned.kind == AlignmentNote::Kind::warning ? 1 : 0;
            if (aligned.kind == AlignmentNote::Kind::checking) {
                checked_percent = std::min(checked_percent, row_data.alignment->percent);
            }
            continue;
        }
        const std::optional<double> apart = length_mismatch(row_data);
        if (!apart) {
            continue;
        }
        any_length = true;
        const QString name = name_of(row_data.path);
        const std::vector<app::NamedValue> values = {{"name", name},
                                                     {"video_length", length_string(*row_data.video_info)},
                                                     {"difference", length_difference_string(std::abs(*apart))}};
        lines.append(*apart < 0 ? app::tr("{name}: {video_length}, {difference} shorter", values)
                                : app::tr("{name}: {video_length}, {difference} longer", values));
        only = lines.size() == 1 ? std::optional(std::pair(name, *apart)) : std::nullopt;
        only_aligned.clear();
    }
    // Show plain styling only when every noted video aligned cleanly.
    length_note_plain_ = !any_length && warned == 0 && checking == 0 && good > 0;
    if (lines.isEmpty()) {
        length_note_.clear();
        length_note_tip_.clear();
    } else if (!only_aligned.isEmpty()) {
        length_note_ = only_aligned;
        length_note_tip_ = only_aligned;
    } else if (!any_length && warned == 0) {
        // Multiple aligned (or aligning) videos: show aggregate progress or success.
        length_note_ = checking > 0
                           ? ntr("Checking how {count} test video lines up with the reference ({percent}%).",
                                 "Checking how {count} test videos line up with the reference ({percent}%).",
                                 checking, {{"percent", checked_percent}})
                           : ntr("{count} test video lines up with the reference: its common length is scored.",
                                 "{count} test videos line up with the reference: each one's common length is "
                                 "scored.",
                                 good);
        length_note_tip_ = lines.join("\n");
    } else {
        if (only) {
            const QString difference = length_difference_string(std::abs(only->second));
            const std::vector<app::NamedValue> values = {
                {"name", only->first}, {"difference", difference}, {"length", length}};
            length_note_ = only->second < 0
                               ? app::tr("{name} is {difference} shorter than the reference ({length}).", values)
                               : app::tr("{name} is {difference} longer than the reference ({length}).", values);
        } else {
            length_note_ = app::tr("Test videos are not the reference's length ({length}): each is marked in Media "
                                   "info.",
                                   {{"length", length}});
        }
        // Add guidance on comparing mismatched lengths when any row isn't content-aligned.
        length_note_tip_ = lines.join("\n");
        if (any_length) {
            length_note_tip_ += app::tr("\n\nCalculating metrics needs a range within both videos (Range, under Video "
                                        "preparation). Video Compare shows the part they share.");
        }
    }
    show_footer_note();
}

std::optional<double> MainWindow::length_mismatch(const RowData& row_data) const {
    // Returns duration delta (seconds) if the row has an unresolved length
    // mismatch; ignores scored rows, ranged/lead rows, and companion rows.
    if (!rows_.reference() || rows_.reference()->frame_rate_unknown() || rows_.reference()->duration <= 0 || row_data.media_path ||
        !row_data.video_info || row_data.video_info->frame_rate_unknown() || row_data.completed_run ||
        row_data.options.range_end > 0 || row_data.options.leads.any() || row_data.options.source_lead_near > 0 ||
        row_data.options.test_lead_near > 0) {
        // Rows with an explicit lead score their common post-lead frames; timed leads use alignment_note.
        return std::nullopt;
    }
    const VideoInfo& info = *row_data.video_info;
    if (info.duration <= 0 || durations_match(*rows_.reference(), info)) {
        return std::nullopt;
    }
    return info.length_seconds() - rows_.reference()->length_seconds();  // Same basis as durations_match.
}

void MainWindow::mark_row_length(int row) {
    const std::optional<QString> shown = videos_->text(row, col_info);
    const RowData& row_data = *rows_[static_cast<std::size_t>(row)];
    if (!shown || !row_data.video_info) {
        return;  // Unprobed or failed rows already show their state (set_row_info).
    }
    QStringList tip;
    if (const QString grain = film_grain_note(*row_data.video_info); !grain.isEmpty()) {
        tip.append(grain);
    }
    const QString length = length_string(*row_data.video_info);
    if (row_data.options.resample_test && !length.isEmpty()) {
        tip.append(length);  // Resolution test cells show target sizes instead of duration.
    }
    // Prepend content alignment status and append its short mark to the cell text.
    const QString aligned = alignment_line(row_data);
    const QString mark = alignment_mark(row_data);
    const QString text = media_info_string(*row_data.video_info) +
                         (length.isEmpty() ? QString() : "  (" + length + ")") +
                         (mark.isEmpty() ? QString() : QString::fromUtf8("  \xC2\xB7  ") + mark);
    InfoLook look;
    if (!row_data.options.resample_test && *shown != text) {  // Keep target sizes for resolution tests.
        look.text = text;
    }
    const std::optional<double> apart = aligned.isEmpty() ? length_mismatch(row_data) : std::nullopt;
    const bool lined_up = row_data.alignment && row_data.alignment->found && row_data.alignment->found->common;
    if (!aligned.isEmpty()) {
        tip.prepend(aligned);
    }
    if (apart) {
        const std::vector<app::NamedValue> values = {{"video_length", length_string(*row_data.video_info)},
                                                     {"difference", length_difference_string(std::abs(*apart))},
                                                     {"length", length_string(*rows_.reference())}};
        tip.prepend(*apart < 0
                        ? app::tr("Lasts {video_length}: {difference} shorter than the reference ({length}).", values)
                        : app::tr("Lasts {video_length}: {difference} longer than the reference ({length}).", values));
    }
    look.tooltip = tip.join("\n\n");
    look.warns = apart || (!aligned.isEmpty() && !lined_up);
    videos_->show_info(row, look);
}

void MainWindow::show_footer_note() {
    // Update the run notice beside Calculate metrics and the footer note beside Start over.
    if (run_notice_ != nullptr) {
        // Run-refusal messages take priority over length/alignment notes.
        const bool refused = !refused_note_.isEmpty();
        run_notice_->set_text(refused ? refused_note_ : length_note_, refused ? refused_note_tip_ : length_note_tip_,
                              refused || !length_note_plain_);
    }
    if (footer_note_ == nullptr) {
        return;  // Footer not constructed yet.
    }
    if (click_twice_->armed() != nullptr) {
        ClickTwice::style_as_armed(footer_note_, true);
        footer_note_->setText(click_twice_->line());
        footer_note_->setToolTip(QString());
        return;
    }
    ClickTwice::style_as_armed(footer_note_, false);  // Muted hint styling.
    footer_note_->setText(removed_note_);
    footer_note_->setToolTip(removed_note_tip_);
}

bool MainWindow::settle_frame_rates(const std::vector<int>& checked) {
    std::vector<std::filesystem::path> videos;
    for (const int row : checked) {
        const RowData& row_data = *rows_[static_cast<std::size_t>(row)];
        // Resolution tests use the reference's frame rate.
        if (!row_data.options.resample_test && row_data.video_info && row_data.video_info->frame_rate_unknown()) {
            videos.push_back(row_data.path);
        }
    }
    return ask_frame_rates(rows_.reference()->frame_rate_unknown(), videos);
}

bool MainWindow::ask_frame_rates(bool reference, const std::vector<std::filesystem::path>& videos) {
    // Prompt sequentially for unknown frame rates; re-look up rows by path
    // afterward because background probes can complete during modal dialogs.
    const QScopedValueRollback asking(asking_frame_rates_, true);
    if (reference) {
        const std::filesystem::path path = rows_.reference()->path;
        const std::optional<FrameRateAnswer> answer = dialogs_.ask_frame_rate(
            app::tr("{name} (the reference)", {{"name", name_of(path)}}), 0, 0);
        if (!answer) {
            return false;
        }
        enter_reference_frame_rate(path, answer->fps);
    }
    for (std::size_t video = 0; video < videos.size(); ++video) {
        const double reference_fps =
            rows_.reference() && !rows_.reference()->frame_rate_unknown() ? rows_.reference()->fps : 0;
        const std::optional<FrameRateAnswer> answer = dialogs_.ask_frame_rate(
            name_of(videos[video]), reference_fps, static_cast<int>(videos.size() - video - 1));
        if (!answer) {
            return false;
        }
        const std::size_t end = answer->for_the_others ? videos.size() : video + 1;
        for (std::size_t each = video; each < end; ++each) {
            enter_frame_rate(videos[each], answer->fps);
        }
        video = end - 1;
    }
    return true;
}

void MainWindow::enter_frame_rate(const std::filesystem::path& path, double fps) {
    // Apply the entered frame rate to every row decoding the same file
    // (including scale-direction companions and film-grain twins).
    const std::optional<int> asked = row_index_of_path(path);
    if (!asked) {
        return;  // Row was removed while the dialog was open.
    }
    const std::filesystem::path file = rows_[static_cast<std::size_t>(*asked)]->identity_path();
    std::vector<std::filesystem::path> timed;
    for (int row = 0; row < static_cast<int>(rows_.size()); ++row) {
        RowData& row_data = *rows_[static_cast<std::size_t>(row)];
        if (row_data.options.resample_test || !same_path(row_data.identity_path(), file) || !row_data.video_info ||
            !row_data.video_info->frame_rate_unknown()) {
            continue;
        }
        VideoInfo info = *row_data.video_info;
        info.set_frame_rate(fps);
        set_row_info(row, info, QString());
        if (row_data.analysis_status == RowState::failed) {  // Clear prior missing-rate failure.
            row_data.analysis_status.reset();
            row_data.status_detail.clear();
            refresh_row_state(row);
        }
        set_row_metrics(row);
        timed.push_back(row_data.path);
    }
    result_tabs_->sync_frame_compare();  // Update Video Compare's video metadata.
    // Raw streams key their cache entries by frame rate; look up saved scores now.
    start_cache_lookup(timed);
}

void MainWindow::enter_reference_frame_rate(const std::filesystem::path& path, double fps) {
    if (!rows_.reference() || !same_path(rows_.reference()->path, path) || !rows_.reference()->frame_rate_unknown()) {
        return;  // Reference changed while the dialog was open.
    }
    rows_.set_reference_frame_rate(fps);
    for (std::size_t row = 0; row < rows_.size(); ++row) {
        RowData& row_data = *rows_[row];
        if (row_data.options.resample_test && row_data.video_info) {  // Resolution tests mirror the reference.
            row_data.video_info = *rows_.reference();
            set_resample_row_info(static_cast<int>(row), *row_data.options.resample_test);
        }
    }
    show_source_label();
    result_tabs_->sync_frame_compare();  // Update Video Compare's reference metadata.
}

void MainWindow::on_rows_dragged(const QList<int>& rows, int target) {
    // Move dragged rows before `target`, preserving their relative order.
    if (run_active_ || rows.isEmpty()) {
        return;
    }
    videos_->move_rows(rows, target);
}

void MainWindow::on_header_clicked(int column) {
    // Sort rows by the clicked column (clicking again reverses the order).
    if (run_active_ || rows_.empty()) {
        return;
    }
    videos_->sort_by(column);
}

std::optional<int> MainWindow::row_index_of_path(const std::filesystem::path& path) const {
    for (int row = 0; row < static_cast<int>(rows_.size()); ++row) {
        if (same_path(rows_[static_cast<std::size_t>(row)]->path, path)) {
            return row;
        }
    }
    return std::nullopt;
}

void MainWindow::on_remove_distorted() {
    const std::set<int> selected = videos_->selected_rows();
    remove_distorted_rows({selected.begin(), selected.end()});
}

void MainWindow::remove_distorted_rows(std::set<int, std::greater<>> rows) {
    // Remove `rows` along with any dependent CVVDP display companion rows
    // (film-grain twins are independent comparisons and stay).
    waits_->drop();
    const std::set<int, std::greater<>> selected = rows;
    for (int row = 0; row < static_cast<int>(rows_.size()); ++row) {
        const std::optional<std::filesystem::path>& parent = rows_[static_cast<std::size_t>(row)]->cvvdp_display_of;
        if (parent && std::any_of(selected.begin(), selected.end(), [&](int removed) {
                return same_path(rows_[static_cast<std::size_t>(removed)]->path, *parent);
            })) {
            rows.insert(row);
        }
    }
    // Remove corresponding lines from Metric Graphs since their rows are gone.
    std::vector<std::string> lines;
    for (const int row : rows) {
        if (const std::shared_ptr<CompletedRun>& run = rows_[static_cast<std::size_t>(row)]->completed_run) {
            lines.push_back(run->graph_identity);
        }
    }
    graph_panel_->remove_by_identities(lines);
    videos_->remove_rows(rows);
}

void MainWindow::bitrate_viewer_follows_videos(bool everything) {
    std::vector<std::filesystem::path> listed;
    if (rows_.reference()) {
        listed.push_back(rows_.reference()->path);
    }
    for (const std::shared_ptr<RowData>& row_data : rows_) {
        listed.push_back(row_data->path);
        if (row_data->completed_run) {  // Include files from completed runs (even against an earlier reference).
            listed.push_back(row_data->completed_run->result.source);
            listed.push_back(row_data->completed_run->result.distorted);
        }
    }
    bitrate_panel_->follow_videos(listed, everything);
}

void MainWindow::on_remove_all_distorted() {
    if (rows_.empty()) {
        return;
    }
    // Single-click clear: saved scores stay in cache so re-adding videos restores them.
    remove_all_rows();
}

void MainWindow::on_start_over() {
    if (rows_.empty() && !rows_.reference() && !reading_reference()) {
        return;
    }
    const QString line =
        rows_.empty() ? app::tr("Click Start over again to clear the reference.")
                      : ntr("Click Start over again to clear the reference and remove {count} video. Saved results "
                            "are kept.",
                            "Click Start over again to clear the reference and remove all {count} videos. Saved "
                            "results are kept.",
                            static_cast<long long>(rows_.size()));
    if (!click_twice_->click(start_over_button_, line)) {
        return;
    }
    remove_all_rows();
    set_reference(std::nullopt, ReferenceFrom::start_over);
    bitrate_viewer_follows_videos(true);  // Also clear manually added files in Bitrate Viewer.
}

void MainWindow::remove_all_rows() {
    waits_->drop();
    std::vector<std::string> lines;
    for (const std::shared_ptr<RowData>& row_data : rows_) {
        if (row_data->completed_run) {
            lines.push_back(row_data->completed_run->graph_identity);
        }
    }
    graph_panel_->remove_by_identities(lines);
    opening_list_.reset();  // Cancel any in-progress comparison-list import.
    videos_->clear();
}

void MainWindow::on_highlight_toggled(bool on) {
    settings_.highlight_best_worst = on;
    settings_changed();
    videos_->apply_best_worst();
}

}  // namespace vml::app
