// MainWindow run lifecycle: launching ComparisonRun for checked rows, tracking
// progress and per-video status lines, and applying arriving results to the UI.
#include <QDateTime>
#include <QFileInfo>
#include <QLineEdit>
#include <QPushButton>
#include <QSignalBlocker>
#include <QtConcurrent/QtConcurrentRun>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <set>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>

#include "bitrate_panel.h"
#include "ffmpeg_presence.h"
#include "file_writes.h"
#include "click_twice.h"
#include "graph_panel.h"
#include "i18n.h"
#include "main_window.h"
#include "result_tabs.h"
#include "run_notifications.h"
#include "run_status.h"
#include "run_waits.h"
#include "window_exports.h"
#include "metric_order.h"
#include "vml/notifications.h"
#include "options_panel.h"
#include "settings_panel.h"
#include "stream_records.h"
#include "window_helpers.h"
#include "vml/bd_rate_report.h"
#include "vml/app_log.h"
#include "vml/append.h"
#include "vml/ffmpeg_run.h"
#include "vml/film_grain_scoring.h"
#include "vml/gpu_share.h"
#include "vml/metric_cache.h"
#include "vml/metrics.h"
#include "vml/pair_job.h"
#include "vml/direct_metrics.h"
#include "vml/time_format.h"

// Window text uses app::tr(), as in main_window.cpp.
namespace vml::app {

namespace {

const app_log::Logger logger("vml.main_window");

std::function<bool(bool)>& keep_awake() {
    static std::function<bool(bool)> keep = [](bool awake) { return platform::keep_system_awake(awake); };
    return keep;
}

bool contains(const std::vector<std::string>& keys, const std::string& key) {
    return std::find(keys.begin(), keys.end(), key) != keys.end();
}

}  // namespace

void set_keep_awake(std::function<bool(bool awake)> keep) { keep_awake() = std::move(keep); }

// Initialize run-book state and lock the UI for a new run.
void MainWindow::begin_run(const std::vector<int>& checked, std::vector<std::shared_ptr<RowData>> job_rows,
                           long long already_scored) {
    active_run_.start(std::move(job_rows), rows_at(checked), static_cast<int>(already_scored), clock_(),
                    utc_text(std::chrono::system_clock::now()));
    auto_export_waiting_.clear();
    for (const WindowRun::Job& job : active_run_.jobs()) {
        set_row_status(*rows_.index_of(job.row.get()), RowState::queued);
    }
    run_summary_.clear();
    status_->begin();
    set_run_ui_active(true);
    status_->update();  // Show initial counts (including skipped) before any job starts.
    reset_pause_button();
}

// Launch `jobs` on a background ComparisonRun; events are marshalled back to
// the UI thread via QueuedConnection, ending with on_run_ended after saves flush.
void MainWindow::start_run(std::vector<VmafJob> jobs) {
    // Consume any one-shot developer fake-run override (main_window_dev.cpp).
    const FakeRun fake = std::exchange(fake_run_, FakeRun::none);
    dev_fake_run_active_ = fake != FakeRun::none;
    RunRequest request;
    for (std::size_t job = 0; job < jobs.size(); ++job) {
        active_run_.set_save(job, save_target_of(*active_run_.jobs()[job].row));
        request.jobs.push_back({std::move(jobs[job]), active_run_.jobs()[job].save});
    }
    for (const WindowRun::SavedRow& saved : active_run_.saved_rows()) {
        // Copy the result because the UI thread may update row metadata in place.
        request.saved.push_back({std::make_shared<const ComparisonResult>(saved.counted->result),
                                 resave_target_of(*saved.row, *saved.counted)});
    }
    request.more_gpu_metrics_at_once = settings_.more_gpu_metrics_at_once;
    // Always read container frame counts; full-file packet scans are opt-in.
    request.read_whole_files = settings_.check_frame_counts;
    // Share cached packet bitrates with the Bitrate Viewer for ranged-score bitrates.
    request.saved_bitrate_folder = settings_.use_cache ? cache_folder() : std::filesystem::path();
    request.read_saved_bitrate = settings_.use_cache;
    request.fake = fake;
    run_ = std::make_unique<ComparisonRun>(
        session_, settings_, std::move(request),
        [this](RunEvent event) {
            QMetaObject::invokeMethod(
                this, [this, event = std::move(event)] { on_run_event(event); }, Qt::QueuedConnection);
        },
        [this] { QMetaObject::invokeMethod(this, [this] { on_run_ended(); }, Qt::QueuedConnection); });
}

std::optional<SaveTarget> MainWindow::save_target_of(const RowData& row_data) const {
    // Snapshot the reference, real media path, and settings at run start so
    // saves aren't affected if the UI changes later. Include computed plane
    // metrics so enabling their columns later doesn't require re-running.
    const VideoInfo& distorted = row_data.options.resample_test ? *rows_.reference() : *row_data.video_info;
    if (rows_.reference()->is_raw_stream() || distorted.format_name == "rawvideo") {
        // Raw streams lack container identity (FPS/dimensions/format), so skip caching.
        return std::nullopt;
    }
    AnalysisRequest request = analysis_request_of(row_data, with_planes(metrics_.requested_metrics(row_data)));
    return SaveTarget{cache_folder(), row_data.identity_path(), std::move(request.recipe),
                      platform::path_text(row_data.path.stem()), std::move(request.metrics)};
}

std::optional<SaveTarget> MainWindow::resave_target_of(const RowData& row_data, const CompletedRun& run) const {
    // Only re-save metrics that came from this cache entry (exclude any kept
    // in-memory scores computed under a different request).
    std::optional<SaveTarget> target = save_target_of(row_data);
    if (target) {
        std::erase_if(target->metrics,
                      [&run](const MetricRequestSpec& spec) { return !contains(run.saved_keys, spec.key); });
    }
    return target;
}

// Launch a lightweight count-only run when all checked rows are already scored
// (locks Saved Results and allows Cancel, but leaves Pause disabled and skips notifications).
void MainWindow::start_count_run(const std::vector<int>& checked) {
    active_run_.start_count(rows_at(checked));
    status_->begin_count(status_to_restore());
    set_run_ui_active(true);
    pause_button_->setEnabled(false);
    start_run({});
}

void MainWindow::on_run_event(const RunEvent& event) {
    using namespace run_events;
    std::visit(
        [this]<typename Event>(const Event& told) {
            if constexpr (std::is_same_v<Event, JobStarted>) {
                on_job_started(static_cast<int>(told.job));
            } else if constexpr (std::is_same_v<Event, VideoChanged>) {
                on_video_changed(static_cast<int>(told.job), told.state);
            } else if constexpr (std::is_same_v<Event, JobScores>) {
                on_job_scores(told);
            } else if constexpr (std::is_same_v<Event, ScoresWithdrawn>) {
                on_scores_withdrawn(told);
            } else if constexpr (std::is_same_v<Event, JobFailed>) {
                on_job_failed(static_cast<int>(told.job), QString::fromStdString(told.message),
                              QString::fromStdString(told.stderr_tail));
            } else if constexpr (std::is_same_v<Event, JobFacts>) {
                active_run_.set_facts(told.job, told.facts);  // Delivered right before JobScores.
            } else if constexpr (std::is_same_v<Event, ScoresSaved>) {
                on_scores_saved(told.job, told.folder);
            } else if constexpr (std::is_same_v<Event, SaveFailed>) {
                const QString what = QString(told.deleting ? "delete the wrong scores of %1" : "cache %1")
                                         .arg(QString::fromStdString(active_run_.jobs()[told.job].save->label));
                notify_failed(app::tr("Could not {description}: {error}",
                                      {{"description", what}, {"error", QString::fromStdString(told.error)}}),
                              {}, note_from::run);
            } else if constexpr (std::is_same_v<Event, RunCancelled>) {
                active_run_.note_cancelled();
            } else if constexpr (std::is_same_v<Event, CountingSaved>) {
                status_->counting_saved(told.count);
            } else if constexpr (std::is_same_v<Event, SavedCounted>) {
                on_saved_counted(told);
            } else {
                static_assert(std::is_same_v<Event, JobTimedOut>);  // GUI runs never set --video-timeout.
            }
        },
        event);
}

void MainWindow::on_job_scores(const run_events::JobScores& scores) {
    const auto index = static_cast<int>(scores.job);
    if (active_run_.over(index)) return;
    switch (scores.kind) {
    case run_events::JobScores::Kind::so_far:
        on_result_updated(index, *scores.result);
        break;
    case run_events::JobScores::Kind::finished:
        on_job_finished(index, *scores.result);
        break;
    case run_events::JobScores::Kind::partly_failed:
        on_job_partially_failed(index, *scores.result, QString::fromStdString(scores.message),
                                QString::fromStdString(scores.stderr_tail), scores.failures);
        break;
    }
}

// Drop partial scores that were invalidated during a run (if the row still shows them).
void MainWindow::on_scores_withdrawn(const run_events::ScoresWithdrawn& withdrawn) {
    const RowData& row_data = *active_run_.jobs()[withdrawn.job].row;
    const std::optional<int> row = rows_.index_of(&row_data);
    if (row && row_data.completed_run && row_data.completed_run->partial) {
        ScoreChanges changes;
        drop_metric_results(*row, withdrawn.metrics, changes);
        show_score_changes(changes);
        set_row_status(*row, RowState::calculating);
    }
}

// Apply background frame-count and scored-bitrate results to a saved row if unchanged.
void MainWindow::on_saved_counted(const run_events::SavedCounted& counted) {
    const WindowRun::SavedRow& saved = active_run_.saved_rows()[counted.saved];
    const std::optional<int> row = rows_.index_of(saved.row.get());
    if (!row || saved.row->completed_run != saved.counted) {
        return;
    }
    // Copy before mutating because the graph and run book share the previous CompletedRun.
    auto run = std::make_shared<CompletedRun>(*saved.counted);
    if (counted.counts) {
        run->result.frames_short = counted.counts;
    }
    if (counted.scored_bit_rate) {
        run->result.scored_bit_rate = counted.scored_bit_rate;
    }
    saved.row->completed_run = run;
    set_row_metrics(*row);
    graph_panel_->add_run(graph_run_of(run));
    result_tabs_->sync_frame_compare_soon();
}

void MainWindow::on_scores_saved(std::size_t job, const std::filesystem::path& folder) {
    // Lock the saved folder in Saved Results for the remainder of the run.
    saved_results_panel_->add_run_folders({folder}, false);
    // Record the test stream signature asynchronously so remuxes can reuse scores.
    if (settings_.recognise_test_remuxes) {
        const SaveTarget& save = *active_run_.jobs()[job].save;
        stream_records_->add(save.folder, save.test);
    }
}

void MainWindow::set_run_ui_active(bool active) {
    // Lock or unlock UI inputs that could alter the meaning of a live run.
    run_active_ = active;
    if (active) {
        if (click_twice_ != nullptr) {
            click_twice_->disarm();  // Start over is disabled during a run.
        }
        start_alignment_checks();  // Pause other rows' alignment checks until the run ends.
    } else {
        status_->show_badge();  // Show run completion badge.
        refresh_length_note();  // Clear length warnings for newly scored rows.
    }
    // Lock deletion in Saved Results for all video pairs read or written by this run.
    std::vector<const RowData*> saving;
    for (const WindowRun::Job& job : active_run_.jobs()) {
        saving.push_back(job.row.get());
    }
    for (const WindowRun::SavedRow& saved : active_run_.saved_rows()) {
        saving.push_back(saved.row.get());
    }
    std::vector<std::pair<std::filesystem::path, std::filesystem::path>> run_pairs;
    if (active && rows_.reference()) {
        for (const RowData* row : saving) {
            run_pairs.emplace_back(rows_.reference()->path, row->path);
            if (row->media_path) {
                run_pairs.emplace_back(rows_.reference()->path, *row->media_path);
            }
        }
    }
    saved_results_panel_->set_run_active(active, run_pairs);
    graph_panel_->set_run_active(active);  // Update empty-graph hint while running.
    if (active && rows_.reference()) {
        // Resolve the run's cache folders asynchronously on the writes queue
        // (content hashing may match renamed/moved files) and lock them in
        // Saved Results until the run ends.
        std::vector<std::tuple<std::filesystem::path, std::filesystem::path, ComparisonRecipe>> wanted;
        for (const RowData* row : saving) {
            wanted.emplace_back(rows_.reference()->path, row->identity_path(), analysis_request_of(*row).recipe);
        }
        file_writes_->submit(QStringLiteral("find the run's saved scores"),
                             [this, run = ++run_number_, base = cache_folder(), wanted = std::move(wanted)] {
                                 std::vector<std::filesystem::path> folders;
                                 try {
                                     for (const auto& [source, distorted, recipe] : wanted) {
                                         folders.push_back(recipe_directory(base, source, distorted, recipe));
                                     }
                                 } catch (const std::exception&) {
                                     return;
                                 }
                                 add_run_folders(run, std::move(folders), true);
                             });
    }
    // Give the active run exclusive disk access by pausing background stream recording/checks.
    if (active) {
        stream_records_->pause();
        cancel_stream_check();
        end_stream_check_status();
        end_stream_record_status();
    } else {
        stream_records_->resume();
    }
    // Prevent system sleep while a run is active; release when it ends.
    if (keep_awake()(active)) {
        logger.info(std::string("Keep-awake request ") + (active ? "held for the run" : "released"));
    }
    // Keep the table interactive for scrolling/reading; metric edits are
    // rejected in on_metric_ticked and row checks are snapshotted at run start.
    for (QWidget* widget : file_action_widgets_) {
        widget->setEnabled(!active);
    }
    videos_->repaint_marks();  // Redraw row remove buttons in locked state.
    // Disable drag/drop, reordering, sorting, and reference path edits during the run.
    videos_->set_locked(active);
    source_edit_->setReadOnly(active);
    options_panel_->setEnabled(!active && !panel_target_rows_.empty());
    // Keep Settings open, locking only controls that affect the active run.
    if (settings_panel_ != nullptr) {
        settings_panel_->set_run_active(active);
    }
    run_button_->setEnabled(!active);
    pause_button_->setEnabled(active);
    cancel_button_->setEnabled(active);
    if (!active) {
        add_listed_variants();  // Resume any comparison-list import deferred during the run.
    }
}

void MainWindow::on_cancel_clicked() {
    if (waits_->waiting_for_reads()) {
        stop_alignments(videos_->checked_rows());  // Pause alignments until the next run click.
        waits_->stop_waiting_for_reads();          // No run has started yet.
        return;
    }
    if (waits_->cancel()) {
        return;  // Cancelled while waiting on GPU checks or cache lookups.
    }
    if (run_ == nullptr) {
        return;
    }
    active_run_.request_cancel();  // Freeze progress display before cancelling.
    run_->cancel();
    pause_button_->setEnabled(false);  // Disable Pause while cancelling.
    if (!closing_) {
        status_->hold(app::tr("Canceling\xE2\x80\xA6"));
    }
    status_->canceling();
}

void MainWindow::on_pause_toggled(bool paused) {
    if (run_ == nullptr) {
        return;
    }
    if (paused) {
        run_->pause();
        pause_button_->setText(app::tr("Resume"));
        active_run_.pause(clock_());
    } else {
        run_->resume();
        pause_button_->setText(app::tr("Pause"));
        active_run_.resume(clock_());
    }
    status_->paused(paused);
}

void MainWindow::reset_pause_button() {
    // Reset Pause toggle without emitting a resume signal (e.g. if cancelled while paused).
    const QSignalBlocker quiet(pause_button_);
    pause_button_->setChecked(false);
    pause_button_->setText(app::tr("Pause"));
}

void MainWindow::on_job_started(int index) {
    if (!active_run_.job_started(index)) return;
    // Mark the row as calculating and allocate its live progress line.
    if (const std::optional<int> row = rows_.index_of(active_run_.job_row(index).get())) {
        set_row_status(*row, RowState::calculating);
    }
    status_->job_started(index);
}

void MainWindow::mark_job_over(int index, bool cut) {
    // Remove the finished job from live progress tracking and release its line.
    active_run_.mark_finished(index, cut);
    status_->job_over(index);
}

RunTicks MainWindow::run_ticks() const {
    // Snapshot checked rows by pointer + path so a new row reusing the same
    // address isn't confused with a removed one.
    RunTicks ticks;
    for (const int row : videos_->checked_rows()) {
        if (row >= static_cast<int>(rows_.size())) {
            continue;  // Skip rows still under construction.
        }
        const RowData& row_data = *rows_[static_cast<std::size_t>(row)];
        ticks.emplace_back(
            std::to_string(reinterpret_cast<std::uintptr_t>(&row_data)) + "|" + row_data.path.generic_string(),
            metrics_.requested_metrics(row_data));
    }
    return ticks;
}

void MainWindow::on_video_changed(int index, VideoState state) {
    if (active_run_.set_state(index, std::move(state), clock_())) status_->video_changed(index);
}

void MainWindow::on_result_updated(int index, const ComparisonResult& result) {
    // Show partial results as soon as individual metric tasks finish so users
    // don't wait for slow metrics and progress survives crashes/closes.
    on_job_finished(index, result, false);
}

std::optional<int> MainWindow::on_job_finished(int index, const ComparisonResult& result, bool final,
                                               const MetricFailures& failures) {
    // Apply a final or partial (`final == false`) job result to its table row
    // and graph. Returns the row index, or nullopt if the row was removed or its
    // reference/settings changed since the job started.
    const auto job = static_cast<std::size_t>(index);
    const WindowRun::Job& started = active_run_.jobs()[job];
    RowData& row_data = *started.row;
    if (final) {
        // Partial results from a cancelled job count as cancelled; partial
        // failures count as partly failed, matching CLI reporting.
        mark_job_over(index, failures.empty() && active_run_.was_cancelled(index));
        row_data.metric_failures.clear();
    }
    const std::optional<int> row = rows_.index_of(&row_data);
    if (!row) {
        return std::nullopt;  // Row was removed during the run.
    }
    std::optional<RowState> stale;
    if (!rows_.reference() || !same_path(rows_.reference()->path, result.source)) {
        stale = RowState::for_previous_source;
    } else if (started.options != row_data.options || !started.cvvdp.same_as(row_data.cvvdp) ||
               film_grain_route_identity(result.source_info) != film_grain_route_identity(*rows_.reference()) ||
               (row_data.video_info &&
                film_grain_route_identity(result.distorted_info) != film_grain_route_identity(*row_data.video_info))) {
        stale = RowState::for_previous_settings;
    }

    const auto run = stale ? nullptr : make_completed_run(row_data, result, final);
    if (final) {
        // The viewer follows finished files even when the scores no longer fit the row.
        // Accepted results already have the bitrates sampled during the run.
        const auto& scored = run ? run->result : result;
        std::vector<VideoInfo> files;
        files.reserve(scored.resample_target ? 1 : 2);
        files.push_back(scored.source_info);
        if (!scored.resample_target) files.push_back(scored.distorted_info);
        if (stale) {
            for (VideoInfo& info : files) rows_.take_current_rate(info);
        }
        bitrate_panel_->add_and_analyze(scored.source_info.path, std::move(files));
    }
    if (stale) {
        if (final) set_row_status(*row, *stale);
        return std::nullopt;
    }
    if (const auto& previous = row_data.completed_run; previous && !previous->partial) {
        graph_panel_->remove_by_identities({previous->graph_identity}, {row_data.path});
    }
    if (final) {
        run->facts = started.facts;  // Received just before JobScores.
        run->record = active_run_.record();
    }
    row_data.completed_run = run;
    if (final) {
        row_data.analysis_status.reset();  // Partial updates keep the row in progress.
        // Record metric failures before after-run export checks them.
        for (const auto& [key, why] : failures) {
            row_data.metric_failures[key] = QString::fromStdString(why);
        }
    }
    if (row_data.options.resample_test) {
        set_resample_row_info(*row, *row_data.options.resample_test);  // Update sizes with applied crop.
    } else if (row_data.video_info) {
        // A mid-stream format change can be discovered only during scoring.
        const auto& scored = run->result.distorted_info;
        row_data.video_info->scaled_to = scored.scaled_to;
        row_data.video_info->keeps_its_size = scored.keeps_its_size;
    } else {
        row_data.video_info = run->result.distorted_info;
        show_video_info(*row);
    }
    if (final) {
        row_data.status_detail = status_->with_backups(index, scores_detail(run->result));
    }
    set_row_metrics(*row);
    // Plot the completed or partial result immediately on Metric Graphs.
    graph_panel_->add_run(graph_run_of(run));
    result_tabs_->sync_frame_compare();
    if (tabs_->currentIndex() == tab_worst_frames) {
        result_tabs_->sync_worst_frames();  // Refresh immediately only if visible.
    }
    if (final) {
        export_when_whole(row_data);  // Trigger auto-export once bitrate/companions are ready.
    }
    return row;
}

// Queue cache folder locks onto the UI thread for `run` (dropped if the run ended).
void MainWindow::add_run_folders(int run, std::vector<std::filesystem::path> folders, bool all) {
    QMetaObject::invokeMethod(
        this,
        [this, run, folders = std::move(folders), all] {
            if (run == run_number_ && run_active_) {
                saved_results_panel_->add_run_folders(folders, all);
            }
        },
        Qt::QueuedConnection);
}

// Construct a CompletedRun for `result`, preserving unticked metrics from any
// previous run and keeping the same graph identity when updating a partial run.
std::shared_ptr<CompletedRun> MainWindow::make_completed_run(const RowData& row_data, const ComparisonResult& result,
                                                             bool final) {
    auto run = std::make_shared<CompletedRun>();
    run->result = result;
    rows_.take_current_rates(run->result);
    run->label = text_of(row_data.path.stem());
    run->partial = !final;
    if (const auto& previous = row_data.completed_run) {
        if (previous->partial) run->graph_identity = previous->graph_identity;
        run->result.metric_results.add_missing_from(previous->result.metric_results, metrics_.requested_metrics(row_data));
    }
    // Plane metrics are saved to disk, but only shown if their columns are visible.
    metrics_.drop_hidden_planes(run->result.metric_results);
    return run;
}

QString MainWindow::scores_detail(const ComparisonResult& result) const {
    QStringList labels;
    for (const MetricDefinition* metric : shown_metrics()) {
        if (result.has_metric(metric->key)) {
            labels.append(qt_text(metric->label));
        }
    }
    const auto frames = static_cast<long long>(result.metric_results.frame_axis().size());
    return ntr("{count} scored frame; metrics: ", "{count} scored frames; metrics: ", frames) + labels.join(", ");
}

void MainWindow::on_job_partially_failed(int index, const ComparisonResult& result, const QString& message,
                                         const QString& stderr_tail, const MetricFailures& failures) {
    // Display completed metrics as usual and mark failed metrics in their cells.
    active_run_.job_partly_failed();
    const std::optional<int> row = on_job_finished(index, result, true, failures);
    if (!row) {
        return;
    }
    set_row_status(*row, RowState::partly_failed,
                   status_->with_backups(index, stderr_tail.isEmpty() ? message : message + "\n\n" + stderr_tail));
    set_row_metrics(*row);
}

void MainWindow::settle_result(const RowData& row_data) {
    if (row_data.completed_run) {
        row_data.completed_run->partial = false;
    }
}

void MainWindow::on_job_failed(int index, const QString& message, const QString& stderr_tail) {
    if (active_run_.over(index)) return;
    active_run_.job_failed();  // Update failure count before mark_job_over refreshes status.
    settle_result(*active_run_.job_row(index));
    mark_job_over(index);
    if (active_run_.job_row(index)->cvvdp_display_of) {
        export_when_whole(*active_run_.job_row(index));  // Unblock parent auto-export if a display companion failed.
    }
    const std::optional<int> row = rows_.index_of(active_run_.job_row(index).get());
    if (!row) {
        return;  // Row was removed during the run.
    }
    rows_[static_cast<std::size_t>(*row)]->metric_failures.clear();  // Row-level failure supersedes per-metric failures.
    set_row_status(*row, RowState::failed,
                   status_->with_backups(index, stderr_tail.isEmpty() ? message : message + "\n\n" + stderr_tail));
    set_row_metrics(*row);
}

void MainWindow::export_when_whole(const RowData& row_data) {
    if (!settings_.after_run_export) {
        return;
    }
    // Resolve the owner row (either itself, or the parent of a CVVDP display row).
    std::shared_ptr<RowData> owner;
    for (const std::shared_ptr<RowData>& candidate : rows_) {
        if (row_data.cvvdp_display_of ? !candidate->cvvdp_display_of && candidate->path == *row_data.cvvdp_display_of
                                      : candidate.get() == &row_data) {
            owner = candidate;
            break;
        }
    }
    // Only export once the owner itself finished in this run.
    const std::optional<std::size_t> owner_job = active_run_.job_of(owner.get());
    if (!owner || !owner_job || !active_run_.over(static_cast<int>(*owner_job)) || !owner->completed_run ||
        owner->completed_run->partial || owner->completed_run->record != active_run_.record()) {
        return;
    }
    // Wait until all CVVDP display companion jobs for this owner have finished or failed.
    bool whole = true;
    for (std::size_t job = 0; job < active_run_.jobs().size(); ++job) {
        const RowData& job_row = *active_run_.jobs()[job].row;
        if (job_row.cvvdp_display_of && *job_row.cvvdp_display_of == owner->path && rows_.index_of(&job_row) &&
            !active_run_.over(static_cast<int>(job))) {
            whole = false;
        }
    }
    std::erase(auto_export_waiting_, owner);
    if (whole) {
        window_exports_->export_automatically(*owner);
    } else {
        auto_export_waiting_.push_back(owner);
    }
}

std::set<const RowData*> MainWindow::settle_rows() {
    std::set<const RowData*> not_started;  // Queued jobs never reached before cancellation.
    for (const WindowRun::Job& job : active_run_.jobs()) {
        const std::shared_ptr<RowData>& row_data = job.row;
        settle_result(*row_data);
        const std::optional<int> row = rows_.index_of(row_data.get());
        if (!row || (row_data->analysis_status != RowState::calculating &&
                     row_data->analysis_status != RowState::queued)) {
            continue;
        }
        // Mark only actively calculating rows as cancelled; unstarted rows revert to idle.
        if (active_run_.cancelled() && row_data->analysis_status == RowState::calculating) {
            row_data->analysis_status = RowState::cancelled;
        } else {
            if (active_run_.cancelled()) {
                not_started.insert(row_data.get());
            }
            row_data->analysis_status.reset();
        }
        set_row_metrics(*row);
    }
    return not_started;
}

void MainWindow::report_run_ended(const std::set<const RowData*>& not_started) {
    // Report run completion to the status line, log, Metric Graphs, deferred
    // auto-exports, and notifications.
    run_summary_ = status_->end_message();
    if (!closing_) show_status(run_summary_);
    {
        const InEnglish english;  // Always log status lines in English.
        logger.info("Run status: " + status_->end_message().toStdString());
    }
    // Plot all remaining checked rows (including already-scored ones).
    std::vector<std::shared_ptr<CompletedRun>> finished;
    for (const std::shared_ptr<RowData>& row_data : active_run_.checked()) {
        if (row_data->completed_run && rows_.index_of(row_data.get())) {
            finished.push_back(row_data->completed_run);
        }
    }
    if (!finished.empty()) {
        // Add to Metric Graphs without switching tabs away from the user's current view.
        result_tabs_->add_to_graph(finished);
    }
    // Flush any auto-exports whose display companions failed or were cancelled.
    for (const std::shared_ptr<RowData>& waiting : std::exchange(auto_export_waiting_, {})) {
        if (rows_.index_of(waiting.get())) {
            window_exports_->export_automatically(*waiting);
        }
    }
    notify_run_end(not_started);
}

void MainWindow::notify_run_end(const std::set<const RowData*>& not_started) {
    if (dev_fake_run_active_) {
        return;  // Suppress notifications for developer fake runs.
    }
    // Build and send the run-end notification summary.
    const RunOutcome outcome = run_outcome(active_run_.cancelled(), active_run_.failed() + active_run_.partly_failed() > 0);
    const double seconds = active_run_.elapsed(clock_()).value_or(0.0);
    // Missing service credentials are reported by plan_notification below.
    if (notification_skipped(settings_, outcome, seconds)) {
        return;
    }
    const NotifiedRun run = notified_run(
        active_run_, [this](const RowData* row_data) { return rows_.index_of(row_data).has_value(); },
        [this](const RowData& row_data) { return metrics_.row_state(row_data); }, not_started, outcome, seconds,
        QFileInfo(shown_source_path()).fileName().toStdString(), settings_.metric_order);
    const NotificationPlan plan =
        plan_notification(settings_, run, QDateTime::currentDateTimeUtc().toString(Qt::ISODate).toStdString());
    notifications_->send(plan);
}

void MainWindow::complete_run_record() {
    // Finalize run duration, pause intervals, and machine/FFmpeg metadata.
    const RunEnvironment* used = run_ != nullptr ? &run_->environment() : nullptr;
    active_run_.complete_record(clock_(), utc_text(std::chrono::system_clock::now()),
                              used != nullptr && !used->ffmpeg.empty()
                                  ? this_machine(used->ffmpeg, used->ffmpeg_version, used->ffmpeg_build)
                                  : current_machine());
}

MachineFacts MainWindow::current_machine() const {
    return this_machine(ffmpeg_->tools().ffmpeg.path,
                        ffmpeg_->tools().ffmpeg.path.empty() ? "unknown" : format_version(ffmpeg_->tools().ffmpeg.version),
                        ffmpeg_->tools().ffmpeg.build);
}

// Restore status after a count-only run and add remaining checked rows to the graph.
void MainWindow::report_count_ended() {
    status_->check_ticks_soon();
    restore_status(status_->status_before_count());
    if (active_run_.cancelled()) {
        return;
    }
    std::vector<int> rows;  // Skip rows removed during the run.
    for (const std::shared_ptr<RowData>& row_data : active_run_.checked()) {
        if (const std::optional<int> row = rows_.index_of(row_data.get())) {
            rows.push_back(*row);
        }
    }
    if (!rows.empty()) {
        show_already_scored(rows);
    }
}

void MainWindow::on_run_ended() {
    const bool only_counted = active_run_.counting_only();
    const std::set<const RowData*> not_started = settle_rows();
    if (only_counted) {
        active_run_.end_count();
        status_->end_count();
    } else {
        complete_run_record();  // Record the FFmpeg version used by this run.
        status_->end();
    }
    active_run_.clear_saved_rows();
    run_.reset();  // Worker thread already signalled end, so join returns immediately.
    set_run_ui_active(false);
    reset_pause_button();
    only_counted ? report_count_ended() : report_run_ended(not_started);
    if (defaults_changed_in_run_ && !closing_) {
        on_default_settings_changed();  // Apply Settings default changes deferred during the run.
    }
}

}  // namespace vml::app
