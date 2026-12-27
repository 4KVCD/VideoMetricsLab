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

// Formats rough duration estimates ("about 3 days", "about 5 hours", "about 40 minutes").
QString rough_duration(double seconds) {
    const auto [count, unit] = rough_time(seconds);
    if (unit == "day") {
        return ntr("about {count} day", "about {count} days", count);
    }
    if (unit == "hour") {
        return ntr("about {count} hour", "about {count} hours", count);
    }
    return ntr("about {count} minute", "about {count} minutes", count);
}

std::function<bool(bool)>& keep_awake() {
    static std::function<bool(bool)> keep = [](bool awake) { return platform::keep_system_awake(awake); };
    return keep;
}

bool contains(const std::vector<std::string>& keys, const std::string& key) {
    return std::find(keys.begin(), keys.end(), key) != keys.end();
}

// Returns true if `row_data` was answered by saved scores that still need
// frame counts or scored-range bitrate computed (e.g. saved by an older version
// or cancelled during counting).
bool frames_to_count(const RowData& row_data) {
    const CompletedRun* run = row_data.completed_run.get();
    if (run == nullptr || !run->from_saved_scores || run->saved_keys.empty() ||
        !(row_data.video_info || row_data.options.resample_test)) {
        return false;
    }
    // Also count if the scored range's bitrate is missing (e.g. saved before it was tracked).
    return (run->result.frames_short && run->result.frames_short->to_count()) ||
           (!run->result.scored_bit_rate && scored_test_frames(run->result).has_value());
}

}  // namespace

void set_keep_awake(std::function<bool(bool awake)> keep) { keep_awake() = std::move(keep); }

void MainWindow::on_run_clicked(bool asked) {
    // Ignore once a run is active or the window is closing (closing only cancels
    // the run active when close began; checked before committing typed paths).
    if (run_ != nullptr || closing_) {
        return;
    }
    if (asked) {
        logger.mark("Calculate requested");
    }
    // Commit any pending typed inputs (F5 keeps focus in place) before starting:
    // panel leads, Settings folders, and an edited reference path (only on
    // explicit user triggers, not auto-resumes after waiting).
    options_panel_->commit_typed_values();
    if (settings_panel_ != nullptr) {
        settings_panel_->commit_typed_folders();
    }
    if (asked && source_edit_->isModified() && !on_source_path_entered(true)) {
        return;  // Invalid reference path already reported; abort run start.
    }
    if (!refused_note_.isEmpty()) {  // Clear stale refusal note; confirm_skipping will re-set if needed.
        refused_note_.clear();
        refused_note_tip_.clear();
        show_footer_note();
    }
    // Hold row references across pre-run dialogs in case background probes
    // reorder rows (add_listed_variants).
    const RowsModel::Held ticked = rows_.hold(videos_->checked_rows());
    if (!ready_to_run(ticked)) {
        return;
    }
    const std::vector<int> checked = rows_.still_listed(ticked);
    // Skip rows that already have every requested metric; only count frames
    // when saved scores are missing frame counts or scored-range bitrate.
    std::vector<int> to_run;
    std::vector<std::shared_ptr<RowData>> to_count;
    long long already_scored = 0;
    for (const int row : checked) {
        const std::shared_ptr<RowData>& row_data = rows_[static_cast<std::size_t>(row)];
        if (!metrics_.has_requested_results(*row_data)) {
            to_run.push_back(row);
            continue;
        }
        ++already_scored;
        if (frames_to_count(*row_data)) {
            to_count.push_back(row_data);
        }
    }
    if (to_run.empty() && to_count.empty()) {
        show_already_scored(checked);
        return;
    }
    std::vector<std::shared_ptr<RowData>> job_rows;
    std::optional<std::vector<VmafJob>> jobs;
    if (!to_run.empty()) {
        jobs = plan_jobs(to_run, job_rows);
        if (!jobs || jobs->empty() || !confirm_long_cpu_metrics(job_rows)) {
            return;
        }
    }
    // Re-check after modal pre-run dialogs, during which the window could start
    // closing or another waited run could begin.
    if (run_ != nullptr || closing_) {
        return;
    }
    std::vector<WindowRun::SavedRow> saved;
    for (const std::shared_ptr<RowData>& row_data : to_count) {
        saved.push_back({row_data, row_data->completed_run});
    }
    run_book_.set_saved_rows(std::move(saved));
    if (!jobs) {
        start_count_run(rows_.still_listed(ticked));
        return;
    }
    begin_run(rows_.still_listed(ticked), std::move(job_rows), already_scored);
    start_run(std::move(*jobs));
}

// Checks preconditions before starting a run (FFmpeg, probes, reference,
// checked rows, chosen metrics, alignment, frame rates, film grain, saved-score
// lookups, and GPU probes). Waits for in-flight async work and auto-restarts
// when ready, or opens a callout explaining what is missing.
bool MainWindow::ready_to_run(const RowsModel::Held& ticked) {
    // Wait if an FFmpeg recheck is in flight so the run uses the newly found tools.
    if (ffmpeg_->checking()) {
        waits_->wait_for_ffmpeg_check();
        return false;
    }
    const std::vector<int> checked = rows_.still_listed(ticked);
    if (wait_for_reads(checked)) {
        return false;
    }
    if (!rows_.reference()) {
        call_for_reference(run_button_);
        return false;
    }
    if (checked.empty()) {
        call_for_checks();
        return false;
    }
    if (const auto unchosen = std::find_if(checked.begin(), checked.end(), [this](int row) {
            return metrics_.requested_metrics(*rows_[static_cast<std::size_t>(row)]).empty();
        });
        unchosen != checked.end()) {
        call_for_metrics(*unchosen);
        return false;
    }
    if (call_for_alignment(checked)) {
        return false;
    }
    // Prompt for frame rates and film grain immediately rather than after GPU probes finish.
    return settle_frame_rates(checked) && settle_film_grain(rows_.still_listed(ticked)) &&
           !waits_->wait_for_saved_scores(lookups_.looking_up()) && !wait_for_gpu_checks(rows_.still_listed(ticked));
}

bool MainWindow::being_read(const RowData& row_data) const {
    // Check active read batches directly: a row's display status can be cleared
    // (e.g. by a reference change) while its probe is still running.
    const QString path = text_of(row_data.path);
    return !row_data.video_info && read_batches_.pending(path);
}

int MainWindow::videos_awaited(const std::vector<int>& checked) const {
    int count = awaiting_reference() ? 1 : 0;
    for (const int row : checked) {
        const RowData& row_data = *rows_[static_cast<std::size_t>(row)];
        // Also wait for any active content-alignment check on mismatched-length videos.
        count += being_read(row_data) || being_aligned(row_data) ? 1 : 0;
    }
    return count;
}

bool MainWindow::wait_for_reads(const std::vector<int>& checked) {
    // Wait for in-flight probes or alignment checks and auto-restart via reads_progressed.
    restart_stopped_alignments(checked);  // Resume alignments cancelled during an earlier wait.
    const int awaited = videos_awaited(checked);
    if (awaited == 0) {
        return false;
    }
    waits_->wait_for_reads(awaited, checked_being_read());
    return true;
}

bool MainWindow::checked_being_read() const {
    // Prioritize probe status: a newly probed video may still need alignment next.
    const std::vector<int> checked = videos_->checked_rows();
    return awaiting_reference() || std::ranges::any_of(checked, [this](int row) {
               return being_read(*rows_[static_cast<std::size_t>(row)]);
           });
}

void MainWindow::reads_progressed() {
    // Update the wait counter after a probe finishes, and restart run checks once none remain.
    if (!waits_->waiting_for_reads()) {
        return;
    }
    if (const int awaited = videos_awaited(videos_->checked_rows()); awaited > 0) {
        waits_->show_awaited(awaited, checked_being_read());
        return;
    }
    waits_->stop_waiting_for_reads();
    on_run_clicked(false);
}

bool MainWindow::settle_film_grain(const std::vector<int>& checked) {
    std::vector<std::filesystem::path> changed = apply_film_grain_default();
    // When Settings is set to Ask, prompt for unchosen film grain on rows to be
    // calculated (and on the reference if needed). Already-scored rows are skipped.
    std::vector<int> to_calculate;
    for (const int row : checked) {
        if (!metrics_.has_requested_results(*rows_[static_cast<std::size_t>(row)])) {
            to_calculate.push_back(row);
        }
    }
    const auto unchosen = [](const VideoInfo& info) { return film_grain_choosable(info) && !info.with_film_grain; };
    const bool reference = !to_calculate.empty() && unchosen(*rows_.reference());
    QStringList names;
    if (reference) {
        names.append(app::tr("{name} (the reference)", {{"name", name_of(rows_.reference()->path)}}));
    }
    std::vector<int> rows;
    for (const int row : to_calculate) {
        const RowData& row_data = *rows_[static_cast<std::size_t>(row)];
        if (!row_data.options.resample_test && row_data.video_info && unchosen(*row_data.video_info)) {
            rows.push_back(row);
            names.append(name_of(row_data.path));
        }
    }
    if (!names.isEmpty()) {
        const RowsModel::Held asked = rows_.hold(rows);
        const std::optional<FilmGrainAnswer> answer = dialogs_.ask_film_grain(names);
        if (!answer) {
            return false;
        }
        const std::vector<std::filesystem::path> chosen =
            choose_film_grain(rows_.still_listed(asked), reference, answer->with);
        append(changed, chosen);
        if (answer->dont_ask_again) {
            // Apply the saved default to all other unchosen videos, including unchecked ones.
            settings_.film_grain_default = answer->with ? "with" : "without";
            settings_changed();
            const std::vector<std::filesystem::path> others = apply_film_grain_default();
            append(changed, others);
        }
        show_panel_film_grain();
    }
    // Re-check saved scores for rows whose film-grain choice changed before starting.
    if (!changed.empty()) {
        start_cache_lookup(changed);
    }
    return true;
}

// --------------------------------------------------------- Pre-run callouts

Callout* MainWindow::call_out(QWidget* anchor, const QString& title, const QString& text,
                              std::optional<Callout::Action> action, std::vector<Callout::Outlined> outlined) {
    // Switch to the Videos tab if triggered by a shortcut from another tab.
    if (!anchor->isVisible()) {
        tabs_->setCurrentIndex(tab_videos);
    }
    return Callout::open(anchor, title, text, std::move(action), std::move(outlined));
}

void MainWindow::call_for_reference(QWidget* anchor) {
    call_out(anchor, app::tr("Choose a reference video first"), app::tr("Each test video is scored against it."),
             Callout::Action{app::tr("Browse..."), [this] { on_browse_source(); }}, {{source_edit_}});
}

void MainWindow::call_for_checks() {
    if (rows_.empty()) {
        // No rows in the table yet: guide the user to add test videos first.
        call_out(run_button_, app::tr("Add a test video first"),
                 app::tr("Add the videos to score against the reference."),
                 Callout::Action{app::tr("Add files"), [this] { on_add_distorted(); }}, {{add_files_button_}});
        return;
    }
    // Bounding rect of all visible checkbox cells in the first column.
    const auto boxes = [this] {
        QRect area;
        for (int row = 0; row < static_cast<int>(rows_.size()); ++row) {
            area |= videos_->cell_rect(row, col_check);
        }
        return area;
    };
    call_out(run_button_, app::tr("No test video is checked"),
             app::tr("Check the videos to calculate, in the first column."),
             Callout::Action{app::tr("Check all"), [this] { check_all_rows(); }},
             {{videos_->table().viewport(), boxes}});
}

void MainWindow::check_all_rows() {
    if (run_active_) {
        return;  // Row checkboxes are frozen during an active run.
    }
    for (int row = 0; row < static_cast<int>(rows_.size()); ++row) {
        videos_->set_checked(row, true);
    }
}

Callout::Outlined MainWindow::outlined_row(const std::shared_ptr<RowData>& video) {
    QWidget* const viewport = videos_->table().viewport();
    return {viewport, [this, viewport, row = std::weak_ptr<RowData>(video)] {
                const std::shared_ptr<RowData> held = row.lock();
                const std::optional<int> at = held ? rows_.index_of(held.get()) : std::nullopt;
                if (!at) {
                    return QRect();
                }
                const QRect cell = videos_->cell_rect(*at, col_check);
                return QRect(0, cell.top(), viewport->width(), cell.height());
            }};
}

void MainWindow::call_for_metrics(int row) {
    const QString name = QFileInfo(*videos_->text(row, col_path)).completeBaseName();
    call_out(run_button_, app::tr("{name} has no metrics chosen", {{"name", name}}),
             app::tr("Choose its metrics, or uncheck it to calculate the others."),
             Callout::Action{app::tr("Add/remove metrics"), [this] { metrics_button_->click(); }},
             {outlined_row(rows_[static_cast<std::size_t>(row)])});
}

// Notify the user when all checked rows are already scored and add them to the graph.
void MainWindow::show_already_scored(const std::vector<int>& checked) {
    notify_info(app::tr("All scores were already calculated."), note_from::run);
    std::vector<std::shared_ptr<CompletedRun>> done;
    for (const int row : checked) {
        if (const std::shared_ptr<CompletedRun>& run = rows_[static_cast<std::size_t>(row)]->completed_run) {
            done.push_back(run);
        }
    }
    if (!done.empty()) {
        result_tabs_->add_to_graph(done);
    }
}

// Build VmafJobs for `rows` (recording corresponding RowData in `job_rows`).
// Returns nullopt if a video is still being read or the user declines to skip invalid rows.
std::optional<std::vector<VmafJob>> MainWindow::plan_jobs(const std::vector<int>& rows,
                                                          std::vector<std::shared_ptr<RowData>>& job_rows) {
    std::vector<VmafJob> jobs;
    std::vector<std::pair<std::shared_ptr<RowData>, QString>> skipped;  // Uncomparable rows and reasons.
    for (const int row : rows) {
        const std::shared_ptr<RowData>& row_data = rows_[static_cast<std::size_t>(row)];
        if (!row_data->video_info) {
            // Normal runs wait in wait_for_reads; this handles dev fake runs started mid-probe.
            if (being_read(*row_data)) {
                return std::nullopt;
            }
            skipped.emplace_back(row_data, N_("It could not be read. Remove it or add the file again to retry."));
            continue;
        }
        std::variant<VmafJob, QString> job = job_for(*row_data);
        if (const QString* why = std::get_if<QString>(&job)) {
            skipped.emplace_back(row_data, *why);
            continue;
        }
        jobs.push_back(std::move(std::get<VmafJob>(job)));
        job_rows.push_back(row_data);
    }
    if (!skipped.empty() && !confirm_skipping(skipped, !jobs.empty())) {
        return std::nullopt;
    }
    return jobs;
}

// Build a VmafJob for `row_data`'s missing metrics, or return an error message.
std::variant<VmafJob, QString> MainWindow::job_for(const RowData& row_data) const {
    // Prefer the specific content-alignment refusal over a generic duration mismatch.
    if (const QString refused = alignment_refusal(row_data); !refused.isEmpty()) {
        return refused;
    }
    const VideoInfo& info = *row_data.video_info;
    const std::vector<std::string> metric_keys = metrics_.requested_metrics(row_data);
    const MetricBackends backends = metric_backends_of(row_data.options.devices);
    VmafOptions options = row_data.options;
    options.vvc_on_gpu = settings_.vvc_decode_on_gpu;  // Snapshot VVC GPU setting at run start.
    try {
        PairSetup setup = pair_setup(*rows_.reference(), info, options_for_metrics(std::move(options), metric_keys),
                                     metric_keys, ffmpeg_->tools().ffmpeg.path);
        // GPU probes already completed in wait_for_gpu_checks.
        return pair_job(*rows_.reference(), info, std::move(setup), metric_keys, backends, row_data.cvvdp,
                        row_data.completed_run ? std::optional(row_data.completed_run->result) : std::nullopt,
                        metrics_.kept_saved_scores(row_data), row_data.path);
    } catch (const std::exception& error) {
        return QString::fromStdString(error.what());
    }
}

std::vector<std::shared_ptr<RowData>> MainWindow::rows_at(const std::vector<int>& rows) const {
    std::vector<std::shared_ptr<RowData>> at;
    for (const int row : rows) {
        at.push_back(rows_[static_cast<std::size_t>(row)]);
    }
    return at;
}

// Initialize run-book state and lock the UI for a new run.
void MainWindow::begin_run(const std::vector<int>& checked, std::vector<std::shared_ptr<RowData>> job_rows,
                           long long already_scored) {
    run_book_.start(std::move(job_rows), rows_at(checked), static_cast<int>(already_scored), clock_(),
                    utc_text(std::chrono::system_clock::now()));
    auto_export_waiting_.clear();
    for (const WindowRun::Job& job : run_book_.jobs()) {
        set_row_status(*rows_.index_of(job.row.get()), RowState::queued);
    }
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
        run_book_.set_save(job, save_target_of(*run_book_.jobs()[job].row));
        request.jobs.push_back({std::move(jobs[job]), run_book_.jobs()[job].save});
    }
    for (const WindowRun::SavedRow& saved : run_book_.saved_rows()) {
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
    run_book_.start_count(rows_at(checked));
    status_->begin_count(status_label_->full_text());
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
                run_book_.set_facts(told.job, told.facts);  // Delivered right before JobScores.
            } else if constexpr (std::is_same_v<Event, ScoresSaved>) {
                on_scores_saved(told.job, told.folder);
            } else if constexpr (std::is_same_v<Event, SaveFailed>) {
                const QString what = QString(told.deleting ? "delete the wrong scores of %1" : "cache %1")
                                         .arg(QString::fromStdString(run_book_.jobs()[told.job].save->label));
                notify_failed(app::tr("Could not {description}: {error}",
                                      {{"description", what}, {"error", QString::fromStdString(told.error)}}),
                              {}, note_from::run);
            } else if constexpr (std::is_same_v<Event, RunCancelled>) {
                run_book_.note_cancelled();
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
    const RowData& row_data = *run_book_.jobs()[withdrawn.job].row;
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
    const WindowRun::SavedRow& saved = run_book_.saved_rows()[counted.saved];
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
        const SaveTarget& save = *run_book_.jobs()[job].save;
        stream_records_->add(save.folder, save.test);
    }
}

bool MainWindow::confirm_skipping(const std::vector<std::pair<std::shared_ptr<RowData>, QString>>& skipped,
                                  bool others) {
    // Mark all uncomparable checked rows as failed and report them together;
    // if other rows can run, ask whether to proceed with the rest.
    QStringList listed;
    for (const auto& [row_data, why] : skipped) {
        if (const std::optional<int> row = rows_.index_of(row_data.get())) {
            set_row_status(*row, RowState::failed, why);
        }
        listed.append("• " + name_of(row_data->path) + ": " + tr_message(why));
    }
    const QString text = app::tr("Cannot be compared with the reference:") + "\n\n" + listed.join("\n");
    if (!others) {
        // Nothing can run: show a single refusal notice beside Calculate metrics
        // with the full breakdown in its tooltip.
        refused_note_ = skipped.size() == 1
                            ? app::tr("Nothing calculated: {name} cannot be compared with the reference.",
                                      {{"name", name_of(skipped.front().first->path)}})
                            : ntr("Nothing calculated: {count} checked video cannot be compared with the reference.",
                                  "Nothing calculated: {count} checked videos cannot be compared with the reference.",
                                  static_cast<long long>(skipped.size()));
        refused_note_tip_ = text;
        show_status(QString());
        show_footer_note();
        return false;
    }
    return dialogs_.ask(app::tr("Cannot compare"), text + "\n\n" + app::tr("Calculate the rest?"));
}

bool MainWindow::wait_for_gpu_checks(const std::vector<int>& checked) {
    // Run any needed GPU probes off the UI thread before starting (including
    // retrying stale VMAF GPU failures so we don't stay stuck on CPU).
    GpuChecks checks;
    for (const int row : checked) {
        const RowData& row_data = *rows_[static_cast<std::size_t>(row)];
        add(checks, gpu_checks_for(row_data.options, metrics_.requested_metrics(row_data),
                                   metric_backends_of(row_data.options.devices)));
    }
    if (gpu_checks_ready(checks)) {
        if (checks.gpu_kind) {
            // Warm up GPU memory queries asynchronously alongside job planning.
            (void)QtConcurrent::run([] { prepare_gpu_memory_reads(); });
        }
        return false;
    }
    waits_->wait_for_gpu_checks([checks] { run_gpu_checks(checks); });
    return true;
}

bool MainWindow::confirm_long_cpu_metrics(const std::vector<std::shared_ptr<RowData>>& job_rows) {
    // Warn before running CPU SSIMULACRA2 or Butteraugli on videos longer than
    // 10 minutes (only for metrics that will actually be calculated).
    QStringList lines;
    bool no_gpu = false;
    for (const std::shared_ptr<RowData>& row_data : job_rows) {
        if (!row_data->video_info) {
            continue;
        }
        std::vector<std::string> calculated = metrics_.requested_metrics(*row_data);
        std::erase_if(calculated, [reusable = metrics_.reusable_metric_keys(*row_data)](const std::string& key) {
            return contains(reusable, key);
        });
        const std::optional<LongCpuRun> run =
            long_cpu_run(calculated, *rows_.reference(), *row_data->video_info, row_data->options, vship_available);
        if (!run) {
            continue;  // Short video or GPU-accelerated.
        }
        no_gpu = no_gpu || run->no_gpu;
        QStringList cpu_metrics;
        for (const std::string& key : run->keys) {
            cpu_metrics.append(qt_text(metric_definition(key).label));
        }
        lines.append(app::tr("• {name}: {time}, {metrics} on CPU — {duration} of scoring",
                             {{"name", name_of(row_data->path)},
                              {"time", format_hms(run->video_seconds)},
                              {"metrics", cpu_metrics.join(app::tr(" and "))},
                              {"duration", rough_duration(run->scoring_seconds)}}));
    }
    if (lines.isEmpty()) {
        return true;
    }
    Message message;
    message.kind = MessageKind::warning;
    message.title = app::tr("CPU perceptual metrics on long videos");
    message.text =
        app::tr("Calculating SSIMULACRA2 or Butteraugli on the CPU is not recommended for videos longer than 10 "
                "minutes:\n\n") +
            lines.join("\n") +
            (no_gpu ? "\n\n" + app::tr("No supported GPU was found, so they are calculated on the CPU.") : QString()) +
            app::tr("\n\nAbout 0.35 s per 4K frame for both, and half that for SSIMULACRA2 alone, on a 24-core CPU, so "
                    "a film takes many hours (the estimates above assume a CPU like the one used to measure them). Set "
                    "a range to score only a part of the videos.\n\nCalculate anyway?");
    message.buttons = {{app::tr("Yes"), MessageButton::Role::plain}, {app::tr("No"), MessageButton::Role::primary}};
    message.default_button = 1;  // Default to No so Enter doesn't accidentally start hours of work.
    message.escape_button = 1;
    return dialogs_.message(message).button == 0;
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
    for (const WindowRun::Job& job : run_book_.jobs()) {
        saving.push_back(job.row.get());
    }
    for (const WindowRun::SavedRow& saved : run_book_.saved_rows()) {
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
        end_stream_status();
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
    run_book_.request_cancel();  // Freeze progress display before cancelling.
    run_->cancel();
    pause_button_->setEnabled(false);  // Disable Pause while cancelling.
    if (!closing_) {
        status_->hold(app::tr("Canceling..."));
    }
    status_->canceling();
    show_status(app::tr("Canceling..."));
}

void MainWindow::on_pause_toggled(bool paused) {
    if (run_ == nullptr) {
        return;
    }
    if (paused) {
        run_->pause();
        pause_button_->setText(app::tr("Resume"));
        run_book_.pause(clock_());
    } else {
        run_->resume();
        pause_button_->setText(app::tr("Pause"));
        run_book_.resume(clock_());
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
    // Mark the row as calculating and allocate its live progress line.
    if (const std::optional<int> row = rows_.index_of(run_book_.job_row(index).get())) {
        set_row_status(*row, RowState::calculating);
    }
    run_book_.job_started(index);
    status_->job_started(index);
}

void MainWindow::mark_job_over(int index, bool cut) {
    // Remove the finished job from live progress tracking and release its line.
    run_book_.mark_over(index, cut);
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
    if (run_book_.over(index)) {
        return;  // Job already finished; ignore late state updates.
    }
    run_book_.set_state(index, std::move(state), clock_());
    status_->video_changed(index);
}

void MainWindow::on_result_updated(int index, const ComparisonResult& result) {
    // Show partial results as soon as individual metric tasks finish so users
    // don't wait for slow metrics and progress survives crashes/closes.
    if (run_book_.over(index)) {
        return;  // Final result already arrived; ignore late partial update.
    }
    on_job_finished(index, result, false);
}

std::optional<int> MainWindow::on_job_finished(int index, const ComparisonResult& result, bool final,
                                               const MetricFailures& failures) {
    // Apply a final or partial (`final == false`) job result to its table row
    // and graph. Returns the row index, or nullopt if the row was removed or its
    // reference/settings changed since the job started.
    const auto job = static_cast<std::size_t>(index);
    const WindowRun::Job& started = run_book_.jobs()[job];
    RowData& row_data = *started.row;
    if (final) {
        // Partial results from a cancelled job count as cancelled; partial
        // failures count as partly failed, matching CLI reporting.
        mark_job_over(index, failures.empty() && run_book_.cut_by_cancel(index));
        row_data.metric_failures.clear();
    }
    const std::optional<int> row = rows_.index_of(&row_data);
    if (!row) {
        return std::nullopt;  // Row was removed during the run.
    }
    const QString label = text_of(row_data.path.stem());
    // Forward finished files to the Bitrate Viewer (cached per file; resolution
    // tests have no separate distorted file).
    if (final) {
        std::vector<VideoInfo> bitrate_infos;
        bitrate_infos.reserve(result.resample_target ? 1 : 2);
        bitrate_infos.push_back(result.source_info);
        if (!result.resample_target) {
            bitrate_infos.push_back(result.distorted_info);
        }
        for (VideoInfo& info : bitrate_infos) {
            rows_.take_current_rate(info);
        }
        bitrate_panel_->add_and_analyze(result.source_info.path, std::move(bitrate_infos));
    }
    if (!rows_.reference() || !same_path(rows_.reference()->path, result.source)) {
        if (final) {
            set_row_status(*row, RowState::for_previous_source);
        }
        return std::nullopt;
    }
    const bool grain_changed =
        film_grain_route_identity(result.source_info) != film_grain_route_identity(*rows_.reference()) ||
        (row_data.video_info &&
         film_grain_route_identity(result.distorted_info) != film_grain_route_identity(*row_data.video_info));
    if (started.options != row_data.options || !started.cvvdp.same_as(row_data.cvvdp) || grain_changed) {
        // Settings changed after the job started; don't attach mismatched scores.
        if (final) {
            set_row_status(*row, RowState::for_previous_settings);
        }
        return std::nullopt;
    }
    const std::shared_ptr<CompletedRun> run = make_completed_run(row_data, result, label, final);
    rows_.take_current_rates(run->result);  // Pick up bitrates sampled after job start.
    if (final) {
        run->facts = started.facts;  // Received just before JobScores.
        run->record = run_book_.record();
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
                                                             const QString& label, bool final) {
    const std::shared_ptr<CompletedRun> previous = row_data.completed_run;
    // Update the existing graph line in place when continuing a partial result.
    const bool continuing = previous && previous->partial;
    if (previous && !continuing) {
        graph_panel_->remove_by_identities({previous->graph_identity}, {row_data.path});
    }
    auto run = std::make_shared<CompletedRun>();
    run->result = result;
    run->label = label;
    run->partial = !final;
    if (continuing) {
        // Reuse graph_identity so line colour and visibility stay intact.
        run->graph_identity = previous->graph_identity;
    }
    if (previous) {
        // Preserve previously displayed scores for unticked metrics not in this run.
        const MetricResultSet& before = previous->result.metric_results;
        const std::vector<std::string> requested = metrics_.requested_metrics(row_data);
        for (const std::string& key : before.keys()) {
            if (result.has_metric(key) || contains(requested, key)) {
                continue;
            }
            run->result.metric_results.copy_from(before, key);
        }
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
    run_book_.job_partly_failed();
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
    run_book_.job_failed();  // Update failure count before mark_job_over refreshes status.
    settle_result(*run_book_.job_row(index));
    mark_job_over(index);
    if (run_book_.job_row(index)->cvvdp_display_of) {
        export_when_whole(*run_book_.job_row(index));  // Unblock parent auto-export if a display companion failed.
    }
    const std::optional<int> row = rows_.index_of(run_book_.job_row(index).get());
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
    const std::optional<std::size_t> owner_job = run_book_.job_of(owner.get());
    if (!owner || !owner_job || !run_book_.over(static_cast<int>(*owner_job)) || !owner->completed_run ||
        owner->completed_run->partial || owner->completed_run->record != run_book_.record()) {
        return;
    }
    // Wait until all CVVDP display companion jobs for this owner have finished or failed.
    bool whole = true;
    for (std::size_t job = 0; job < run_book_.jobs().size(); ++job) {
        const RowData& job_row = *run_book_.jobs()[job].row;
        if (job_row.cvvdp_display_of && *job_row.cvvdp_display_of == owner->path && rows_.index_of(&job_row) &&
            !run_book_.over(static_cast<int>(job))) {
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
    for (const WindowRun::Job& job : run_book_.jobs()) {
        const std::shared_ptr<RowData>& row_data = job.row;
        settle_result(*row_data);
        const std::optional<int> row = rows_.index_of(row_data.get());
        if (!row || (row_data->analysis_status != RowState::calculating &&
                     row_data->analysis_status != RowState::queued)) {
            continue;
        }
        // Mark only actively calculating rows as cancelled; unstarted rows revert to idle.
        if (run_book_.cancelled() && row_data->analysis_status == RowState::calculating) {
            row_data->analysis_status = RowState::cancelled;
        } else {
            if (run_book_.cancelled()) {
                not_started.insert(row_data.get());
            }
            row_data->analysis_status.reset();
        }
        set_row_metrics(*row);
    }
    return not_started;
}

void MainWindow::tell_run_ended(const std::set<const RowData*>& not_started) {
    // Report run completion to the status line, log, Metric Graphs, deferred
    // auto-exports, and notifications.
    show_status(status_->end_message());
    {
        const InEnglish english;  // Always log status lines in English.
        logger.info("Run status: " + status_->end_message().toStdString());
    }
    // Plot all remaining checked rows (including already-scored ones).
    std::vector<std::shared_ptr<CompletedRun>> finished;
    for (const std::shared_ptr<RowData>& row_data : run_book_.checked()) {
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
    const RunOutcome outcome = run_outcome(run_book_.cancelled(), run_book_.failed() + run_book_.partly_failed() > 0);
    const double seconds = run_book_.elapsed(clock_()).value_or(0.0);
    // Missing service credentials are reported by plan_notification below.
    if (notification_skipped(settings_, outcome, seconds)) {
        return;
    }
    const NotifiedRun run = notified_run(
        run_book_, [this](const RowData* row_data) { return rows_.index_of(row_data).has_value(); },
        [this](const RowData& row_data) { return metrics_.row_state(row_data); }, not_started, outcome, seconds,
        QFileInfo(shown_source_path()).fileName().toStdString(), settings_.metric_order);
    const NotificationPlan plan =
        plan_notification(settings_, run, QDateTime::currentDateTimeUtc().toString(Qt::ISODate).toStdString());
    notifications_->send(plan);
}

void MainWindow::complete_run_record() {
    // Finalize run duration, pause intervals, and machine/FFmpeg metadata.
    const RunEnvironment* used = run_ != nullptr ? &run_->environment() : nullptr;
    run_book_.complete_record(clock_(), utc_text(std::chrono::system_clock::now()),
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
void MainWindow::tell_count_ended() {
    show_status(status_->status_before_count());
    if (run_book_.cancelled()) {
        return;
    }
    std::vector<int> rows;  // Skip rows removed during the run.
    for (const std::shared_ptr<RowData>& row_data : run_book_.checked()) {
        if (const std::optional<int> row = rows_.index_of(row_data.get())) {
            rows.push_back(*row);
        }
    }
    if (!rows.empty()) {
        show_already_scored(rows);
    }
}

void MainWindow::on_run_ended() {
    const bool only_counted = run_book_.counting_only();
    const std::set<const RowData*> not_started = settle_rows();
    if (only_counted) {
        run_book_.end_count();
        status_->end_count();
    } else {
        complete_run_record();  // Record the FFmpeg version used by this run.
        status_->end();
    }
    run_book_.clear_saved_rows();
    run_.reset();  // Worker thread already signalled end, so join returns immediately.
    set_run_ui_active(false);
    reset_pause_button();
    only_counted ? tell_count_ended() : tell_run_ended(not_started);
    if (defaults_changed_in_run_ && !closing_) {
        on_default_settings_changed();  // Apply Settings default changes deferred during the run.
    }
}

}  // namespace vml::app
