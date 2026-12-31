// RunController planning: pre-flight validation, callouts, deferred waits,
// film-grain settling, and VmafJob construction.
#include "run_controller.h"

#include <QFileInfo>
#include <QLineEdit>
#include <QPushButton>
#include <QtConcurrent/QtConcurrentRun>

#include <algorithm>
#include <utility>
#include <variant>

#include "ffmpeg_presence.h"
#include "i18n.h"
#include "main_window.h"
#include "options_controller.h"
#include "options_panel.h"
#include "result_tabs.h"
#include "run_status.h"
#include "run_waits.h"
#include "settings_panel.h"
#include "tab_widgets.h"
#include "table_widgets.h"
#include "window_helpers.h"
#include "vml/app_log.h"
#include "vml/append.h"
#include "vml/bd_rate_report.h"
#include "vml/direct_metrics.h"
#include "vml/film_grain_scoring.h"
#include "vml/gpu_share.h"
#include "vml/metrics.h"
#include "vml/pair_job.h"
#include "vml/time_format.h"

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

void RunController::on_run_clicked(bool asked) {
    // Ignore once a run is active or the window is closing (closing only cancels
    // the run active when close began; checked before committing typed paths).
    if (run_ != nullptr || window_.closing_) {
        return;
    }
    if (asked) {
        logger.mark("Calculate requested");
    }
    // Commit any pending typed inputs (F5 keeps focus in place) before starting:
    // panel leads, Settings folders, and an edited reference path (only on
    // explicit user triggers, not auto-resumes after waiting).
    window_.options_panel_->commit_typed_values();
    if (window_.settings_panel_ != nullptr) {
        window_.settings_panel_->commit_typed_folders();
    }
    if (asked && window_.source_edit_->isModified() && !window_.on_source_path_entered(true)) {
        return;  // Invalid reference path already reported; abort run start.
    }
    if (!window_.refused_note_.isEmpty()) {  // Clear stale refusal note; confirm_skipping will re-set if needed.
        window_.refused_note_.clear();
        window_.refused_note_tip_.clear();
        window_.show_footer_note();
    }
    // Hold row references across pre-run dialogs in case background probes
    // reorder rows (add_listed_variants).
    const RowsModel::Held ticked = window_.rows_.hold(window_.videos_->checked_rows());
    if (!ready_to_run(ticked)) {
        return;
    }
    const std::vector<int> checked = window_.rows_.still_listed(ticked);
    // Skip rows that already have every requested metric; only count frames
    // when saved scores are missing frame counts or scored-range bitrate.
    std::vector<int> to_run;
    std::vector<std::shared_ptr<RowData>> to_count;
    long long already_scored = 0;
    for (const int row : checked) {
        const std::shared_ptr<RowData>& row_data = window_.rows_[static_cast<std::size_t>(row)];
        if (!window_.metrics_.has_requested_results(*row_data)) {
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
    if (run_ != nullptr || window_.closing_) {
        return;
    }
    std::vector<WindowRun::SavedRow> saved;
    for (const std::shared_ptr<RowData>& row_data : to_count) {
        saved.push_back({row_data, row_data->completed_run});
    }
    active_run_.set_saved_rows(std::move(saved));
    if (!jobs) {
        start_count_run(window_.rows_.still_listed(ticked));
        return;
    }
    begin_run(window_.rows_.still_listed(ticked), std::move(job_rows), already_scored);
    start_run(std::move(*jobs));
}

// Checks preconditions before starting a run (FFmpeg, probes, reference,
// checked rows, chosen metrics, alignment, frame rates, film grain, saved-score
// lookups, and GPU probes). Waits for in-flight async work and auto-restarts
// when ready, or opens a callout explaining what is missing.
bool RunController::ready_to_run(const RowsModel::Held& ticked) {
    // Wait if an FFmpeg recheck is in flight so the run uses the newly found tools.
    if (window_.ffmpeg_->checking()) {
        window_.waits_->wait_for_ffmpeg_check();
        return false;
    }
    const std::vector<int> checked = window_.rows_.still_listed(ticked);
    if (wait_for_reads(checked)) {
        return false;
    }
    if (!window_.rows_.reference()) {
        call_for_reference(window_.run_button_);
        return false;
    }
    if (checked.empty()) {
        call_for_checks();
        return false;
    }
    if (const auto unchosen = std::find_if(checked.begin(), checked.end(), [this](int row) {
            return window_.metrics_.requested_metrics(*window_.rows_[static_cast<std::size_t>(row)]).empty();
        });
        unchosen != checked.end()) {
        call_for_metrics(*unchosen);
        return false;
    }
    if (window_.call_for_alignment(checked)) {
        return false;
    }
    // Prompt for frame rates and film grain immediately rather than after GPU probes finish.
    return window_.settle_frame_rates(checked) && settle_film_grain(window_.rows_.still_listed(ticked)) &&
           !window_.waits_->wait_for_saved_scores(window_.lookups_.looking_up()) &&
           !wait_for_gpu_checks(window_.rows_.still_listed(ticked));
}

bool RunController::being_read(const RowData& row_data) const {
    // Check active read batches directly: a row's display status can be cleared
    // (e.g. by a reference change) while its probe is still running.
    const QString path = text_of(row_data.path);
    return !row_data.video_info && window_.read_batches_.pending(path);
}

int RunController::videos_awaited(const std::vector<int>& checked) const {
    int count = window_.awaiting_reference() ? 1 : 0;
    for (const int row : checked) {
        const RowData& row_data = *window_.rows_[static_cast<std::size_t>(row)];
        // Also wait for any active content-alignment check on mismatched-length videos.
        count += being_read(row_data) || window_.being_aligned(row_data) ? 1 : 0;
    }
    return count;
}

bool RunController::wait_for_reads(const std::vector<int>& checked) {
    // Wait for in-flight probes or alignment checks and auto-restart via reads_progressed.
    window_.restart_stopped_alignments(checked);  // Resume alignments cancelled during an earlier wait.
    const int awaited = videos_awaited(checked);
    if (awaited == 0) {
        return false;
    }
    window_.waits_->wait_for_reads(awaited, checked_being_read());
    return true;
}

bool RunController::checked_being_read() const {
    // Prioritize probe status: a newly probed video may still need alignment next.
    const std::vector<int> checked = window_.videos_->checked_rows();
    return window_.awaiting_reference() || std::ranges::any_of(checked, [this](int row) {
               return being_read(*window_.rows_[static_cast<std::size_t>(row)]);
           });
}

void RunController::reads_progressed() {
    // Update the wait counter after a probe finishes, and restart run checks once none remain.
    if (!window_.waits_->waiting_for_reads()) {
        return;
    }
    if (const int awaited = videos_awaited(window_.videos_->checked_rows()); awaited > 0) {
        window_.waits_->show_awaited(awaited, checked_being_read());
        return;
    }
    window_.waits_->stop_waiting_for_reads();
    on_run_clicked(false);
}

bool RunController::settle_film_grain(const std::vector<int>& checked) {
    std::vector<std::filesystem::path> changed = window_.options_controller_->apply_film_grain_default();
    // When Settings is set to Ask, prompt for unchosen film grain on rows to be
    // calculated (and on the reference if needed). Already-scored rows are skipped.
    std::vector<int> to_calculate;
    for (const int row : checked) {
        if (!window_.metrics_.has_requested_results(*window_.rows_[static_cast<std::size_t>(row)])) {
            to_calculate.push_back(row);
        }
    }
    const auto unchosen = [](const VideoInfo& info) { return film_grain_choosable(info) && !info.with_film_grain; };
    const bool reference = !to_calculate.empty() && unchosen(*window_.rows_.reference());
    QStringList names;
    if (reference) {
        names.append(app::tr("{name} (the reference)", {{"name", name_of(window_.rows_.reference()->path)}}));
    }
    std::vector<int> rows;
    for (const int row : to_calculate) {
        const RowData& row_data = *window_.rows_[static_cast<std::size_t>(row)];
        if (!row_data.options.resample_test && row_data.video_info && unchosen(*row_data.video_info)) {
            rows.push_back(row);
            names.append(name_of(row_data.path));
        }
    }
    if (!names.isEmpty()) {
        const RowsModel::Held asked = window_.rows_.hold(rows);
        const std::optional<FilmGrainAnswer> answer = window_.dialogs_.ask_film_grain(names);
        if (!answer) {
            return false;
        }
        const std::vector<std::filesystem::path> chosen =
            window_.options_controller_->choose_film_grain(window_.rows_.still_listed(asked), reference, answer->with);
        append(changed, chosen);
        if (answer->dont_ask_again) {
            // Apply the saved default to all other unchosen videos, including unchecked ones.
            window_.settings_.film_grain_default = answer->with ? "with" : "without";
            window_.settings_changed();
            const std::vector<std::filesystem::path> others = window_.options_controller_->apply_film_grain_default();
            append(changed, others);
        }
        window_.options_controller_->show_panel_film_grain();
    }
    // Re-check saved scores for rows whose film-grain choice changed before starting.
    if (!changed.empty()) {
        window_.start_cache_lookup(changed);
    }
    return true;
}

// --------------------------------------------------------- Pre-run callouts

Callout* RunController::call_out(QWidget* anchor, const QString& title, const QString& text,
                                 std::optional<Callout::Action> action, std::vector<Callout::Outlined> outlined) {
    // Switch to the Videos tab if triggered by a shortcut from another tab.
    if (!anchor->isVisible()) {
        window_.tabs_->setCurrentIndex(tab_videos);
    }
    return Callout::open(anchor, title, text, std::move(action), std::move(outlined));
}

void RunController::call_for_reference(QWidget* anchor) {
    call_out(anchor, app::tr("Choose a reference video first"), app::tr("Each test video is scored against it."),
             Callout::Action{app::tr("Browse..."), [this] { window_.on_browse_source(); }}, {{window_.source_edit_}});
}

void RunController::call_for_checks() {
    if (window_.rows_.empty()) {
        // No rows in the table yet: guide the user to add test videos first.
        call_out(window_.run_button_, app::tr("Add a test video first"),
                 app::tr("Add the videos to score against the reference."),
                 Callout::Action{app::tr("Add files"), [this] { window_.on_add_distorted(); }},
                 {{window_.add_files_button_}});
        return;
    }
    // Bounding rect of all visible checkbox cells in the first column.
    const auto boxes = [this] {
        QRect area;
        for (int row = 0; row < static_cast<int>(window_.rows_.size()); ++row) {
            area |= window_.videos_->cell_rect(row, col_check);
        }
        return area;
    };
    call_out(window_.run_button_, app::tr("No test video is checked"),
             app::tr("Check the videos to calculate, in the first column."),
             Callout::Action{app::tr("Check all"), [this] { check_all_rows(); }},
             {{window_.videos_->table().viewport(), boxes}});
}

void RunController::check_all_rows() {
    if (run_active_) {
        return;  // Row checkboxes are frozen during an active run.
    }
    for (int row = 0; row < static_cast<int>(window_.rows_.size()); ++row) {
        window_.videos_->set_checked(row, true);
    }
}

Callout::Outlined RunController::outlined_row(const std::shared_ptr<RowData>& video) {
    QWidget* const viewport = window_.videos_->table().viewport();
    return {viewport, [this, viewport, row = std::weak_ptr<RowData>(video)] {
                const std::shared_ptr<RowData> held = row.lock();
                const std::optional<int> at = held ? window_.rows_.index_of(held.get()) : std::nullopt;
                if (!at) {
                    return QRect();
                }
                const QRect cell = window_.videos_->cell_rect(*at, col_check);
                return QRect(0, cell.top(), viewport->width(), cell.height());
            }};
}

void RunController::call_for_metrics(int row) {
    const QString name = QFileInfo(*window_.videos_->text(row, col_path)).completeBaseName();
    call_out(window_.run_button_, app::tr("{name} has no metrics chosen", {{"name", name}}),
             app::tr("Choose its metrics, or uncheck it to calculate the others."),
             Callout::Action{app::tr("Add/remove metrics"), [this] { window_.metrics_button_->click(); }},
             {outlined_row(window_.rows_[static_cast<std::size_t>(row)])});
}

// Notify the user when all checked rows are already scored and add them to the graph.
void RunController::show_already_scored(const std::vector<int>& checked) {
    window_.notify_info(app::tr("All scores were already calculated."), note_from::run);
    std::vector<std::shared_ptr<CompletedRun>> done;
    for (const int row : checked) {
        if (const std::shared_ptr<CompletedRun>& run = window_.rows_[static_cast<std::size_t>(row)]->completed_run) {
            done.push_back(run);
        }
    }
    if (!done.empty()) {
        window_.result_tabs_->add_to_graph(done);
    }
}

// Build VmafJobs for `rows` (recording corresponding RowData in `job_rows`).
// Returns nullopt if a video is still being read or the user declines to skip invalid rows.
std::optional<std::vector<VmafJob>> RunController::plan_jobs(const std::vector<int>& rows,
                                                             std::vector<std::shared_ptr<RowData>>& job_rows) {
    std::vector<VmafJob> jobs;
    std::vector<std::pair<std::shared_ptr<RowData>, QString>> skipped;  // Uncomparable rows and reasons.
    for (const int row : rows) {
        const std::shared_ptr<RowData>& row_data = window_.rows_[static_cast<std::size_t>(row)];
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
std::variant<VmafJob, QString> RunController::job_for(const RowData& row_data) const {
    // Prefer the specific content-alignment refusal over a generic duration mismatch.
    if (const QString refused = window_.alignment_refusal(row_data); !refused.isEmpty()) {
        return refused;
    }
    const VideoInfo& info = *row_data.video_info;
    const std::vector<std::string> metric_keys = window_.metrics_.requested_metrics(row_data);
    const MetricBackends backends = metric_backends_of(row_data.options.devices);
    VmafOptions options = row_data.options;
    options.vvc_on_gpu = window_.settings_.vvc_decode_on_gpu;  // Snapshot VVC GPU setting at run start.
    try {
        PairSetup setup = pair_setup(*window_.rows_.reference(), info,
                                     options_for_metrics(std::move(options), metric_keys), metric_keys,
                                     window_.ffmpeg_->tools().ffmpeg.path);
        // GPU probes already completed in wait_for_gpu_checks.
        return pair_job(*window_.rows_.reference(), info, std::move(setup), metric_keys, backends, row_data.cvvdp,
                        row_data.completed_run ? std::optional(row_data.completed_run->result) : std::nullopt,
                        window_.metrics_.kept_saved_scores(row_data), row_data.path);
    } catch (const std::exception& error) {
        return QString::fromStdString(error.what());
    }
}

std::vector<std::shared_ptr<RowData>> RunController::rows_at(const std::vector<int>& rows) const {
    std::vector<std::shared_ptr<RowData>> at;
    for (const int row : rows) {
        at.push_back(window_.rows_[static_cast<std::size_t>(row)]);
    }
    return at;
}

bool RunController::confirm_skipping(const std::vector<std::pair<std::shared_ptr<RowData>, QString>>& skipped,
                                     bool others) {
    // Mark all uncomparable checked rows as failed and report them together;
    // if other rows can run, ask whether to proceed with the rest.
    QStringList listed;
    for (const auto& [row_data, why] : skipped) {
        if (const std::optional<int> row = window_.rows_.index_of(row_data.get())) {
            window_.set_row_status(*row, RowState::failed, why);
        }
        listed.append("• " + name_of(row_data->path) + ": " + tr_message(why));
    }
    const QString text = app::tr("Cannot be compared with the reference:") + "\n\n" + listed.join("\n");
    if (!others) {
        // Nothing can run: show a single refusal notice beside Calculate metrics
        // with the full breakdown in its tooltip.
        window_.refused_note_ =
            skipped.size() == 1
                ? app::tr("Nothing calculated: {name} cannot be compared with the reference.",
                          {{"name", name_of(skipped.front().first->path)}})
                : ntr("Nothing calculated: {count} checked video cannot be compared with the reference.",
                      "Nothing calculated: {count} checked videos cannot be compared with the reference.",
                      static_cast<long long>(skipped.size()));
        window_.refused_note_tip_ = text;
        window_.status_->reset_summary();
        window_.refresh_idle_status();
        window_.show_footer_note();
        return false;
    }
    return window_.dialogs_.ask(app::tr("Cannot compare"), text + "\n\n" + app::tr("Calculate the rest?"));
}

bool RunController::wait_for_gpu_checks(const std::vector<int>& checked) {
    // Run any needed GPU probes off the UI thread before starting (including
    // retrying stale VMAF GPU failures so we don't stay stuck on CPU).
    GpuChecks checks;
    for (const int row : checked) {
        const RowData& row_data = *window_.rows_[static_cast<std::size_t>(row)];
        add(checks, gpu_checks_for(row_data.options, window_.metrics_.requested_metrics(row_data),
                                   metric_backends_of(row_data.options.devices)));
    }
    if (gpu_checks_ready(checks)) {
        if (checks.gpu_kind) {
            // Warm up GPU memory queries asynchronously alongside job planning.
            (void)QtConcurrent::run([] { prepare_gpu_memory_reads(); });
        }
        return false;
    }
    window_.waits_->wait_for_gpu_checks([checks] { run_gpu_checks(checks); });
    return true;
}

bool RunController::confirm_long_cpu_metrics(const std::vector<std::shared_ptr<RowData>>& job_rows) {
    // Warn before running CPU SSIMULACRA2 or Butteraugli on videos longer than
    // 10 minutes (only for metrics that will actually be calculated).
    QStringList lines;
    bool no_gpu = false;
    for (const std::shared_ptr<RowData>& row_data : job_rows) {
        if (!row_data->video_info) {
            continue;
        }
        std::vector<std::string> calculated = window_.metrics_.requested_metrics(*row_data);
        std::erase_if(calculated, [reusable = window_.metrics_.reusable_metric_keys(*row_data)](const std::string& key) {
            return contains(reusable, key);
        });
        const std::optional<LongCpuRun> run =
            long_cpu_run(calculated, *window_.rows_.reference(), *row_data->video_info, row_data->options, vship_available);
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
    return window_.dialogs_.message(message).button == 0;
}

}  // namespace vml::app
