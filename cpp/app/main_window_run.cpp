// The window's runs (the Python app's MainWindow, from _on_run_clicked to
// _on_all_finished): the ticked videos' metrics calculated on a ComparisonRun,
// the status line saying how much is done and for how long, a line for each
// video in progress, and each video's scores in its row as they arrive.
#include <QCheckBox>
#include <QDateTime>
#include <QFileInfo>
#include <QFutureWatcher>
#include <QLineEdit>
#include <QLocale>
#include <QPushButton>
#include <QTableWidgetItem>
#include <QTimer>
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
#include "title_bar.h"
#include "graph_panel.h"
#include "i18n.h"
#include "main_window.h"
#include "result_tabs.h"
#include "window_exports.h"
#include "metric_order.h"
#include "notifier.h"
#include "options_panel.h"
#include "settings_panel.h"
#include "stream_records.h"
#include "theme.h"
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
#include "vml/perceptual.h"
#include "vml/run_line.h"
#include "vml/time_format.h"

// The window's text is app::tr's, as in main_window.cpp.
namespace vml::app {

namespace {

const app_log::Logger logger("vml.main_window");

// "about 3 days", "about 5 hours", "about 40 minutes" (rough_time).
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

// The run line's words in the window's language (run_line.h's Wording).
const Wording& window_wording() {
    static const Wording wording{
        [](std::string_view english, const WordingValues& values) {
            std::vector<NamedValue> named;
            for (const auto& [name, value] : values) {
                named.push_back({name.c_str(), std::visit([](const auto& held) { return FormatValue(held); }, value)});
            }
            return app::tr(qt_text(english), named).toStdString();
        },
        [](std::string_view message) { return tr_message(qt_text(message)).toStdString(); },
    };
    return wording;
}

bool contains(const std::vector<std::string>& keys, const std::string& key) {
    return std::find(keys.begin(), keys.end(), key) != keys.end();
}

// Whether a run counts the frames of `row_data`'s result (frame_pairing.h):
// answered by saved scores alone, whose counts were not taken (their run
// was cancelled while counting, or an older version saved them), its video
// read.
bool frames_to_count(const RowData& row_data) {
    const CompletedRun* run = row_data.completed_run.get();
    if (run == nullptr || !run->from_saved_scores || run->saved_keys.empty() ||
        !(row_data.video_info || row_data.options.resample_test)) {
        return false;
    }
    // Or the bitrate of the part its scores are of, saved before it was read (KI-31).
    return (run->result.frames_short && run->result.frames_short->to_count()) ||
           (!run->result.scored_bit_rate && scored_test_frames(run->result).has_value());
}

}  // namespace

void set_keep_awake(std::function<bool(bool awake)> keep) { keep_awake() = std::move(keep); }

std::vector<int> MainWindow::checked_rows() const {
    std::vector<int> rows;
    for (int row = 0; row < distorted_table_->rowCount(); ++row) {
        if (distorted_table_->item(row, col_check)->checkState() == Qt::Checked) {
            rows.push_back(row);
        }
    }
    return rows;
}

void MainWindow::on_run_clicked(bool asked) {
    if (run_ != nullptr) {
        return;
    }
    // What is still being typed (F5 leaves the focus where it is) is taken
    // before anything is read for the run: the rows' leads, Settings' two
    // folders the run uses, and a reference path, read as Enter reads it (the
    // run then waits for its reading: wait_for_reads). Not the path at a
    // start by itself (a run that waited): it may be half typed since, and
    // would drop the run asked for and the typing with it.
    options_panel_->commit_typed_values();
    if (settings_panel_ != nullptr) {
        settings_panel_->commit_typed_folders();
    }
    if (asked && source_edit_->isModified() && !on_source_path_entered(true)) {
        return;  // no such file: said, and the run asked with it not started
    }
    if (!refused_note_.isEmpty()) {  // asked again: said again if still so (confirm_skipping)
        refused_note_.clear();
        refused_note_tip_.clear();
        show_footer_note();
    }
    const std::vector<int> checked = checked_rows();
    if (!ready_to_run(checked)) {
        return;
    }
    // A ticked row that already has a score (say it was ticked before more
    // files were added) is not calculated again: rows with every requested
    // metric are skipped, and only their frames counted where their saved
    // scores could not count them.
    std::vector<int> to_run;
    std::vector<std::shared_ptr<RowData>> to_count;
    long long already_scored = 0;
    for (const int row : checked) {
        const std::shared_ptr<RowData>& row_data = rows_[static_cast<std::size_t>(row)];
        if (!has_requested_results(*row_data)) {
            to_run.push_back(row);
            continue;
        }
        ++already_scored;
        if (frames_to_count(*row_data)) {
            to_count.push_back(row_data);
        }
    }
    if (to_run.empty() && to_count.empty()) {
        show_already_scored(checked, already_scored);
        return;
    }
    std::vector<std::shared_ptr<RowData>> job_rows;
    std::optional<std::vector<VmafJob>> jobs;
    if (!to_run.empty()) {
        jobs = plan_jobs(to_run, job_rows);
        if (!jobs || jobs->empty() || !confirm_long_cpu_perceptual(job_rows)) {
            return;
        }
    }
    std::vector<WindowRun::SavedRow> saved;
    for (const std::shared_ptr<RowData>& row_data : to_count) {
        saved.push_back({row_data, row_data->completed_run});
    }
    run_book_.set_saved_rows(std::move(saved));
    if (!jobs) {
        start_count_run(checked);
        return;
    }
    begin_run(checked, std::move(job_rows), already_scored);
    start_run(std::move(*jobs));
}

// Whether a run of the `checked` rows can start: the reference and the
// checked videos read, a row checked, a metric chosen for each, and the GPU
// checks the run needs done (the reads and the checks are waited for, and
// the run starts by itself once they are done). Says why not, where it
// cannot: over Calculate metrics, with the fix (issue #239).
bool MainWindow::ready_to_run(const std::vector<int>& checked) {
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
            return requested_metrics(*rows_[static_cast<std::size_t>(row)]).empty();
        });
        unchosen != checked.end()) {
        call_for_metrics(*unchosen);
        return false;
    }
    if (call_for_alignment(checked)) {
        return false;
    }
    // Asked at the click, not seconds later once the GPU checks are done.
    return settle_frame_rates(checked) && settle_film_grain(checked) && !wait_for_saved_scores() &&
           !wait_for_gpu_checks(checked);
}

bool MainWindow::being_read(const RowData& row_data) const {
    // By the reads themselves: a row's state says "reading" only until
    // something else is said of it (a new reference resets every unscored
    // row's), while its read goes on.
    const QString path = text_of(row_data.path);
    return !row_data.video_info && std::any_of(read_batches_.begin(), read_batches_.end(), [&path](const auto& item) {
               return item.second.unread.contains(path);
           });
}

int MainWindow::videos_awaited(const std::vector<int>& checked) const {
    int count = reading_videos(source_read_) ? 1 : 0;  // until its answer has been taken
    for (const int row : checked) {
        const RowData& row_data = *rows_[static_cast<std::size_t>(row)];
        // A video read, whose length differs: its alignment check (main_window_alignment.cpp).
        count += being_read(row_data) || being_aligned(row_data) ? 1 : 0;
    }
    return count;
}

bool MainWindow::wait_for_reads(const std::vector<int>& checked) {
    // The click is kept: Calculate metrics waits, Cancel drops the run asked
    // for, and the run starts by itself once the reference and the checked
    // videos are read (reads_progressed), as it does once the GPU checks
    // are done. A video that cannot be read is then left out, as plan_jobs
    // leaves one out (issue #239).
    restart_stopped_alignments(checked);  // stopped by Cancel while an earlier click waited
    const int awaited = videos_awaited(checked);
    if (awaited == 0) {
        return false;
    }
    if (!run_waits_for_reads_) {
        run_waits_for_reads_ = true;
        run_button_->setEnabled(false);
        cancel_button_->setEnabled(true);
    }
    show_videos_awaited(awaited);
    return true;
}

void MainWindow::show_videos_awaited(int count) {
    // Reads first: a video read may need its alignment checked next.
    const std::vector<int> checked = checked_rows();
    const bool reading = reading_videos(source_read_) || std::ranges::any_of(checked, [this](int row) {
                             return being_read(*rows_[static_cast<std::size_t>(row)]);
                         });
    reads_note_->show_text(reading ? ntr("Starts by itself once {count} video is read",
                                         "Starts by itself once {count} videos are read", count)
                                   : ntr("Starts by itself once {count} video is lined up with the reference",
                                         "Starts by itself once {count} videos are lined up with the reference",
                                         count));
}

void MainWindow::reads_progressed() {
    // A video read (or not), or a read's videos all done: the run waiting for
    // them counts down, and starts once none is left, checked again from the
    // start (on_run_clicked): the videos read may have more to settle.
    if (!run_waits_for_reads_) {
        return;
    }
    if (const int awaited = videos_awaited(checked_rows()); awaited > 0) {
        show_videos_awaited(awaited);
        return;
    }
    stop_waiting_for_reads();
    on_run_clicked(false);
}

void MainWindow::stop_waiting_for_reads() {
    run_waits_for_reads_ = false;
    reads_note_->hide();
    run_button_->setEnabled(true);
    cancel_button_->setEnabled(false);
}

bool MainWindow::wait_for_saved_scores() {
    // Rows with saved scores on their way are not calculated again: the run
    // starts by itself once they are in (on_cache_lookup_finished).
    if (!lookups_.looking_up()) {
        return false;
    }
    run_waits_for_saved_scores_ = true;
    show_waiting_to_run(app::tr("Looking up saved scores before the run\xE2\x80\xA6"));
    return true;
}

bool MainWindow::settle_film_grain(const std::vector<int>& checked) {
    std::vector<std::filesystem::path> changed = apply_film_grain_default();
    // Asked about (Settings: Ask): the checked videos to be calculated with a
    // choice to make and none made, and the reference while any video is to
    // be calculated; a resolution test's video is the reference. A video with
    // every requested metric already is not calculated (on_run_clicked), so
    // it is not asked about.
    std::vector<int> to_calculate;
    for (const int row : checked) {
        if (!has_requested_results(*rows_[static_cast<std::size_t>(row)])) {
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
        const std::optional<FilmGrainAnswer> answer = dialogs_.ask_film_grain(names);
        if (!answer) {
            return false;
        }
        const std::vector<std::filesystem::path> chosen = choose_film_grain(rows, reference, answer->with);
        append(changed, chosen);
        if (answer->dont_ask_again) {
            // The other videos without a choice take it too, unchecked ones included.
            settings_.film_grain_default = answer->with ? "with" : "without";
            settings_changed();
            const std::vector<std::filesystem::path> others = apply_film_grain_default();
            append(changed, others);
        }
        show_panel_film_grain();
    }
    // Rows whose scores are now filed otherwise: wait_for_saved_scores has their
    // saved ones found before the run, rather than calculated again.
    if (!changed.empty()) {
        start_cache_lookup(changed);
    }
    return true;
}

void MainWindow::stop_waiting_for_saved_scores() {
    run_waits_for_saved_scores_ = false;
    stop_showing_waiting_to_run(app::tr("Looking up saved scores before the run\xE2\x80\xA6"));
}

void MainWindow::drop_waiting_run() {
    // The run asked for was asked of the videos then listed: one waiting to
    // start does not start by itself on others, nor say why it cannot. As
    // Cancel, with the indicator saying why: the status line is the new
    // reference's "Reading..." at once.
    if (gpu_check_watcher_ == nullptr && !run_waits_for_saved_scores_ && !run_waits_for_reads_) {
        return;
    }
    if (run_waits_for_reads_) {
        stop_waiting_for_reads();
    }
    if (gpu_check_watcher_ != nullptr) {
        stop_waiting_for_gpu_checks();
    }
    if (run_waits_for_saved_scores_) {
        stop_waiting_for_saved_scores();
    }
    notify_info(app::tr("Calculate metrics was not started: the videos changed while it waited."), note_from::run);
}

void MainWindow::show_waiting_to_run(const QString& text) {
    status_before_waiting_ = status_label_->full_text();
    show_status(text);
    run_button_->setEnabled(false);
    cancel_button_->setEnabled(true);
}

void MainWindow::stop_showing_waiting_to_run(const QString& text) {
    run_button_->setEnabled(true);
    cancel_button_->setEnabled(false);
    if (status_label_->full_text() == text) {
        show_status(status_before_waiting_);
    }
}

// ------------------------------------------- what stops a click, where it is

Callout* MainWindow::call_out(QWidget* anchor, const QString& title, const QString& text,
                              std::optional<Callout::Action> action, std::vector<Callout::Outlined> outlined) {
    // A shortcut (Calculate metrics' key) works from every tab: the answer is
    // said on the Videos tab, where its controls are.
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
    if (distorted_table_->rowCount() == 0) {
        // Nothing to check: the videos are added first.
        call_out(run_button_, app::tr("Add a test video first"),
                 app::tr("Add the videos to score against the reference."),
                 Callout::Action{app::tr("Add files"), [this] { on_add_distorted(); }}, {{add_files_button_}});
        return;
    }
    // The tick boxes, the first column's cells from the first row to the
    // last that is seen.
    const auto boxes = [this] {
        QRect area;
        for (int row = 0; row < distorted_table_->rowCount(); ++row) {
            area |= distorted_table_->visualRect(distorted_table_->model()->index(row, col_check));
        }
        return area;
    };
    call_out(run_button_, app::tr("No test video is checked"),
             app::tr("Check the videos to calculate, in the first column."),
             Callout::Action{app::tr("Check all"), [this] { check_all_rows(); }},
             {{distorted_table_->viewport(), boxes}});
}

void MainWindow::check_all_rows() {
    if (run_active_) {
        return;  // the ticks are the run's
    }
    for (int row = 0; row < distorted_table_->rowCount(); ++row) {
        distorted_table_->item(row, col_check)->setCheckState(Qt::Checked);
    }
}

void MainWindow::call_for_metrics(int row) {
    // The video named as the table names it, without its extension (the
    // title says "has no metrics chosen" of it); its row edged, wherever it
    // is by the time the edge is drawn.
    const std::shared_ptr<RowData>& row_data = rows_[static_cast<std::size_t>(row)];
    const QString name = QFileInfo(distorted_table_->item(row, col_path)->text()).completeBaseName();
    const auto row_area = [this, video = std::weak_ptr<RowData>(row_data)] {
        const std::shared_ptr<RowData> held = video.lock();
        const std::optional<int> at = held ? row_index_of(held.get()) : std::nullopt;
        if (!at) {
            return QRect();
        }
        const QRect cell = distorted_table_->visualRect(distorted_table_->model()->index(*at, col_check));
        return QRect(0, cell.top(), distorted_table_->viewport()->width(), cell.height());
    };
    call_out(run_button_, app::tr("{name} has no metrics chosen", {{"name", name}}),
             app::tr("Choose its metrics, or uncheck it to calculate the others."),
             Callout::Action{app::tr("Add/remove metrics"), [this] { metrics_button_->click(); }},
             {{distorted_table_->viewport(), row_area}});
}

// Nothing to run: each of the `checked` rows (`count` of them) has every
// metric asked for. Their scores are what was asked for: on the graph.
void MainWindow::show_already_scored(const std::vector<int>& checked, long long count) {
    notify_info(ntr("The {count} checked video already has all requested metrics -- nothing to run.",
                    "All {count} checked videos already have all requested metrics -- nothing to run.", count),
                note_from::run);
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

// The jobs for `rows`, and each job's row in `job_rows`. Nothing when the
// run is not to start: a video is still being read, or the user does not
// want to go on without the rows that cannot be compared.
std::optional<std::vector<VmafJob>> MainWindow::plan_jobs(const std::vector<int>& rows,
                                                          std::vector<std::shared_ptr<RowData>>& job_rows) {
    std::vector<VmafJob> jobs;
    std::vector<std::pair<std::shared_ptr<RowData>, QString>> skipped;  // cannot be compared, and why
    for (const int row : rows) {
        const std::shared_ptr<RowData>& row_data = rows_[static_cast<std::size_t>(row)];
        if (!row_data->video_info) {
            // A run waits for the videos still being read (wait_for_reads):
            // one now is one the developers' faked run (main_window_dev.cpp)
            // asked for before it was read.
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

// The job that calculates what `row_data` asks for and has not got (its
// video read); or why the two videos cannot be compared as asked.
std::variant<VmafJob, QString> MainWindow::job_for(const RowData& row_data) const {
    // Lined up by content and found not to line up from the start: what was found, not "Durations do not match".
    if (const QString refused = alignment_refusal(row_data); !refused.isEmpty()) {
        return refused;
    }
    const VideoInfo& info = *row_data.video_info;
    const std::vector<std::string> metric_keys = requested_metrics(row_data);
    const PerceptualBackends& backends = automatic_perceptual_backends;
    VmafOptions options = row_data.options;
    options.vvc_on_gpu = settings_.vvc_decode_on_gpu;  // Settings' VVC decoder, as the run starts
    try {
        PairSetup setup = pair_setup(*rows_.reference(), info, options_for_metrics(std::move(options), metric_keys),
                                     ffmpeg_->tools().ffmpeg.path);
        // Answered before the run (wait_for_gpu_checks): no probe waited for here.
        return pair_job(*rows_.reference(), info, std::move(setup), metric_keys, backends, row_data.cvvdp,
                        row_data.completed_run ? std::optional(row_data.completed_run->result) : std::nullopt,
                        kept_saved_scores(row_data), row_data.path);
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

// The run's state, made anew for the `checked` rows, of which `job_rows`
// are run and `already_scored` are skipped; the window set for a run.
void MainWindow::begin_run(const std::vector<int>& checked, std::vector<std::shared_ptr<RowData>> job_rows,
                           long long already_scored) {
    run_book_.start(std::move(job_rows), rows_at(checked), static_cast<int>(already_scored), clock_(),
                    utc_text(std::chrono::system_clock::now()));
    auto_export_waiting_.clear();
    for (const WindowRun::Job& job : run_book_.jobs()) {
        set_row_status(*row_index_of(job.row.get()), RowState::queued);
    }
    run_lines_ = RunLines();
    job_lines_.clear();
    run_hold_ = RunHold::none;
    counting_saved_ = false;
    run_tick_timer_->start();
    run_badge_.start();
    set_run_ui_active(true);
    update_run_status();  // the counts, the skipped included, before any video starts
    pause_button_->setChecked(false);
    pause_button_->setText(app::tr("Pause"));
}

// Runs `jobs`, run_book_'s in order, on a ComparisonRun (comparison_run.h),
// the rules the command line runs by. Its events come from its threads, and
// are posted to the window's, each thread's in the order it told them; its
// end comes last, once its saves are written.
void MainWindow::start_run(std::vector<VmafJob> jobs) {
    // A faked run (the developers' tools: main_window_dev.cpp) only this once.
    const FakeRun fake = std::exchange(fake_run_, FakeRun::none);
    dev_fake_run_active_ = fake != FakeRun::none;
    RunRequest request;
    for (std::size_t job = 0; job < jobs.size(); ++job) {
        run_book_.set_save(job, save_target_of(*run_book_.jobs()[job].row));
        request.jobs.push_back({std::move(jobs[job]), run_book_.jobs()[job].save});
    }
    for (const WindowRun::SavedRow& saved : run_book_.saved_rows()) {
        // A copy: the window updates a row's result in place (a bit rate
        // sampled, a file read again) while the run's thread reads it.
        request.saved.push_back({std::make_shared<const ComparisonResult>(saved.counted->result),
                                 resave_target_of(*saved.row, *saved.counted)});
    }
    request.more_gpu_metrics_at_once = settings_.more_gpu_metrics_at_once;
    // The counts files state, always; whole files read only when asked.
    request.read_whole_files = settings_.check_frame_counts;
    // A part scored is rated by its own bitrate (KI-31): the test video's packets, from and to the saved
    // bitrate the Bitrate Viewer keeps.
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
    // Saved under the videos and settings the video starts with, never the
    // reference chosen by the time it ends; and under the row's real file,
    // whose size and time notice a file replaced. The planes calculated with
    // their metrics, shown or not (plan_tasks), saved with them: showing them
    // later needs no run.
    const VideoInfo& distorted = row_data.options.resample_test ? *rows_.reference() : *row_data.video_info;
    if (rows_.reference()->is_raw_stream() || distorted.format_name == "rawvideo") {
        // The saved scores know a reference by its file, not by the frame
        // rate it was read at, and a raw YUV file not by its size and format.
        return std::nullopt;
    }
    AnalysisRequest request = analysis_request_of(row_data, true);
    return SaveTarget{cache_folder(), row_data.identity_path(), std::move(request.recipe),
                      platform::path_text(row_data.path.stem()), std::move(request.metrics)};
}

std::optional<SaveTarget> MainWindow::resave_target_of(const RowData& row_data, const CompletedRun& run) const {
    // Never the row's own scores kept beside the saved ones (on_cache_result):
    // they were made under another request, and saving them here would have
    // them answer this one.
    std::optional<SaveTarget> target = save_target_of(row_data);
    if (target) {
        std::erase_if(target->metrics,
                      [&run](const MetricRequestSpec& spec) { return !contains(run.saved_keys, spec.key); });
    }
    return target;
}

// A run of the saved rows' frames alone, the `checked` rows all scored: the
// window set for a run, its rows locked on Saved Results, with no queue,
// record, badge or notification. Pause stays greyed: Cancel ends it, and
// what it counted is kept.
void MainWindow::start_count_run(const std::vector<int>& checked) {
    run_book_.start_count(rows_at(checked));
    counting_saved_ = false;
    run_hold_ = RunHold::none;
    status_before_count_run_ = status_label_->full_text();
    set_run_ui_active(true);
    pause_button_->setEnabled(false);
    start_run({});
}

// The count run's end: the window as before it, and, unless it was
// cancelled, the rows' scores on the graph as when nothing is to run.
void MainWindow::end_count_run() {
    run_book_.end_count();
    run_hold_ = RunHold::none;
    set_run_ui_active(false);
    show_status(status_before_count_run_);
    if (run_book_.cancelled()) {
        return;
    }
    std::vector<int> rows;  // those removed during the run left out
    for (const std::shared_ptr<RowData>& row_data : run_book_.checked()) {
        if (const std::optional<int> row = row_index_of(row_data.get())) {
            rows.push_back(*row);
        }
    }
    if (!rows.empty()) {
        show_already_scored(rows, static_cast<long long>(rows.size()));
    }
}

void MainWindow::on_run_event(const RunEvent& event) {
    using namespace run_events;
    std::visit(
        [this]<typename Event>(const Event& told) {
            if constexpr (std::is_same_v<Event, JobStarted>) {
                on_job_started(static_cast<int>(told.job));
            } else if constexpr (std::is_same_v<Event, JobProgress>) {
                on_task_progress(static_cast<int>(told.job), told.tasks);
            } else if constexpr (std::is_same_v<Event, JobScores>) {
                on_job_scores(told);
            } else if constexpr (std::is_same_v<Event, JobFailed>) {
                on_job_failed(static_cast<int>(told.job), QString::fromStdString(told.message),
                              QString::fromStdString(told.stderr_tail));
            } else if constexpr (std::is_same_v<Event, JobFacts>) {
                run_book_.set_facts(told.job, told.facts);  // just before its result
            } else if constexpr (std::is_same_v<Event, ScoresSaved>) {
                on_scores_saved(told.job, told.folder);
            } else if constexpr (std::is_same_v<Event, SaveFailed>) {
                const QString what =
                    QStringLiteral("cache %1").arg(QString::fromStdString(run_book_.jobs()[told.job].save->label));
                notify_failed(app::tr("Could not {description}: {error}",
                                      {{"description", what}, {"error", QString::fromStdString(told.error)}}),
                              {}, note_from::run);
            } else if constexpr (std::is_same_v<Event, RunCancelled>) {
                run_book_.note_cancelled();
            } else if constexpr (std::is_same_v<Event, CountingSaved>) {
                on_counting_saved(told.count);
            } else if constexpr (std::is_same_v<Event, SavedCounted>) {
                on_saved_counted(told);
            } else {
                static_assert(std::is_same_v<Event, JobTimedOut>);  // the window sets no --video-timeout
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

// The run counts its saved rows' frames now, its jobs ended: said on the
// status line until it ends, unless it is being cancelled (or, while it is
// paused, once it resumes).
void MainWindow::on_counting_saved(std::size_t count) {
    counting_saved_ = true;
    if (run_hold_ == RunHold::message) {
        return;  // Canceling...
    }
    run_hold_message_ =
        ntr("Counting the frames of the {count} video scored already\xE2\x80\xA6",
            "Counting the frames of the {count} videos scored already\xE2\x80\xA6", static_cast<long long>(count));
    if (run_hold_ == RunHold::none) {
        run_hold_ = RunHold::message;
        show_status(run_hold_message_);
    }
}

// A saved row's frames counted: its result takes the counts, on its row and
// the graph, unless the row has another result by now or is gone.
void MainWindow::on_saved_counted(const run_events::SavedCounted& counted) {
    const WindowRun::SavedRow& saved = run_book_.saved_rows()[counted.saved];
    const std::optional<int> row = row_index_of(saved.row.get());
    if (!row || saved.row->completed_run != saved.counted) {
        return;
    }
    // A copy, not the result edited: the graph and the run hold this one.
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
    // Its folder locked on Saved Results for the rest of the run, as its
    // settings at the end may have found another than those at the start
    // (set_run_ui_active). The run is on until its saves are written.
    saved_results_panel_->add_run_folders({folder}, false);
    // Its test stream, for a remux of it to keep these scores (with
    // Settings' "Recognize scored test videos even after they're remuxed"): read apart from the
    // writes, which it would hold up, and after the run.
    if (settings_.recognise_test_remuxes) {
        const SaveTarget& save = *run_book_.jobs()[job].save;
        stream_records_->add(save.folder, save.test);
    }
}

bool MainWindow::confirm_skipping(const std::vector<std::pair<std::shared_ptr<RowData>, QString>>& skipped,
                                  bool others) {
    // Names, all at once, every ticked video that cannot be compared with the
    // reference and why, and asks whether to calculate the rest. Each such
    // video is marked failed with its reason. Don't stop the whole run at the
    // first such video: the videos that can be compared are then not
    // calculated, and the next problem shows only on the next try.
    QStringList listed;
    for (const auto& [row_data, why] : skipped) {
        if (const std::optional<int> row = row_index_of(row_data.get())) {
            set_row_status(*row, RowState::failed, why);
        }
        listed.append("• " + name_of(row_data->path) + ": " + tr_message(why));
    }
    const QString text = app::tr("Cannot be compared with the reference:") + "\n\n" + listed.join("\n");
    if (!others) {
        // Nothing to calculate: a warning on Calculate metrics' own line
        // (run_notice_), each video's reason in its row and, all at once,
        // the tooltip.
        // One video by its name: "1 ticked video" left it to be found.
        refused_note_ = skipped.size() == 1
                            ? app::tr("Nothing calculated: {name} cannot be compared with the reference.",
                                      {{"name", name_of(skipped.front().first->path)}})
                            : ntr("Nothing calculated: {count} ticked video cannot be compared with the reference.",
                                  "Nothing calculated: {count} ticked videos cannot be compared with the reference.",
                                  static_cast<long long>(skipped.size()));
        refused_note_tip_ = text;
        show_status(QString());
        show_footer_note();
        return false;
    }
    return dialogs_.ask(app::tr("Cannot compare"), text + "\n\n" + app::tr("Calculate the rest?"));
}

bool MainWindow::wait_for_gpu_checks(const std::vector<int>& checked) {
    // The GPU checks the rows' plans read (gpu_checks_for), waited for off
    // the window's thread. The app's default build's and VMAF's start with
    // the app, but take seconds, and waited for on it, a run asked for before
    // they were done would hold the window still until they were. A failure
    // of VMAF's check a minute old is checked again (stale_failure): it may
    // have passed, and kept, the plan would send VMAF to the CPU for as long
    // as the window stays open.
    const PerceptualBackends& backends = automatic_perceptual_backends;
    GpuChecks checks;
    for (const int row : checked) {
        const RowData& row_data = *rows_[static_cast<std::size_t>(row)];
        add(checks, gpu_checks_for(row_data.options, requested_metrics(row_data), backends));
    }
    if (gpu_checks_ready(checks)) {
        if (checks.gpu_kind) {
            // Beside the run's planning: what its first GPU task would wait for (prepare_gpu_memory_reads).
            (void)QtConcurrent::run([] { prepare_gpu_memory_reads(); });
        }
        return false;
    }
    if (gpu_check_watcher_ == nullptr) {
        // Meanwhile Run waits, and Cancel drops the run asked for.
        show_waiting_to_run(app::tr("Checking the GPU before the run\xE2\x80\xA6"));
        gpu_check_watcher_ = new QFutureWatcher<void>(this);
        connect(gpu_check_watcher_, &QFutureWatcher<void>::finished, this, [this] {
            stop_waiting_for_gpu_checks();
            on_run_clicked(false);
        });
        gpu_check_watcher_->setFuture(QtConcurrent::run([checks] { run_gpu_checks(checks); }));
    }
    return true;
}

void MainWindow::stop_waiting_for_gpu_checks() {
    // The run asked for waits no more: started now, cancelled or the window
    // closing. Run is usable again, and the status line says what it said
    // before, unless something has said more since (a run says its own).
    gpu_check_watcher_->disconnect(this);
    gpu_check_watcher_->deleteLater();
    gpu_check_watcher_ = nullptr;
    stop_showing_waiting_to_run(app::tr("Checking the GPU before the run\xE2\x80\xA6"));
}

bool MainWindow::confirm_long_cpu_perceptual(const std::vector<std::shared_ptr<RowData>>& job_rows) {
    // Asks before SSIMULACRA2 or Butteraugli on the CPU for a video over ten
    // minutes: where the video's Vship build can use no GPU. A 4K pair takes
    // about a third of a second on a 24-core CPU, many hours for a film. Only
    // metrics this run will calculate count.
    QStringList lines;
    for (const std::shared_ptr<RowData>& row_data : job_rows) {
        if (!row_data->video_info) {
            continue;
        }
        std::vector<std::string> calculated = requested_metrics(*row_data);
        std::erase_if(calculated, [reusable = reusable_metric_keys(*row_data)](const std::string& key) {
            return contains(reusable, key);
        });
        const std::optional<LongCpuRun> run =
            long_cpu_run(calculated, *rows_.reference(), *row_data->video_info, row_data->options);
        if (!run || vship_available(row_data->options.vship_build)) {
            continue;  // short, or on the GPU
        }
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
            app::tr("\n\nNo supported GPU was found, so they are calculated on the CPU: about 0.35 s per 4K frame for "
                    "both, and half that for SSIMULACRA2 alone, on a 24-core CPU, so a film takes many hours (the "
                    "estimates above assume a CPU like the one used to measure them). Set a range to score only a "
                    "part of the videos.\n\nCalculate anyway?");
    message.buttons = {{app::tr("Yes"), MessageButton::Role::plain}, {app::tr("No"), MessageButton::Role::primary}};
    message.default_button = 1;  // Enter doesn't start hours of work
    message.escape_button = 1;
    return dialogs_.message(message).button == 0;
}

void MainWindow::set_run_ui_active(bool active) {
    // Freezes every input that can change the meaning of a live job.
    run_active_ = active;
    if (active) {
        if (click_twice_ != nullptr) {
            click_twice_->disarm();  // Start over is frozen for the run
        }
        start_alignment_checks();  // the other rows' checks wait for the run's end
    } else {
        show_progress_badge();  // how the run ended (on_all_finished)
        refresh_length_note();  // the videos scored are compared already
    }
    // Saved Results' Delete, locked for the run's pairs' comparisons: the
    // run reads and saves their scores. The reference with each test video
    // run or counted, and with the file it decodes where that is another.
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
    graph_panel_->set_run_active(active);  // its hint, while nothing is scored
    if (active && rows_.reference()) {
        // And the folders the run reads and saves them in, found as its saves
        // will find them (recipe_directory): a file moved, renamed or copied
        // since it was scored is found by its content, in a folder whose
        // context.json names its old paths. Off the window's thread, as they
        // may read the videos, and on the writes' own, before the run's saves.
        // Every comparison is locked until they are known; if they cannot be
        // found, until the run ends.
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
    // A run has the disks to itself: a test stream being recorded is read
    // again after it, and a remux check under way gives way (its rows are
    // calculated).
    if (active) {
        stream_records_->pause();
        cancel_stream_check();
        end_stream_status();
    } else {
        stream_records_->resume();
    }
    // A run can take hours: the PC must not go to sleep under it. Released as
    // soon as the run ends.
    if (keep_awake()(active)) {
        logger.info(std::string("Keep-awake request ") + (active ? "held for the run" : "released"));
    }
    // The table itself stays live, so that the queue can be scrolled and
    // read while it runs. Nothing reachable through it can change a running
    // job: the metric tick boxes refuse edits (on_table_item_changed), and
    // each row's tick is read once, as the run starts.
    for (QWidget* widget : file_action_widgets_) {
        widget->setEnabled(!active);
    }
    repaint_row_marks();  // the remove marks, drawn locked with Remove selected
    // The same for what the table and the reference box take by hand:
    // dropped files, dragged rows, a typed path, a click to sort.
    distorted_table_->drops_allowed = !active;
    distorted_table_->setDragEnabled(!active);
    source_edit_->setReadOnly(active);
    options_panel_->setEnabled(!active && !panel_target_rows_.empty());
    // Settings stays open: only what the run uses is locked there, and the
    // panel says so.
    if (settings_panel_ != nullptr) {
        settings_panel_->set_run_active(active);
    }
    run_button_->setEnabled(!active);
    pause_button_->setEnabled(active);
    cancel_button_->setEnabled(active);
    if (!active) {
        add_listed_variants();  // a comparison being opened, held for the run
    }
}

void MainWindow::on_cancel_clicked() {
    if (run_waits_for_reads_) {
        stop_alignments(checked_rows());  // their checks too, started again at the next click
        stop_waiting_for_reads();         // nothing started yet: the run is not
        return;
    }
    if (gpu_check_watcher_ != nullptr) {
        stop_waiting_for_gpu_checks();  // nothing started yet: the run is not
        return;
    }
    if (run_waits_for_saved_scores_) {
        stop_waiting_for_saved_scores();  // likewise
        return;
    }
    if (run_ == nullptr) {
        return;
    }
    run_->cancel();
    if (!closing_) {
        run_hold_ = RunHold::message;
        run_hold_message_ = app::tr("Canceling...");
    }
    show_status(app::tr("Canceling..."));
}

void MainWindow::on_pause_clicked() {
    if (run_ == nullptr) {
        return;
    }
    if (pause_button_->isChecked()) {
        run_->pause();
        pause_button_->setText(app::tr("Resume"));
        run_book_.pause(clock_());
        run_hold_ = RunHold::paused;
    } else {
        run_->resume();
        pause_button_->setText(app::tr("Pause"));
        run_book_.resume(clock_());
        if (run_hold_ == RunHold::paused) {
            run_hold_ = counting_saved_ ? RunHold::message : RunHold::none;  // on_counting_saved's message
        }
    }
    redraw_job_lines();
    update_run_status();
}

void MainWindow::on_job_started(int index) {
    // Marks the row, and gives the video a line of its own.
    if (const std::optional<int> row = row_index_of(run_book_.job_row(index).get())) {
        set_row_status(*row, RowState::calculating);
    }
    run_book_.job_started(index);
    job_lines_.open(index, app::tr("{label} — starting…", {{"label", run_book_.job_label(index)}}));
    update_run_status();
}

void MainWindow::redraw_job_lines() {
    // Every video's line with figures, now: on Pause and Resume.
    for (const int index : job_lines_.indices()) {
        if (run_book_.progress().tasks.contains(index)) {
            render_job_progress(index);
        }
    }
}

void MainWindow::mark_job_over(int index) {
    // Takes a video out of the live figures and frees its line.
    run_book_.mark_over(index);
    run_lines_.lines_due.erase(index);
    run_lines_.line_shape.erase(index);
    run_lines_.line_parts.erase(index);
    job_lines_.close(index);
    update_run_status();
}

void MainWindow::update_run_status() {
    // How much is running, and for how long. There is no time left for the
    // whole queue: the videos' metrics run at very different speeds, in a
    // CPU queue and a GPU queue that overlap, and a video not started has no
    // speed of its own, so it would swing by minutes. Each video's own time
    // left is on its line. No video is named here: each running video has
    // its own line below, with its name.
    if (run_hold_ == RunHold::message) {
        show_status(run_hold_message_);
        show_progress_badge();  // its panel's elapsed time too, under the message
        return;
    }
    const int running = run_book_.videos_in_progress();
    if (run_hold_ != RunHold::paused && running == 0 && !(run_active_ && !run_book_.jobs().empty())) {
        return;
    }
    show_status(queue_line());
    show_progress_badge();
}

QString MainWindow::queue_line() const {
    const int running = run_book_.videos_in_progress();
    const std::optional<double> elapsed = run_book_.elapsed(clock_());
    const QString elapsed_text =
        elapsed ? "   ·   " + app::tr("Elapsed: {time}", {{"time", format_hms(*elapsed)}}) : QString();
    const QString summary = run_book_.summary(running) + elapsed_text;
    return run_hold_ == RunHold::paused ? app::tr("Paused   ·   ") + summary : summary;
}

namespace {

// A tooltip's paragraph in rich text, its lines kept as they are (the
// status line's wide gaps too).
QString tooltip_lines(const QStringList& lines, const QString& style = {}) {
    QStringList escaped;
    for (const QString& line : lines) {
        escaped.append(line.toHtmlEscaped());
    }
    return QStringLiteral("<p style=\"white-space:pre;%1\">%2</p>").arg(style, escaped.join(QStringLiteral("<br>")));
}

// A video's paragraph: its name in bold, and its lines under it, indented.
// Progress lines stay whole, as on the Videos tab; a failure's reason,
// which can name a path and how to fix it, wraps (at about 80 characters,
// ProgressPanel).
QString tooltip_video(const QString& name, const QStringList& lines, bool wrap = false) {
    QString html = QStringLiteral("<p style=\"white-space:pre; margin-bottom:0\"><b>%1</b></p>").arg(name.toHtmlEscaped());
    for (const QString& line : lines) {
        html += QStringLiteral("<p style=\"margin:0 0 0 16px;%1\">%2</p>")
                    .arg(wrap ? QString() : QStringLiteral(" white-space:pre;"),
                         line.toHtmlEscaped().replace('\n', QStringLiteral("<br>")));
    }
    return html;
}

}  // namespace

QString MainWindow::running_tooltip() const {
    // While the status line says something else (the counting of the saved
    // rows' frames at the end, Canceling...): that, then the queue's line.
    QString html = run_hold_ == RunHold::message ? tooltip_lines({run_hold_message_, queue_line()})
                                                 : tooltip_lines({queue_line()});
    for (const int index : run_book_.progress().running) {  // in the order they started
        if (run_book_.over(index)) {
            continue;
        }
        const auto parts = run_lines_.line_parts.find(index);
        html += tooltip_video(run_book_.job_label(index),
                              parts != run_lines_.line_parts.end() ? parts->second : QStringList());
    }
    return html;
}

QString MainWindow::ended_tooltip() const {
    // Made once, as the run ends: its elapsed time would grow after it.
    QString html = tooltip_lines({run_end_message() + "  " + run_book_.summary(0)});
    for (const WindowRun::Job& job : run_book_.jobs()) {
        const std::shared_ptr<RowData>& row_data = job.row;
        if (!row_index_of(row_data.get())) {
            continue;  // removed during the run
        }
        QStringList lines;
        if (row_data->analysis_status == RowState::failed) {
            lines.append(tr_message(row_data->status_detail.section("\n\n", 0, 0)));  // the video's reason
        } else if (row_data->analysis_status == RowState::partly_failed) {
            for (const MetricDefinition* shown : shown_metrics()) {
                const MetricDefinition& metric = *shown;
                if (metric.is_plane()) {
                    continue;  // a plane fails with its metric, which says so
                }
                const auto why = row_data->metric_failures.find(std::string(metric.key));
                if (why != row_data->metric_failures.end()) {
                    lines.append(app::tr("{metrics} failed: {error}",
                                         {{"metrics", qt_text(metric.label)}, {"error", tr_message(why->second)}}));
                }
            }
        }
        if (!lines.isEmpty()) {
            html += tooltip_video(text_of(row_data->path.stem()), lines, true);
        }
    }
    return html;
}

RunTicks MainWindow::run_ticks() const {
    // Each ticked row by its identity: its data, and its file, so that a
    // row made where a removed one was is not taken for it.
    RunTicks ticks;
    for (const int row : checked_rows()) {
        if (row >= static_cast<int>(rows_.size())) {
            continue;  // a row still being built
        }
        const RowData& row_data = *rows_[static_cast<std::size_t>(row)];
        ticks.emplace_back(
            std::to_string(reinterpret_cast<std::uintptr_t>(&row_data)) + "|" + row_data.path.generic_string(),
            requested_metrics(row_data));
    }
    return ticks;
}

RunTicks MainWindow::listed_ticks(RunTicks ticks) {
    // The metrics as Add/remove metrics counts them: a plane (Y, U, V of a
    // YUV metric) comes with its metric, not as one of its own.
    for (auto& [row, keys] : ticks) {
        std::erase_if(keys, [](const std::string& key) { return metric_definition(key).is_plane(); });
    }
    return ticks;
}

void MainWindow::check_ticks_soon() {
    // Only Done and Cancelled look, once per burst of table changes (a load
    // changes many cells): when the window is next idle.
    const RunBadge::Phase phase = run_badge_.phase();
    if (ticks_check_due_ || run_active_ || (phase != RunBadge::Phase::done && phase != RunBadge::Phase::cancelled)) {
        return;
    }
    ticks_check_due_ = true;
    QTimer::singleShot(0, this, [this] {
        ticks_check_due_ = false;
        if (!run_active_ && run_badge_.ticks_now(run_ticks())) {
            show_progress_badge();
        }
    });
}

void MainWindow::show_progress_badge() {
    if (title_buttons_ == nullptr) {
        return;
    }
    const RunBadge::Phase phase = run_badge_.phase();
    const bool running = phase == RunBadge::Phase::running;
    const bool ended = phase == RunBadge::Phase::done || phase == RunBadge::Phase::cancelled;
    const BadgeLook look = badge_look(phase, run_hold_ == RunHold::paused,
                                      running ? run_book_.counts()
                                      : ended ? run_badge_.ended_counts()
                                              : RunCounts{});
    // Ready's details are made here only when asked for (as the button's
    // panel is about to open) or as a run ends: not as ticks change.
    QString tooltip = running ? running_tooltip()
                      : ended ? run_badge_.ended_tooltip()
                              : tooltip_lines({ready_tooltip(listed_ticks(run_ticks()))});
    const QString click = look.tone == BadgeLook::Tone::error
                              ? ntr("Click to open the Videos tab: the failed video's row says more.",
                                    "Click to open the Videos tab: the failed videos' rows say more.",
                                    run_badge_.ended_counts().failed)
                              : app::tr("Click to open the Videos tab.");
    tooltip += tooltip_lines({click}, "color:" + theme::color("muted").name() + ";");
    using Tone = TitleButtons::Progress::Tone;
    const Tone tone = look.tone == BadgeLook::Tone::error   ? Tone::error
                      : look.tone == BadgeLook::Tone::muted ? Tone::muted
                                                            : Tone::normal;
    title_buttons_->set_progress({look.text, look.fraction, tooltip, look.state, tone});
}

QString MainWindow::run_end_message() const {
    // WindowRun::end_message, with the videos whose rows show a fallback.
    return run_book_.end_message(fallback_count(), clock_());
}

void MainWindow::on_task_progress(int index, std::vector<TaskSnapshot> tasks) {
    // Kept; the line is drawn again at once only when what it says apart
    // from its figures changes, and its figures on the next tick.
    if (run_book_.over(index)) {
        return;  // the video is over; its line is gone
    }
    run_book_.note_fallbacks(index, tasks);
    run_book_.pause_free_rates(index, tasks, clock_());
    LineShape shape = line_shape(tasks);
    run_book_.set_tasks(index, std::move(tasks));
    const auto known = run_lines_.line_shape.find(index);
    if (known == run_lines_.line_shape.end() || known->second != shape) {
        run_lines_.line_shape[index] = std::move(shape);
        render_job_progress(index);
        run_lines_.lines_due.erase(index);
    } else {
        run_lines_.lines_due.insert(index);
    }
}

QString MainWindow::with_fallbacks(int index, const QString& detail) const {
    // A finished video's row detail, with its fallbacks after it.
    const auto notes = run_book_.progress().fallbacks.find(index);
    if (notes == run_book_.progress().fallbacks.end()) {
        return detail;
    }
    QStringList lines{app::tr("Fallbacks:")};
    for (const std::string& note : notes->second) {
        lines.append("• " + tr_message(QString::fromStdString(note)));
    }
    return (detail.isEmpty() ? QString() : detail + "\n\n") + lines.join("\n");
}

int MainWindow::fallback_count() const {
    // The videos with a fallback and every score, whose rows show it, for
    // the run's end message: one that failed, wholly or partly, is counted as
    // that, and its row names the fallback too.
    return static_cast<int>(std::count_if(
        run_book_.progress().fallbacks.begin(), run_book_.progress().fallbacks.end(), [this](const auto& notes) {
            const RowData* row_data = run_book_.job_row(notes.first).get();
            const std::optional<RowState> state = row_data->analysis_status;
            return row_index_of(row_data) && state != RowState::failed && state != RowState::partly_failed &&
                   !(state && finished_not_shown(*state));
        }));
}

void MainWindow::on_run_tick() {
    // Once a second during a run: the lines with new figures, then the
    // status line (the time it has taken).
    for (const int index : std::exchange(run_lines_.lines_due, {})) {
        render_job_progress(index);
    }
    update_run_status();
}

void MainWindow::render_job_progress(int index) {
    // Draws a video's line from its tasks' latest state.
    const auto tasks = run_book_.progress().tasks.find(index);
    if (!job_lines_.has(index) || tasks == run_book_.progress().tasks.end() || tasks->second.empty()) {
        return;
    }
    const MetricLine line = metric_line(tasks->second, run_hold_ == RunHold::paused, window_wording());
    QStringList parts;
    for (const std::string& part : line.parts) {
        parts.append(qt_text(part));
    }
    run_lines_.line_parts[index] = parts;  // the progress button's panel: its metric groups, one a line
    if (!line.plans.empty()) {
        // A resolution test decodes only its source.
        const bool source_only = run_book_.job_row(index)->options.resample_test.has_value();
        parts.append(qt_text(decoder_text(line.plans, source_only, window_wording())));
    }
    // Metric names are not broken at their hyphens (MS-SSIM); the video's
    // name may be, a long one needing it.
    job_lines_.set(index, run_book_.job_label(index) + " — " + WrappingLabel::unhyphenated(parts.join("   ·   ")),
                   qt_text(line.tooltip));
}

std::optional<int> MainWindow::row_index_of(const RowData* row_data) const {
    // The table row a row's data is at now, or nothing if it was removed
    // during the run. Found by identity: two rows can hold equal data.
    for (int row = 0; row < static_cast<int>(rows_.size()); ++row) {
        if (rows_[static_cast<std::size_t>(row)].get() == row_data) {
            return row;
        }
    }
    return std::nullopt;
}

void MainWindow::on_result_updated(int index, const ComparisonResult& result) {
    // A video's result so far, saved and shown now: one of its tasks
    // finished while the rest runs on. Were it kept only once the whole video
    // was done, a Butteraugli score would wait hours for the video's VMAF,
    // and closing the app or a crash in between would lose it.
    if (run_book_.over(index)) {
        return;  // the video's own result has arrived: it is the one to show
    }
    on_job_finished(index, result, false);
}

std::optional<int> MainWindow::on_job_finished(int index, const ComparisonResult& result, bool final,
                                               const MetricFailures& failures) {
    // Shows a finished video's result, or with `final` false its result so
    // far (on_result_updated); the run saves it. Returns the row it was shown
    // on, or nothing when it was not: the row was removed, or the reference
    // or the row's settings changed since the video started.
    const auto job = static_cast<std::size_t>(index);
    const WindowRun::Job& started = run_book_.jobs()[job];
    RowData& row_data = *started.row;
    if (final) {
        mark_job_over(index);
        row_data.metric_failures.clear();
    }
    const std::optional<int> row = row_index_of(&row_data);
    if (!row) {
        return std::nullopt;  // the row was removed during the run: nothing to show the result in
    }
    const QString label = text_of(row_data.path.stem());
    // The packets' bitrate goes well with the scores, and costs much less
    // than they did: both files go to the Bitrate tab, which reads a file
    // once however many runs finish with it. A resolution test has no
    // second file.
    if (final) {
        std::vector<VideoInfo> bitrate_infos{result.source_info};
        if (!result.resample_target) {
            bitrate_infos.push_back(result.distorted_info);
        }
        for (VideoInfo& info : bitrate_infos) {
            rows_.take_current_rate(info);
        }
        bitrate_panel_->add_and_analyze(bitrate_infos);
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
        // The row's settings changed after the video started, so the result
        // does not match what the row says now: shown, it would be labelled
        // with settings it was not calculated with (its film grain too).
        if (final) {
            set_row_status(*row, RowState::for_previous_settings);
        }
        return std::nullopt;
    }
    const std::shared_ptr<CompletedRun> run = make_completed_run(row_data, result, label, final);
    rows_.take_current_rates(run->result);  // a rate sampled since the video started
    if (final) {
        run->facts = started.facts;  // sent just before the result
        run->record = run_book_.record();
    }
    row_data.completed_run = run;
    if (final) {
        row_data.analysis_status.reset();  // a result so far leaves the video in progress
        // Known before Settings' after-run export below, which exports a
        // video whose metrics failed in part (scored_video).
        for (const auto& [key, why] : failures) {
            row_data.metric_failures[key] = QString::fromStdString(why);
        }
    }
    if (row_data.options.resample_test) {
        set_resample_row_info(*row, *row_data.options.resample_test);  // the sizes, with the crop the run used
    } else {
        set_row_info(*row, run->result.distorted_info);  // its Scaling cell, with the crops the run used
    }
    if (final) {
        row_data.status_detail = with_fallbacks(index, scores_detail(run->result));
    }
    set_row_metrics(*row);
    // Straight onto the graph: a finished video is a line, and waiting for a
    // button to see it serves nobody.
    graph_panel_->add_run(graph_run_of(run));
    result_tabs_->sync_frame_compare();
    if (tabs_->currentIndex() == tab_worst_frames) {
        result_tabs_->sync_worst_frames();  // shown: its videos as they are scored (else as it opens)
    }
    if (final) {
        export_when_whole(row_data);  // Settings' export, when on: once its bitrate is read
    }
    return row;
}

// Locks `folders` on Saved Results while run `run` is on (`all`: every
// folder the run uses, found at its start): told from the writes' thread, so
// queued to the window's, and dropped once another run has started or none
// is on.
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

// The row's new run: `result` (`final`, or so far), labelled `label`, in
// place of the row's run before, whose line leaves the graph unless this
// continues it.
std::shared_ptr<CompletedRun> MainWindow::make_completed_run(const RowData& row_data, const ComparisonResult& result,
                                                             const QString& label, bool final) {
    const std::shared_ptr<CompletedRun> previous = row_data.completed_run;
    // The video's own result so far, before this piece: its line is updated.
    const bool continuing = previous && previous->partial;
    if (previous && !continuing && !graph_panel_->remove_by_identity(previous->graph_identity)) {
        graph_panel_->remove_by_path(row_data.path);
    }
    auto run = std::make_shared<CompletedRun>();
    run->result = result;
    run->label = label;
    run->partial = !final;
    if (continuing) {
        // The same line as the pieces before: its colour, and whether it was
        // hidden, stay as they were.
        run->graph_identity = previous->graph_identity;
    }
    if (previous) {
        // Scores the row was showing for metrics this run did not calculate
        // (unticked ones) stay shown, as the run's result holds only what it
        // calculated.
        const MetricResultSet& before = previous->result.metric_results;
        const std::vector<std::string> requested = requested_metrics(row_data);
        for (const std::string& key : before.keys()) {
            if (result.has_metric(key) || contains(requested, key)) {
                continue;
            }
            run->result.metric_results.copy_from(before, key);
        }
    }
    // The planes calculated with their metrics are saved (save_job_result);
    // shown only where their columns are.
    drop_hidden_planes(run->result.metric_results);
    return run;
}

void MainWindow::drop_hidden_planes(MetricResultSet& scores) const {
    std::vector<std::string> shown_planes;
    for (const std::string& key : scores.keys()) {
        if (const MetricDefinition* metric = find_metric(key); metric != nullptr && metric->is_plane() && metric_shown(key)) {
            shown_planes.push_back(key);
        }
    }
    drop_planes_not_in(scores, shown_planes);
}

QString MainWindow::scores_detail(const ComparisonResult& result) const {
    QStringList labels;
    for (const MetricDefinition* metric : shown_metrics()) {
        if (result.has_metric(std::string(metric->key))) {
            labels.append(qt_text(metric->label));
        }
    }
    const auto frames = static_cast<long long>(frame_scores_from_results(result.metric_results).frame.size());
    return ntr("{count} scored frame; metrics: ", "{count} scored frames; metrics: ", frames) + labels.join(", ");
}

void MainWindow::on_job_partially_failed(int index, const ComparisonResult& result, const QString& message,
                                         const QString& stderr_tail, const MetricFailures& failures) {
    // Some of a video's metrics failed and the others finished: the finished
    // scores are shown like any result, and the metrics that failed say so,
    // and why, in their own cells.
    run_book_.job_partly_failed();
    const std::optional<int> row = on_job_finished(index, result, true, failures);
    if (!row) {
        return;
    }
    set_row_status(*row, RowState::partly_failed,
                   with_fallbacks(index, stderr_tail.isEmpty() ? message : message + "\n\n" + stderr_tail));
    set_row_metrics(*row);
}

void MainWindow::on_job_failed(int index, const QString& message, const QString& stderr_tail) {
    run_book_.job_failed();  // first: mark_job_over shows the counts
    mark_job_over(index);
    if (run_book_.job_row(index)->cvvdp_display_of) {
        export_when_whole(*run_book_.job_row(index));  // a display that failed: its video's goes
    }
    const std::optional<int> row = row_index_of(run_book_.job_row(index).get());
    if (!row) {
        return;  // the row was removed during the run
    }
    rows_[static_cast<std::size_t>(*row)]->metric_failures.clear();  // the video's reason is every metric's
    set_row_status(*row, RowState::failed,
                   with_fallbacks(index, stderr_tail.isEmpty() ? message : message + "\n\n" + stderr_tail));
    set_row_metrics(*row);
}

void MainWindow::export_when_whole(const RowData& row_data) {
    if (!settings_.after_run_export) {
        return;
    }
    // The row whose entry holds `row_data`'s scores: its own, or the video's
    // it scores another display for.
    std::shared_ptr<RowData> owner;
    for (const std::shared_ptr<RowData>& candidate : rows_) {
        if (row_data.cvvdp_display_of ? !candidate->cvvdp_display_of && candidate->path == *row_data.cvvdp_display_of
                                      : candidate.get() == &row_data) {
            owner = candidate;
            break;
        }
    }
    // Its own video run and finished in this run (not a result left from
    // an earlier one): else its own end exports it, or nothing does.
    const std::optional<std::size_t> owner_job = run_book_.job_of(owner.get());
    if (!owner || !owner_job || !run_book_.over(static_cast<int>(*owner_job)) || !owner->completed_run ||
        owner->completed_run->partial || owner->completed_run->record != run_book_.record()) {
        return;
    }
    // Each display row of its in this run, still in the table, over:
    // finished or failed (mark_job_over).
    bool whole = true;
    for (std::size_t job = 0; job < run_book_.jobs().size(); ++job) {
        const RowData& job_row = *run_book_.jobs()[job].row;
        if (job_row.cvvdp_display_of && *job_row.cvvdp_display_of == owner->path && row_index_of(&job_row) &&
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

void MainWindow::on_all_finished() {
    // Ends the run: settles the rows it did not finish, says how it ended
    // (in the log too), and shows its results on Metric Graphs.
    std::set<const RowData*> not_started;  // by a cancelled run: its message says so (notify_run_end)
    for (const WindowRun::Job& job : run_book_.jobs()) {
        const std::shared_ptr<RowData>& row_data = job.row;
        const std::optional<int> row = row_index_of(row_data.get());
        if (!row || (row_data->analysis_status != RowState::calculating &&
                     row_data->analysis_status != RowState::queued)) {
            continue;
        }
        // A video the run never reached is as it was, not cancelled.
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
    complete_run_record();
    run_tick_timer_->stop();
    run_hold_ = RunHold::none;
    run_badge_.end(run_book_.cancelled(), run_book_.counts(), ended_tooltip(), run_ticks());
    set_run_ui_active(false);
    pause_button_->setChecked(false);
    pause_button_->setText(app::tr("Pause"));
    job_lines_.hide_all();
    // Under Calculate metrics, and on the run badge (its panel, seen from
    // any tab); not beside Export, whose notes are the other tabs' saves.
    show_status(run_end_message());
    {
        const InEnglish english;  // the log is always in English
        logger.info("Run status: " + run_end_message().toStdString());
    }
    // Every row ticked, those skipped as already scored too, so that the
    // graph shows all that was asked for; rows removed during the run left
    // out.
    std::vector<std::shared_ptr<CompletedRun>> finished;
    for (const std::shared_ptr<RowData>& row_data : run_book_.checked()) {
        if (row_data->completed_run && row_index_of(row_data.get())) {
            finished.push_back(row_data->completed_run);
        }
    }
    if (!finished.empty()) {
        // On the graph, the tab open left as it is: switching to Metric
        // Graphs as a run ended took the window from under whoever was
        // working in another tab (KI-42).
        result_tabs_->add_to_graph(finished);
    }
    if (defaults_changed_in_run_) {
        on_default_settings_changed();  // what Settings' defaults changed to during the run
    }
    // Videos whose display rows never finished (failed, cancelled): as they are.
    for (const std::shared_ptr<RowData>& waiting : std::exchange(auto_export_waiting_, {})) {
        if (row_index_of(waiting.get())) {
            window_exports_->export_automatically(*waiting);
        }
    }
    notify_run_end(not_started);
}

void MainWindow::notify_run_end(const std::set<const RowData*>& not_started) {
    if (dev_fake_run_active_) {
        return;  // a faked run (the developers' tools) tells no one
    }
    // The run as its message tells it: how it ended, how long it took, and
    // each test video asked for (rows removed during the run left out), by
    // the row's state, with its scores where it has them.
    const RunOutcome outcome = run_outcome(run_book_.cancelled(), run_book_.failed() + run_book_.partly_failed() > 0);
    const double seconds = run_book_.elapsed(clock_()).value_or(0.0);
    // A service on without its keys is said below (plan_notification).
    if (notification_skipped(settings_, outcome, seconds)) {
        return;
    }
    NotifiedRun run;
    run.outcome = outcome;
    run.outcome_text = (outcome == RunOutcome::cancelled                ? app::tr("Canceled")
                        : outcome == RunOutcome::finished_with_failures ? app::tr("Finished with failures")
                                                                        : app::tr("Finished"))
                           .toStdString();
    run.seconds = seconds;
    run.reference = QFileInfo(shown_source_path()).fileName().toStdString();
    run.finished_at = QLocale().toString(QDateTime::currentDateTime(), QLocale::ShortFormat).toStdString();
    run.app = "VideoMetricsLab " VML_VERSION;
    for (const std::shared_ptr<RowData>& row_data : run_book_.checked()) {
        if (!row_index_of(row_data.get())) {
            continue;
        }
        const RowState state = row_state(*row_data);
        NotifiedVideo video;
        const CompletedRun* completed = row_data->completed_run.get();
        video.name = completed != nullptr && !completed->label.isEmpty()
                         ? completed->label.toStdString()
                         : QString::fromStdU16String(row_data->path.filename().u16string()).toStdString();
        if (not_started.contains(row_data.get())) {
            // Scores it may have from before are not this run's.
            video.result = app::tr("Not started").toStdString();
            run.videos.push_back(std::move(video));
            continue;
        }
        QString result = row_state_shown(state);
        if (state == RowState::failed && !row_data->status_detail.isEmpty()) {
            result += ": " + row_data->status_detail.section('\n', 0, 0);
        }
        video.result = result.toStdString();
        video.failed = state == RowState::failed;
        video.scored = completed != nullptr && state != RowState::failed && state != RowState::cancelled;
        if (video.scored) {
            video.frames = completed->result.compared_frame_count;
            video.metrics = notified_metrics(completed->result, settings_.metric_order);
        }
        run.videos.push_back(std::move(video));
    }
    const NotificationPlan plan =
        plan_notification(settings_, run, QDateTime::currentDateTimeUtc().toString(Qt::ISODate).toStdString());
    if (const QStringList problems = notification_problems(plan); !problems.isEmpty()) {
        notify_failed(problems.join(' '), {}, note_from::notifications);
        const InEnglish english;  // the log is always in English
        for (const QString& problem : notification_problems(plan)) {
            logger.warning("Notification not sent: " + problem.toStdString());
        }
    }
    if (plan.requests.empty()) {
        return;
    }
    if (notifier_ == nullptr) {
        notifier_ = new Notifier(this);
        connect(notifier_, &Notifier::sent, this,
                [this](const QString& service, const QString& error, const QString& logged) {
            if (error.isEmpty()) {
                logger.info("Notification sent to " + service.toStdString());
                // Its earlier failure, if shown, is no longer so; the run's
                // own message stays in the status bar.
                export_indicator_->dismiss_from(note_from::notification(service));
                return;
            }
            notify_failed(app::tr("Couldn't send the notification to {service}: {error}",
                                  {{"service", service}, {"error", error}}),
                          {}, note_from::notification(service));
            logger.warning("Notification to " + service.toStdString() + " failed: " + logged.toStdString());
        });
    }
    notifier_->send(plan.requests);
}

void MainWindow::complete_run_record() {
    // The run's end, its length and pauses on the window's clock (a pause
    // still open as it ended too), and the machine with the FFmpeg it used.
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

void MainWindow::on_run_ended() {
    if (run_book_.counting_only()) {
        end_count_run();
    } else {
        on_all_finished();
    }
    run_book_.clear_saved_rows();
    counting_saved_ = false;
    run_.reset();  // its thread has told its end: joined at once
}

}  // namespace vml::app
