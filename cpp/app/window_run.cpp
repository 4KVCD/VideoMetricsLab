#include "window_run.h"

#include <QStringList>

#include <algorithm>

#include "i18n.h"
#include "window_helpers.h"
#include "vml/ffmpeg_run.h"
#include "vml/time_format.h"

namespace vml::app {

namespace {

// A task's rate is its frames over the last ten seconds of the run's own
// clock, once two have passed (the Python app's _RATE_WINDOW_SECONDS and
// _RATE_MIN_SECONDS).
constexpr double rate_window_seconds = 10.0;
constexpr double rate_min_seconds = 2.0;

}  // namespace

void WindowRun::start(std::vector<std::shared_ptr<RowData>> job_rows, std::vector<std::shared_ptr<RowData>> checked,
                      int skipped, double now, std::string started_utc) {
    jobs_.clear();
    for (const std::shared_ptr<RowData>& row_data : job_rows) {
        jobs_.push_back(
            {.row = row_data, .options = row_data->options, .cvvdp = row_data->cvvdp, .save = {}, .facts = {}});
    }
    checked_ = std::move(checked);
    progress_ = Progress();
    failed_ = 0;
    partly_failed_ = 0;
    cancelled_ = false;
    cancel_requested_ = false;
    skipped_ = skipped;
    started_at_ = now;
    paused_total_ = 0;
    paused_since_.reset();
    record_ = std::make_shared<RunRecord>();
    record_->user_interface = UserInterface::window;
    record_->started_utc = std::move(started_utc);
}

void WindowRun::start_count(std::vector<std::shared_ptr<RowData>> checked) {
    counting_only_ = true;
    jobs_.clear();
    checked_ = std::move(checked);
    cancelled_ = false;
    cancel_requested_ = false;
}

void WindowRun::request_cancel() {
    if (!cancel_requested_) {
        fraction_at_cancel_ = counts().fraction;  // first: counts() freezes it once asked
        cancel_requested_ = true;
    }
}

bool WindowRun::cut_by_cancel(int index) const {
    const std::shared_ptr<const RunFacts>& facts = jobs_[static_cast<std::size_t>(index)].facts;
    return facts && std::any_of(facts->metrics.begin(), facts->metrics.end(),
                                [](const auto& metric) { return metric.second.status == metric_cancelled; });
}

std::optional<std::size_t> WindowRun::job_of(const RowData* row_data) const {
    const auto job =
        std::find_if(jobs_.begin(), jobs_.end(), [row_data](const Job& each) { return each.row.get() == row_data; });
    if (job == jobs_.end()) {
        return std::nullopt;
    }
    return static_cast<std::size_t>(job - jobs_.begin());
}

void WindowRun::resume(double now) {
    if (paused_since_) {
        paused_total_ += now - *paused_since_;
        paused_since_.reset();
    }
}

std::optional<double> WindowRun::elapsed(double now) const {
    // Seconds the run has been calculating: paused time left out.
    if (!started_at_) {
        return std::nullopt;
    }
    const double paused = paused_total_ + (paused_since_ ? now - *paused_since_ : 0.0);
    return std::max(0.0, now - *started_at_ - paused);
}

void WindowRun::complete_record(double now, std::string finished_utc, MachineFacts machine) {
    if (!record_ || !started_at_) {
        return;
    }
    record_->finished_utc = std::move(finished_utc);
    record_->wall_seconds = now - *started_at_;
    record_->paused_seconds = paused_total_ + (paused_since_ ? now - *paused_since_ : 0.0);
    record_->machine = std::move(machine);
}

void WindowRun::job_started(int index) {
    if (std::find(progress_.running.begin(), progress_.running.end(), index) == progress_.running.end()) {
        progress_.running.push_back(index);
    }
}

void WindowRun::mark_over(int index, bool cut) {
    (cut ? progress_.cut : progress_.finished).insert(index);
    progress_.tasks.erase(index);
}

int WindowRun::videos_in_progress() const {
    return static_cast<int>(std::count_if(progress_.running.begin(), progress_.running.end(),
                                          [this](int index) { return !over(index); }));
}

RunCounts WindowRun::counts() const {
    // How far the queue has got: each video counts alike, a video in
    // progress by its tasks' frames counted (a task done counts whole). Only
    // a rough measure, shown as a thin bar, as the status line explains.
    // Once Cancel is clicked, where it was then (request_cancel). A video
    // cut short by the cancel is not finished.
    RunCounts counts;
    counts.total = static_cast<int>(jobs_.size());
    counts.finished = static_cast<int>(progress_.finished.size());
    counts.failed = failed_ + partly_failed_;
    counts.in_progress = videos_in_progress();
    if (counts.total == 0) {
        return counts;
    }
    if (cancel_requested_) {
        counts.fraction = fraction_at_cancel_;
        return counts;
    }
    double counted = static_cast<double>(progress_.finished.size());
    for (const auto& [index, tasks] : progress_.tasks) {
        if (progress_.finished.contains(index) || tasks.empty()) {
            continue;
        }
        double sum = 0.0;
        for (const TaskSnapshot& task : tasks) {
            sum += task.state == TaskStatus::done ? 1.0
                   : task.total > 0
                       ? std::clamp(static_cast<double>(task.current) / static_cast<double>(task.total), 0.0, 1.0)
                       : 0.0;
        }
        counted += sum / static_cast<double>(tasks.size());
    }
    counts.fraction = std::clamp(counted / counts.total, 0.0, 1.0);
    return counts;
}

void WindowRun::note_fallbacks(int index, const std::vector<TaskSnapshot>& tasks) {
    // A task's status saying that a GPU route failed and its metrics went
    // elsewhere, or that the app's own decoder failed or refused a video and
    // the pass decodes it another way (fallback_note_code), kept for the
    // video's row: its line shows it only until the next step. Kept as the
    // engine says it, and translated once, for the row: the same status comes
    // with every progress report until the next.
    for (const TaskSnapshot& task : tasks) {
        if (!fallback_note_code(task.step.kind)) {
            continue;
        }
        std::string note = fallback_note(task.step.text);
        std::vector<std::string>& notes = progress_.fallbacks[index];
        if (std::find(notes.begin(), notes.end(), note) == notes.end()) {
            notes.push_back(std::move(note));
        }
    }
}

void WindowRun::pause_free_rates(int index, std::vector<TaskSnapshot>& tasks, double now) {
    // Each running task's recent rate: its frames over the run's own clock,
    // which leaves pauses out (elapsed), over the last ten seconds once there
    // are two. Don't use the rate the tasks report: it is an average from
    // their start (FFmpeg's own fps, and Vship's passes') that counts pauses:
    // after a 4-second pause it reads about half the speed, and takes most of
    // the task to recover. A pass of a GPU task, or a retry that counts again
    // from the start, is measured afresh.
    const std::optional<double> run_now = elapsed(now);
    if (!run_now) {
        return;
    }
    // Keyed by the snapshot's place: a video's snapshots are listed in its plan's order (JobRun::snapshots).
    for (std::size_t place = 0; place < tasks.size(); ++place) {
        TaskSnapshot& task = tasks[place];
        if (task.state != TaskStatus::running) {
            continue;
        }
        auto& samples = progress_.rate_samples[{index, place, task.phase ? (*task.phase)[0] : 0}];
        if (!samples.empty() && task.current < samples.back().second) {
            samples.clear();  // counting again from the start: a retry
        }
        samples.emplace_back(*run_now, task.current);
        while (samples.size() > 2 && *run_now - samples[1].first >= rate_window_seconds) {
            samples.pop_front();
        }
        const auto [since, then] = samples.front();
        if (*run_now - since >= rate_min_seconds && task.current > then) {
            task.fps = static_cast<double>(task.current - then) / (*run_now - since);
        }
    }
}

QString WindowRun::summary(int running) const {
    // The queue in counts, such as "3 videos: 1 done, 2 in progress". "In
    // progress", not "running": a video whose CPU metrics are done while it
    // waits for the GPU is in progress. Videos skipped because they were
    // already scored are counted too, because the message saying so at the
    // start is replaced within a second.
    // A cancelled run's videos it had started and not finished were
    // cancelled, and those it had not reached were never started, rather
    // than still queued. A video the cancel cut short, what had finished
    // kept, is cancelled as soon as it is over (it is not in progress).
    const int total = static_cast<int>(jobs_.size());
    const int done = static_cast<int>(progress_.finished.size());
    const int cancelled =
        static_cast<int>(progress_.cut.size()) + (cancelled_ ? std::max(0, videos_in_progress() - running) : 0);
    const int queued = std::max(0, total - done - running - cancelled);
    // Failures as they happen: otherwise a video that failed would leave the
    // lines below and count as done until the run's end message said so.
    QStringList failures;
    if (failed_ > 0) {
        failures.append(app::tr("{count} failed", {{"count", failed_}}));
    }
    if (partly_failed_ > 0) {
        failures.append(app::tr("{count} with failed metrics", {{"count", partly_failed_}}));
    }
    QStringList counts;
    if (done > 0) {
        counts.append(app::tr("{count} done", {{"count", done}}) +
                      (failures.isEmpty() ? QString() : " (" + failures.join(app::tr(", ")) + ")"));
    }
    if (running > 0) {
        counts.append(app::tr("{count} in progress", {{"count", running}}));
    }
    if (cancelled > 0) {
        counts.append(app::tr("{count} canceled", {{"count", cancelled}}));
    }
    if (queued > 0) {
        counts.append(cancelled_ ? app::tr("{count} not started", {{"count", queued}})
                                 : app::tr("{count} queued", {{"count", queued}}));
    }
    QString summary =
        ntr("{count} video: {counts}", "{count} videos: {counts}", total, {{"counts", counts.join(app::tr(", "))}});
    if (skipped_ > 0) {
        summary += app::tr(" ({count} already scored, not recalculated)", {{"count", skipped_}});
    }
    return summary;
}

QString WindowRun::end_message(int fallbacks, double now) const {
    // How the run ended and how long it took, such as "Finished in 2:29:51:
    // 1 video failed, 1 with some metrics failed (hover over their names for
    // why)." A video with some metrics failed and the rest scored is counted
    // apart from a failed video, and one scored whole with a fallback
    // apart from both.
    const std::optional<double> took_seconds = elapsed(now);
    const QString took = took_seconds ? QString::fromStdString(format_hms(*took_seconds)) : QString();
    if (cancelled_) {
        return took_seconds ? app::tr("Canceled after {time}.", {{"time", took}}) : app::tr("Canceled.");
    }
    QStringList issues;
    if (failed_ > 0) {
        issues.append(ntr("{count} video failed", "{count} videos failed", failed_));
    }
    if (partly_failed_ > 0) {
        issues.append(app::tr("{count} with some metrics failed", {{"count", partly_failed_}}));
    }
    if (fallbacks > 0) {
        issues.append(app::tr("{count} with a fallback", {{"count", fallbacks}}));
    }
    if (issues.isEmpty()) {
        return took_seconds ? app::tr("Done in {time}.", {{"time", took}}) : app::tr("Done.");
    }
    const QString why = failed_ + partly_failed_ + fallbacks == 1 ? app::tr("hover over its name for why")
                                                                  : app::tr("hover over their names for why");
    const QString listed = issues.join(app::tr(", "));
    if (!took_seconds) {
        return app::tr("Finished: {issues} ({why}).", {{"issues", listed}, {"why", why}});
    }
    return app::tr("Finished in {time}: {issues} ({why}).", {{"time", took}, {"issues", listed}, {"why", why}});
}

QString WindowRun::job_label(int index) const {
    // The name a video is shown with: its file's, without the extension.
    if (index >= 0 && index < static_cast<int>(jobs_.size())) {
        return text_of(jobs_[static_cast<std::size_t>(index)].row->path.stem());
    }
    return app::tr("video {number}", {{"number", index + 1}});
}

}  // namespace vml::app
