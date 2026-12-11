#include "window_run.h"

#include <QStringList>

#include <algorithm>

#include "i18n.h"
#include "window_helpers.h"
#include "vml/ffmpeg_run.h"
#include "vml/time_format.h"

namespace vml::app {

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
    progress_ = Progress();  // by the index of a job: nothing of the run before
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
        progress_.paused.clear();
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
    progress_.states.erase(index);
    progress_.paused.erase(index);
}

int WindowRun::videos_in_progress() const {
    return static_cast<int>(std::count_if(progress_.running.begin(), progress_.running.end(),
                                          [this](int index) { return !over(index); }));
}

RunCounts WindowRun::counts() const {
    // How far the queue has got: the mean of the run's videos, each alike. One that has not begun, or whose number of
    // frames is not known, counts as 0 until it ends.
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
    for (const auto& [index, told] : progress_.states) {
        counted += shown_state(index)->state.percent.value_or(0.0) / 100.0;
    }
    counts.fraction = std::clamp(counted / counts.total, 0.0, 1.0);
    return counts;
}

void WindowRun::set_state(int index, VideoState state, double now) {
    // Kept as the engine says them, and translated once, for the row: its lines say only that it starts over.
    for (const FallbackNote& note : state.fallbacks) {
        std::vector<BackupUsed>& backups = progress_.backups[index];
        if (std::find(backups.begin(), backups.end(), note.backup) == backups.end()) {
            backups.push_back(note.backup);
        }
    }
    progress_.states[index] = {std::move(state), elapsed(now).value_or(0.0)};
}

std::optional<VideoView> WindowRun::view(int index, double now) const {
    const Progress::Told* const told = shown_state(index);
    if (told == nullptr) {
        return std::nullopt;
    }
    const Hold hold = cancel_requested_ ? Hold::canceling : paused_since_ ? Hold::paused : Hold::none;
    return view_of(told->state, hold, elapsed(now).value_or(0.0) - told->at);
}

const WindowRun::Progress::Told* WindowRun::shown_state(int index) const {
    for (const std::map<int, Progress::Told>* states : {&progress_.paused, &progress_.states}) {
        if (const auto told = states->find(index); told != states->end()) {
            return &told->second;
        }
    }
    return nullptr;
}

QString WindowRun::summary(int running, std::optional<double> now) const {
    // The queue in counts, such as "3 videos: 1 done, 2 in progress, 0:00:05
    // elapsed", or "1 video in progress, 0:00:05 elapsed" while they all are.
    // "In progress", not "running": a video whose CPU metrics are done while
    // it waits for the GPU is in progress. Videos skipped because they were
    // already scored are counted too, because the message saying so at the
    // start is replaced within a second.
    // A cancelled run's videos it had started and not finished were
    // cancelled, and those it had not reached were never started, rather
    // than still waiting. A video the cancel cut short, what had finished
    // kept, is cancelled as soon as it is over (it is not in progress).
    const int total = static_cast<int>(jobs_.size());
    const int done = static_cast<int>(progress_.finished.size());
    const int cancelled =
        static_cast<int>(progress_.cut.size()) + (cancelled_ ? std::max(0, videos_in_progress() - running) : 0);
    const int waiting = std::max(0, total - done - running - cancelled);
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
    if (waiting > 0) {
        counts.append(cancelled_ ? app::tr("{count} not started", {{"count", waiting}})
                                 : app::tr("{count} waiting", {{"count", waiting}}));
    }
    QString summary = running == total
                          ? ntr("{count} video in progress", "{count} videos in progress", total)
                          : ntr("{count} video: {counts}", "{count} videos: {counts}", total,
                                {{"counts", counts.join(app::tr(", "))}});
    if (const std::optional<double> taken = now ? elapsed(*now) : std::nullopt) {
        summary += app::tr(", ") + app::tr("{time} elapsed", {{"time", format_hms(*taken)}});
    }
    return summary + skipped_text();
}

QString WindowRun::skipped_text() const {
    return skipped_ > 0 ? app::tr(" ({count} already scored, not recalculated)", {{"count", skipped_}}) : QString();
}

bool WindowRun::has_scores() const {
    return static_cast<int>(progress_.finished.size()) > failed_ ||
           std::any_of(progress_.cut.begin(), progress_.cut.end(), [this](int index) {
               const std::shared_ptr<const RunFacts>& facts = jobs_[static_cast<std::size_t>(index)].facts;
               return facts && std::any_of(facts->metrics.begin(), facts->metrics.end(), [](const auto& metric) {
                          return metric.second.status == metric_calculated;
                      });
           });
}

QString WindowRun::end_message(int backups, double now) const {
    // How the run ended and how long it took, such as "Finished in 2:29:51.
    // 1 video failed, some metrics failed for 1 video (hover over their names
    // for details)." A video with some metrics failed and the rest scored is
    // told apart from a failed video, and one scored whole with a backup
    // method apart from both.
    const QString took = QString::fromStdString(format_hms(elapsed(now).value_or(0.0)));
    if (cancelled_) {
        return app::tr("Canceled after {time}.", {{"time", took}}) + " " +
               (has_scores() ? app::tr("The finished scores were kept.") : app::tr("No scores were finished."));
    }
    const int named = failed_ + partly_failed_ + backups;
    if (named == 0) {
        return app::tr("Finished in {time}.", {{"time", took}});
    }
    if (failed_ == static_cast<int>(jobs_.size())) {
        return ntr("No scores: all metrics failed (hover over the name for why).",
                   "No scores: all metrics failed (hover over the names for why).", failed_);
    }
    QStringList issues;
    if (failed_ > 0) {
        issues.append(ntr("{count} video failed", "{count} videos failed", failed_));
    }
    if (partly_failed_ > 0) {
        issues.append(ntr("some metrics failed for {count} video", "some metrics failed for {count} videos",
                          partly_failed_));
    }
    if (backups > 0) {
        issues.append(
            ntr("{count} video needed a backup method", "{count} videos needed a backup method", backups));
    }
    QString listed = issues.join(app::tr(", "));
    listed[0] = listed[0].toUpper();  // it begins a sentence
    return app::tr("Finished in {time}. {issues} ({why}).",
                   {{"time", took},
                    {"issues", listed},
                    {"why", named == 1 ? app::tr("hover over its name for details")
                                       : app::tr("hover over their names for details")}});
}

QString WindowRun::end_details(int backups, double now) const {
    const auto total = static_cast<long long>(jobs_.size());
    const QString message = end_message(backups, now);
    if (cancelled_) {
        return total == 1 && skipped_ == 0 ? message : message + " " + app::tr("{counts}.", {{"counts", summary(0)}});
    }
    const QString videos = ntr("{count} video", "{count} videos", total) + skipped_text();
    return message + " " + app::tr("{counts}.", {{"counts", videos}});
}

QString WindowRun::job_label(int index) const {
    // The name a video is shown with: its file's, without the extension.
    if (index >= 0 && index < static_cast<int>(jobs_.size())) {
        return text_of(jobs_[static_cast<std::size_t>(index)].row->path.stem());
    }
    return app::tr("video {number}", {{"number", index + 1}});
}

}  // namespace vml::app
