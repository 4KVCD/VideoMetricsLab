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
    progress_ = Progress();  // clear previous run's job progress
    checked_ = std::move(checked);
    cancelled_ = false;
    cancel_requested_ = false;
}

void WindowRun::request_cancel() {
    if (!cancel_requested_) {
        fraction_at_cancel_ = counts().fraction;  // snapshot before setting cancel_requested_
        cancel_requested_ = true;
    }
}

bool WindowRun::was_cancelled(int index) const {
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
    // Active scoring duration in seconds (excluding paused intervals).
    if (!started_at_) {
        return std::nullopt;
    }
    // Status, tooltip, log and notification can be built on different seconds.
    if (record_ && record_->wall_seconds) {
        return std::max(0.0, *record_->wall_seconds - record_->paused_seconds.value_or(0.0));
    }
    const double paused = paused_total_ + (paused_since_ ? now - *paused_since_ : 0.0);
    return std::max(0.0, now - *started_at_ - paused);
}

void WindowRun::complete_record(double now, std::string finished_utc, MachineFacts machine) {
    if (!record_ || !started_at_) {
        return;
    }
    // A cancellation can arrive before the last scores. Only once the worker
    // has ended do we know which started jobs had no terminal score event.
    if (cancelled_) {
        progress_.cut.insert(progress_.running.begin(), progress_.running.end());
        progress_.running.clear();
        progress_.states.clear();
        progress_.paused.clear();
    }
    record_->finished_utc = std::move(finished_utc);
    record_->wall_seconds = now - *started_at_;
    record_->paused_seconds = paused_total_ + (paused_since_ ? now - *paused_since_ : 0.0);
    record_->machine = std::move(machine);
}

bool WindowRun::job_started(int index) {
    auto& active = progress_.running;
    if (over(index) || std::find(active.begin(), active.end(), index) != active.end()) return false;
    active.push_back(index);
    return true;
}

void WindowRun::mark_finished(int index, bool cut) {
    if (over(index)) return;
    std::erase(progress_.running, index);
    (cut ? progress_.cut : progress_.finished).insert(index);
    progress_.states.erase(index);
    progress_.paused.erase(index);
}

int WindowRun::videos_in_progress() const { return static_cast<int>(progress_.running.size()); }

RunCounts WindowRun::counts() const {
    // Average progress across all jobs (unstarted or unknown-length videos
    // count as 0 until finished). Frozen at `fraction_at_cancel_` once Cancel
    // is requested; cancelled-partial (`cut`) jobs are not counted as finished.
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
    for (const auto& [index, told] : shown_states()) {
        counted += told.state.percent.value_or(0.0) / 100.0;
    }
    counts.fraction = std::clamp(counted / counts.total, 0.0, 1.0);
    return counts;
}

bool WindowRun::set_state(int index, VideoState state, double now) {
    if (over(index)) return false;
    // Deduplicate fallback notes per job for row tooltips and the end summary.
    for (const FallbackNote& note : state.fallbacks) {
        std::vector<BackupUsed>& backups = progress_.backups[index];
        if (std::find(backups.begin(), backups.end(), note.backup) == backups.end()) {
            backups.push_back(note.backup);
        }
    }
    progress_.states[index] = {std::move(state), elapsed(now).value_or(0.0)};
    return true;
}

std::optional<VideoView> WindowRun::view(int index, double now) const {
    const Hold hold = cancel_requested_ ? Hold::canceling : paused_since_ ? Hold::paused : Hold::none;
    const auto& states = shown_states();
    if (const auto found = states.find(index); found != states.end()) {
        return view_of(found->second.state, hold, elapsed(now).value_or(0.0) - found->second.at);
    }
    // Pause may precede the first progress message. Keep the status visible
    // but the figures unknown, even if live updates arrive while paused.
    const auto& active = progress_.running;
    if (hold != Hold::none && std::find(active.begin(), active.end(), index) != active.end()) {
        return view_of(VideoState{}, hold, 0.0);
    }
    return std::nullopt;
}

QString WindowRun::summary(int running, std::optional<double> now) const {
    // Formats queue counts (e.g. "3 videos: 1 done, 2 in progress, 0:00:05 elapsed").
    // Cancelled runs distinguish cancelled jobs from never-started ones.
    const int total = static_cast<int>(jobs_.size());
    const int done = static_cast<int>(progress_.finished.size());
    const int cancelled =
        static_cast<int>(progress_.cut.size()) + (cancelled_ ? std::max(0, videos_in_progress() - running) : 0);
    const int waiting = std::max(0, total - done - running - cancelled);
    // Surface failures immediately so failed videos don't look like clean completions.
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
                          : total > 0 && !cancelled_ && !cancel_requested_ && done == 0 && running == 0 &&
                                    cancelled == 0 && waiting == total
                                ? ntr("{count} video starting", "{count} videos starting", total)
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
    // Formats the final status message distinguishing full failures, partial
    // metric failures, and fallback-method completions.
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
        return ntr("No scores: video failed (hover over its name for details).",
                   "No scores: all videos failed (hover over their names for details).", failed_);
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
    listed[0] = listed[0].toUpper();  // capitalize sentence start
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
    if (total == 1 && skipped_ == 0) {
        return message;
    }
    const QString videos = ntr("{count} video", "{count} videos", total) + skipped_text();
    return message + " " + app::tr("{counts}.", {{"counts", videos}});
}

QString WindowRun::job_label(int index) const {
    // Filename stem for display, falling back to "video N".
    if (index >= 0 && index < static_cast<int>(jobs_.size())) {
        return text_of(jobs_[static_cast<std::size_t>(index)].row->path.stem());
    }
    return app::tr("video {number}", {{"number", index + 1}});
}

}  // namespace vml::app
