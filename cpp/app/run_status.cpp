// Live run status and progress-button rendering (run_status.h).
#include "run_status.h"

#include <QStringList>

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include "i18n.h"
#include "label_widgets.h"
#include "metric_order.h"
#include "run_words.h"
#include "theme.h"
#include "title_bar.h"
#include "video_lines.h"
#include "window_helpers.h"
#include "window_run.h"
#include "vml/metrics.h"

namespace vml::app {

namespace {

// Formats lines as an HTML paragraph preserving spacing (including status-line gaps).
QString tooltip_lines(const QStringList& lines, const QString& style = {}) {
    QStringList escaped;
    for (const QString& line : lines) {
        escaped.append(line.toHtmlEscaped());
    }
    return QStringLiteral("<p style=\"white-space:pre;%1\">%2</p>").arg(style, escaped.join(QStringLiteral("<br>")));
}

// Formats a video's tooltip section (bold name + indented lines).
// Progress lines stay unwrapped; failure explanations wrap at ~80 columns (ProgressPanel).
QString tooltip_video(const QString& name, const QStringList& lines, bool wrap = false) {
    QString html = QStringLiteral("<p style=\"white-space:pre; margin-bottom:0\"><b>%1</b></p>").arg(name.toHtmlEscaped());
    for (const QString& line : lines) {
        html += QStringLiteral("<p style=\"margin:0 0 0 16px;%1\">%2</p>")
                    .arg(wrap ? QString() : QStringLiteral(" white-space:pre;"),
                         line.toHtmlEscaped().replace('\n', QStringLiteral("<br>")));
    }
    return html;
}

// Removes YUV plane keys from `ticks` so metric counts match Add/remove metrics.
RunTicks listed_ticks(RunTicks ticks) {
    for (auto& [row, keys] : ticks) {
        std::erase_if(keys, [](const std::string& key) { return metric_definition(key).is_plane(); });
    }
    return ticks;
}

// Groups a row's failed metrics by shared failure reason, formatted for the ended tooltip.
QStringList failed_metrics(const RowData& row_data) {
    std::vector<std::pair<QString, std::vector<std::string>>> reasons;  // (reason, metric keys)
    for (const MetricDefinition* metric : shown_metrics()) {
        const auto found = row_data.metric_failures.find(std::string(metric->key));
        if (metric->is_plane() || found == row_data.metric_failures.end()) {
            continue;  // Planes fail with their parent metric
        }
        const QString& why = found->second;
        auto same = std::find_if(reasons.begin(), reasons.end(), [&why](const auto& known) { return known.first == why; });
        if (same == reasons.end()) {
            same = reasons.insert(reasons.end(), {why, {}});
        }
        same->second.emplace_back(metric->key);
    }
    QStringList lines;
    for (const auto& [why, keys] : reasons) {
        QStringList names;
        for (const std::string& name : shown_names(keys)) {
            names.append(qt_text(name));
        }
        lines.append(app::tr("{metrics} failed: {error}",
                             {{"metrics", names.join(app::tr(", "))}, {"error", tr_message(why)}}));
    }
    return lines;
}

// Collects secondary lines below a video's main progress line (backends, then decoder).
QStringList secondary_lines(const VideoProgressText& words) {
    QStringList lines;
    for (const std::string& place : words.places) {
        lines.append(qt_text(place));
    }
    return lines << qt_text(words.decoder);
}

}  // namespace

RunStatus::RunStatus(Window window) : window_(std::move(window)) {
    // Refresh per-video figures and elapsed time once per second.
    tick_timer_.setInterval(1000);
    connect(&tick_timer_, &QTimer::timeout, this, [this] {
        draw_videos();
        update();
    });
}

void RunStatus::begin() {
    drawn_.clear();
    window_.lines.clear();
    hold_ = Hold::none;
    counting_saved_ = false;
    tick_timer_.start();
    badge_.start();
}

void RunStatus::begin_count(const QString& status_before) {
    counting_saved_ = false;
    hold_ = Hold::none;
    status_before_count_ = status_before;
}

void RunStatus::end_count() {
    hold_ = Hold::none;
    counting_saved_ = false;
}

void RunStatus::job_started(int index) {
    draw_video(index);
    update();
}

void RunStatus::job_over(int index) {
    drawn_.erase(index);
    window_.lines.close(index);
    update();
}

void RunStatus::paused(bool on) {
    if (on) {
        hold_ = Hold::paused;
    } else if (hold_ == Hold::paused) {
        hold_ = counting_saved_ ? Hold::message : Hold::none;  // Restore counting_saved message if active
    }
    draw_videos();
    update();
}

void RunStatus::hold(const QString& message) {
    hold_ = Hold::message;
    hold_message_ = message;
}

void RunStatus::canceling() {
    draw_videos();
    update();
}

void RunStatus::end() {
    tick_timer_.stop();
    hold_ = Hold::none;
    counting_saved_ = false;
    window_.lines.clear();
    badge_.end(window_.book.cancelled(), window_.book.counts(), ended_tooltip(), window_.ticks());
}

// Shows the saved-row frame-counting status message unless Cancel is already held
// (if paused, it takes effect upon resume).
void RunStatus::counting_saved(std::size_t count) {
    counting_saved_ = true;
    if (hold_ == Hold::message) {
        return;  // Keep higher-priority hold message (e.g. Canceling...)
    }
    hold_message_ =
        ntr("Counting frames for {count} already-scored video\xE2\x80\xA6",
            "Counting frames for {count} already-scored videos\xE2\x80\xA6", static_cast<long long>(count));
    if (hold_ == Hold::none) {
        hold_ = Hold::message;
        update();  // Refresh an open progress panel at the same time as the status line.
    }
}

void RunStatus::draw_videos() {
    for (const int index : window_.book.progress().running) draw_video(index);
}

void RunStatus::update() {
    // Display queue counts and elapsed time. Overall queue ETA is intentionally omitted
    // because overlapping CPU/GPU queues and varying metric speeds make it swing wildly;
    // per-video ETAs are shown on each video's own line below.
    if (window_.book.counting_only()) {
        if (hold_ == Hold::message) window_.show_status(hold_message_);
        return;  // Counting alone leaves the previous run's badge intact.
    }
    const auto counts = window_.book.counts();
    if (hold_ == Hold::none && counts.in_progress == 0 && !(window_.run_active() && !window_.book.jobs().empty())) {
        return;
    }
    // The status line and open progress panel share the same clock reading and counts.
    const QString queue = queue_line(counts.in_progress);
    window_.show_status(hold_ == Hold::message ? hold_message_ : queue);
    draw_badge(counts, queue);
}

QString RunStatus::queue_line(int running) const {
    const QString summary = window_.book.summary(running, window_.clock());
    return hold_ == Hold::paused ? app::tr("Paused   ·   ") + summary : summary;
}

QString RunStatus::running_tooltip(const QString& queue) const {
    // Show any held status message (e.g. Canceling… or counting saved frames) above the queue line.
    // Once all scored jobs have finished and only saved frame counting remains, omit the ticking queue line.
    const bool only_counting = hold_ == Hold::message && counting_saved_ && window_.book.progress().running.empty();
    QString html = only_counting           ? tooltip_lines({hold_message_})
                   : hold_ == Hold::message ? tooltip_lines({hold_message_, queue})
                                            : tooltip_lines({queue});
    for (const int index : window_.book.progress().running) {  // In start order
        QStringList lines;
        if (const auto drawn = drawn_.find(index); drawn != drawn_.end()) {
            const VideoProgressText words = format_video_words(index, drawn->second);
            lines = QStringList{(qt_text(words.percent) + "   " + qt_text(words.beside)).trimmed()} + secondary_lines(words);
            lines.removeAll(QString());
        }
        html += tooltip_video(window_.book.job_label(index), lines);
    }
    return html;
}

QString RunStatus::ended_tooltip() const {
    // Snapshotted once at run end so the elapsed time stays frozen afterward.
    QString html = tooltip_lines({window_.book.end_details(backup_count(), window_.clock())});
    for (const WindowRun::Job& job : window_.book.jobs()) {
        const std::shared_ptr<RowData>& row_data = job.row;
        if (!window_.row_index_of(row_data.get())) {
            continue;  // Row was removed during the run
        }
        QStringList lines;
        if (row_data->analysis_status == RowState::failed) {
            lines.append(tr_message(row_data->status_detail.section("\n\n", 0, 0)));  // Whole-row failure summary
        } else if (row_data->analysis_status == RowState::partly_failed) {
            lines = failed_metrics(*row_data);
        }
        if (!lines.isEmpty()) {
            html += tooltip_video(text_of(row_data->path.stem()), lines, true);
        }
    }
    return html;
}

void RunStatus::reset_summary() {
    if (badge_.phase() == RunBadge::Phase::running) return;
    badge_ = RunBadge{};
    if (window_.clear_summary) window_.clear_summary();
    show_badge();
}

void RunStatus::check_ticks_soon() {
    // Coalesce bursts of table edits into a single idle-time check when Done or Cancelled.
    const RunBadge::Phase phase = badge_.phase();
    if (ticks_check_due_ || window_.run_active() ||
        (phase != RunBadge::Phase::done && phase != RunBadge::Phase::cancelled)) {
        return;
    }
    ticks_check_due_ = true;
    QTimer::singleShot(0, this, [this] {
        ticks_check_due_ = false;
        if (!window_.run_active() && badge_.ticks_now(window_.ticks())) {
            reset_summary();
        }
    });
}

void RunStatus::show_badge() {
    const bool running = badge_.phase() == RunBadge::Phase::running;
    const auto counts = running ? window_.book.counts() : badge_.ended_counts();
    draw_badge(counts, running ? queue_line(counts.in_progress) : QString());
}

void RunStatus::draw_badge(const RunCounts& counts, const QString& queue) {
    TitleButtons* const buttons = window_.badge();
    if (buttons == nullptr) {
        return;
    }
    const RunBadge::Phase phase = badge_.phase();
    const bool running = phase == RunBadge::Phase::running;
    const bool ended = phase == RunBadge::Phase::done || phase == RunBadge::Phase::cancelled;
    const BadgeDisplay look =
        format_badge(phase, hold_ == Hold::paused, counts, window_.book.cancel_requested(), counting_saved_);
    // Build Ready tooltip lazily on demand (when the panel opens or a run ends), not on every tick change.
    QString tooltip = running ? running_tooltip(queue)
                      : ended ? badge_.ended_tooltip()
                              : tooltip_lines({ready_tooltip(listed_ticks(window_.ticks()))});
    const QString click = look.tone == BadgeDisplay::Tone::error
                              ? ntr("Click to open the Videos tab: the failed video's row says more.",
                                    "Click to open the Videos tab: the failed videos' rows say more.",
                                    badge_.ended_counts().failed)
                              : app::tr("Click to open the Videos tab.");
    tooltip += tooltip_lines({click}, "color:" + theme::color("muted").name() + ";");
    using Tone = TitleButtons::Progress::Tone;
    const Tone tone = look.tone == BadgeDisplay::Tone::error   ? Tone::error
                      : look.tone == BadgeDisplay::Tone::muted ? Tone::muted
                                                            : Tone::normal;
    buttons->set_progress({look.text, look.fraction, tooltip, look.state, tone});
}

QString RunStatus::end_message() const { return window_.book.end_message(backup_count(), window_.clock()); }

QString RunStatus::with_backups(int index, const QString& detail) const {
    const auto backups = window_.book.progress().backups.find(index);
    if (backups == window_.book.progress().backups.end()) {
        return detail;
    }
    return (detail.isEmpty() ? QString() : detail + "\n\n") + backup_lines(backups->second);
}

int RunStatus::backup_count() const {
    // Count fully succeeded rows that used a backup method (failed/partly-failed rows are
    // counted under failures instead, though their tooltips still mention the backup).
    const auto& backups = window_.book.progress().backups;
    return static_cast<int>(std::count_if(backups.begin(), backups.end(), [this](const auto& used) {
        const RowData* row_data = window_.book.job_row(used.first).get();
        const std::optional<RowState> state = row_data->analysis_status;
        return window_.row_index_of(row_data) && state != RowState::failed && state != RowState::partly_failed &&
               !(state && finished_not_shown(*state));
    }));
}

VideoProgressText RunStatus::format_video_words(int index, const VideoView& view) const {
    const WindowRun::Job& job = window_.book.jobs()[static_cast<std::size_t>(index)];
    return format_video_progress(view, job.options.resample_test.has_value(), app_wording());
}

void RunStatus::draw_video(int index) {
    const std::optional<VideoView> view = window_.book.view(index, window_.clock());
    if (!view) {  // Show the video name until JobRun::begin reports the first stage
        drawn_.erase(index);  // resumed before the first update: clear the paused tooltip too
        window_.lines.set(index, {.name = window_.book.job_label(index)});
        return;
    }
    const VideoProgressText words = format_video_words(index, *view);
    VideoLine line{.name = window_.book.job_label(index),
                   .percent = qt_text(words.percent),
                   .beside = qt_text(words.beside),
                   .below = secondary_lines(words)};
    if (!view->frames_done) {
        line.done = view->percent.value_or(0.0) / 100.0;
    }
    window_.lines.set(index, line);
    drawn_[index] = *view;
}

void RunStatus::video_changed(int index) {
    const std::optional<VideoView> view = window_.book.view(index, window_.clock());
    const auto drawn = drawn_.find(index);
    if (view && (drawn == drawn_.end() || !same_but_figures(*view, drawn->second))) {
        draw_video(index);
    }
}

}  // namespace vml::app
