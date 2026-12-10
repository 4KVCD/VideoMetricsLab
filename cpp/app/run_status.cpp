// The run's display (run_status.h).
#include "run_status.h"

#include <QStringList>

#include <algorithm>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "i18n.h"
#include "job_lines.h"
#include "label_widgets.h"
#include "metric_order.h"
#include "theme.h"
#include "title_bar.h"
#include "window_helpers.h"
#include "window_run.h"
#include "vml/metrics.h"
#include "vml/time_format.h"

namespace vml::app {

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

// `ticks` without the planes' metrics (Y, U and V of the YUV metrics),
// which come with their metric: for counting, as Add/remove metrics does.
RunTicks listed_ticks(RunTicks ticks) {
    // The metrics as Add/remove metrics counts them: a plane (Y, U, V of a
    // YUV metric) comes with its metric, not as one of its own.
    for (auto& [row, keys] : ticks) {
        std::erase_if(keys, [](const std::string& key) { return metric_definition(key).is_plane(); });
    }
    return ticks;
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
    };
    return wording;
}

}  // namespace

RunStatus::RunStatus(Window window) : window_(std::move(window)) {
    // A run's tick: once a second, its lines' new figures and the time it
    // has taken.
    tick_timer_.setInterval(1000);
    connect(&tick_timer_, &QTimer::timeout, this, [this] { tick(); });
}

void RunStatus::begin() {
    lines_ = RunLines();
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

void RunStatus::end_count() { hold_ = Hold::none; }

void RunStatus::job_started(int index) {
    window_.lines.open(index, window_.book.job_label(index));  // its tasks say what they do at once (JobRun::begin)
    update();
}

void RunStatus::job_over(int index) {
    lines_.lines_due.erase(index);
    lines_.line_shape.erase(index);
    lines_.line_parts.erase(index);
    window_.lines.close(index);
    update();
}

void RunStatus::paused(bool on) {
    if (on) {
        hold_ = Hold::paused;
    } else if (hold_ == Hold::paused) {
        hold_ = counting_saved_ ? Hold::message : Hold::none;  // counting_saved's message
    }
    redraw_job_lines();
    update();
}

void RunStatus::hold(const QString& message) {
    hold_ = Hold::message;
    hold_message_ = message;
}

void RunStatus::canceling() {
    redraw_job_lines();
    update();
}

void RunStatus::end() {
    tick_timer_.stop();
    hold_ = Hold::none;
    badge_.end(window_.book.cancelled(), window_.book.counts(), ended_tooltip(), window_.ticks());
}

// The run counts its saved rows' frames now, its jobs ended: said on the
// status line until it ends, unless it is being cancelled (or, while it is
// paused, once it resumes).
void RunStatus::counting_saved(std::size_t count) {
    counting_saved_ = true;
    if (hold_ == Hold::message) {
        return;  // Canceling...
    }
    hold_message_ =
        ntr("Counting the frames of the {count} video scored already\xE2\x80\xA6",
            "Counting the frames of the {count} videos scored already\xE2\x80\xA6", static_cast<long long>(count));
    if (hold_ == Hold::none) {
        hold_ = Hold::message;
        window_.show_status(hold_message_);
    }
}

void RunStatus::redraw_job_lines() {
    // Every video's line, now: on Pause, Resume and Cancel.
    for (const int index : window_.lines.indices()) {
        if (window_.book.progress().tasks.contains(index)) {
            render_job_progress(index);
        }
    }
}

void RunStatus::update() {
    // How much is running, and for how long. There is no time left for the
    // whole queue: the videos' metrics run at very different speeds, in a
    // CPU queue and a GPU queue that overlap, and a video not started has no
    // speed of its own, so it would swing by minutes. Each video's own time
    // left is on its line. No video is named here: each running video has
    // its own line below, with its name.
    if (hold_ == Hold::message) {
        window_.show_status(hold_message_);
        show_badge();  // its panel's elapsed time too, under the message
        return;
    }
    const int running = window_.book.videos_in_progress();
    if (hold_ != Hold::paused && running == 0 && !(window_.run_active() && !window_.book.jobs().empty())) {
        return;
    }
    window_.show_status(queue_line());
    show_badge();
}

QString RunStatus::queue_line() const {
    const int running = window_.book.videos_in_progress();
    const std::optional<double> elapsed = window_.book.elapsed(window_.clock());
    const QString elapsed_text =
        elapsed ? "   ·   " + app::tr("Elapsed: {time}", {{"time", format_hms(*elapsed)}}) : QString();
    const QString summary = window_.book.summary(running) + elapsed_text;
    return hold_ == Hold::paused ? app::tr("Paused   ·   ") + summary : summary;
}

QString RunStatus::running_tooltip() const {
    // While the status line says something else (the counting of the saved
    // rows' frames at the end, Canceling...): that, then the queue's line.
    QString html = hold_ == Hold::message ? tooltip_lines({hold_message_, queue_line()})
                                                 : tooltip_lines({queue_line()});
    for (const int index : window_.book.progress().running) {  // in the order they started
        if (window_.book.over(index)) {
            continue;
        }
        const auto parts = lines_.line_parts.find(index);
        html += tooltip_video(window_.book.job_label(index),
                              parts != lines_.line_parts.end() ? parts->second : QStringList());
    }
    return html;
}

QString RunStatus::ended_tooltip() const {
    // Made once, as the run ends: its elapsed time would grow after it.
    QString html = tooltip_lines({end_message() + "  " + window_.book.summary(0)});
    for (const WindowRun::Job& job : window_.book.jobs()) {
        const std::shared_ptr<RowData>& row_data = job.row;
        if (!window_.row_index_of(row_data.get())) {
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

void RunStatus::check_ticks_soon() {
    // Only Done and Cancelled look, once per burst of table changes (a load
    // changes many cells): when the window is next idle.
    const RunBadge::Phase phase = badge_.phase();
    if (ticks_check_due_ || window_.run_active() ||
        (phase != RunBadge::Phase::done && phase != RunBadge::Phase::cancelled)) {
        return;
    }
    ticks_check_due_ = true;
    QTimer::singleShot(0, this, [this] {
        ticks_check_due_ = false;
        if (!window_.run_active() && badge_.ticks_now(window_.ticks())) {
            show_badge();
        }
    });
}

void RunStatus::show_badge() {
    TitleButtons* const buttons = window_.badge();
    if (buttons == nullptr) {
        return;
    }
    const RunBadge::Phase phase = badge_.phase();
    const bool running = phase == RunBadge::Phase::running;
    const bool ended = phase == RunBadge::Phase::done || phase == RunBadge::Phase::cancelled;
    const BadgeLook look = badge_look(phase, hold_ == Hold::paused,
                                      running ? window_.book.counts()
                                      : ended ? badge_.ended_counts()
                                              : RunCounts{},
                                      window_.book.cancel_requested());
    // Ready's details are made here only when asked for (as the button's
    // panel is about to open) or as a run ends: not as ticks change.
    QString tooltip = running ? running_tooltip()
                      : ended ? badge_.ended_tooltip()
                              : tooltip_lines({ready_tooltip(listed_ticks(window_.ticks()))});
    const QString click = look.tone == BadgeLook::Tone::error
                              ? ntr("Click to open the Videos tab: the failed video's row says more.",
                                    "Click to open the Videos tab: the failed videos' rows say more.",
                                    badge_.ended_counts().failed)
                              : app::tr("Click to open the Videos tab.");
    tooltip += tooltip_lines({click}, "color:" + theme::color("muted").name() + ";");
    using Tone = TitleButtons::Progress::Tone;
    const Tone tone = look.tone == BadgeLook::Tone::error   ? Tone::error
                      : look.tone == BadgeLook::Tone::muted ? Tone::muted
                                                            : Tone::normal;
    buttons->set_progress({look.text, look.fraction, tooltip, look.state, tone});
}

QString RunStatus::end_message() const {
    // WindowRun::end_message, with the videos whose rows show a fallback.
    return window_.book.end_message(fallback_count(), window_.clock());
}

QString RunStatus::with_fallbacks(int index, const QString& detail) const {
    // A finished video's row detail, with its fallbacks after it.
    const auto notes = window_.book.progress().fallbacks.find(index);
    if (notes == window_.book.progress().fallbacks.end()) {
        return detail;
    }
    QStringList lines{app::tr("Fallbacks:")};
    for (const std::string& note : notes->second) {
        lines.append("• " + tr_message(QString::fromStdString(note)));
    }
    return (detail.isEmpty() ? QString() : detail + "\n\n") + lines.join("\n");
}

int RunStatus::fallback_count() const {
    // The videos with a fallback and every score, whose rows show it, for
    // the run's end message: one that failed, wholly or partly, is counted as
    // that, and its row names the fallback too.
    return static_cast<int>(std::count_if(
        window_.book.progress().fallbacks.begin(), window_.book.progress().fallbacks.end(), [this](const auto& notes) {
            const RowData* row_data = window_.book.job_row(notes.first).get();
            const std::optional<RowState> state = row_data->analysis_status;
            return window_.row_index_of(row_data) && state != RowState::failed && state != RowState::partly_failed &&
                   !(state && finished_not_shown(*state));
        }));
}

void RunStatus::tick() {
    // Once a second during a run: the lines with new figures, then the
    // status line (the time it has taken).
    for (const int index : std::exchange(lines_.lines_due, {})) {
        render_job_progress(index);
    }
    update();
}

void RunStatus::render_job_progress(int index) {
    // Draws a video's line from its tasks' latest state.
    const auto tasks = window_.book.progress().tasks.find(index);
    if (!window_.lines.has(index) || tasks == window_.book.progress().tasks.end()) {
        return;
    }
    const MetricLine line = window_.book.cancel_requested()
                                ? canceling_line(tasks->second, window_wording())
                                : metric_line(tasks->second, hold_ == Hold::paused, window_wording());
    QStringList parts;
    for (const std::string& part : line.parts) {
        parts.append(qt_text(part));
    }
    lines_.line_parts[index] = parts;  // the progress button's panel: its metric groups, one a line
    // A resolution test decodes only its source.
    const bool source_only =
        window_.book.jobs()[static_cast<std::size_t>(index)].options.resample_test.has_value();  // as it started
    if (!line.decoding.empty()) {
        parts.append(qt_text(decoder_text(line.decoding, source_only, window_wording())));
    }
    QStringList tooltip{qt_text(line.tooltip)};
    if (const std::string where = decoder_tooltip(line.decoding, source_only, window_wording()); !where.empty()) {
        tooltip.append(qt_text(where));
    }
    // Metric names are not broken at their hyphens (MS-SSIM); the video's
    // name may be, a long one needing it.
    window_.lines.set(index, window_.book.job_label(index) + " — " + WrappingLabel::unhyphenated(parts.join("   ·   ")),
                      tooltip.join("\n\n"));
}

void RunStatus::task_progress(int index, LineShape shape) {
    // Kept; the line is drawn again at once only when what it says apart
    // from its figures changes, and its figures on the next tick.
    const auto known = lines_.line_shape.find(index);
    if (known == lines_.line_shape.end() || known->second != shape) {
        lines_.line_shape[index] = std::move(shape);
        render_job_progress(index);
        lines_.lines_due.erase(index);
    } else {
        lines_.lines_due.insert(index);
    }
}

}  // namespace vml::app
