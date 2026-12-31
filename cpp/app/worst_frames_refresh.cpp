// Worst Frames tab refreshing, chart updates, table population, and hover/selection details.
#include "worst_frames_tab.h"
#include "worst_frames_parts.h"

#include <QComboBox>
#include <QHeaderView>
#include <QLabel>
#include <QPushButton>
#include <QScopeGuard>
#include <QSignalBlocker>
#include <QTableWidget>
#include <QTableWidgetItem>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "chart.h"
#include "i18n.h"
#include "label_widgets.h"
#include "metric_graph.h"
#include "metric_order.h"
#include "theme.h"
#include "window_helpers.h"
#include "vml/frame_times.h"
#include "vml/time_format.h"

namespace vml::app {

using worst_frames_parts::cell;

namespace {

// Maximum segments displayed in the UI table (exports include all segments).
constexpr int listed_segments = 1000;

// Formats a condition as shown in the editor (e.g. "VMAF v0.6.1 < 85").
QString condition_label(const WeakCondition& condition) {
    const MetricDefinition& metric = metric_definition(condition.key);
    return qt_text(metric.short_label) + (condition.comparison == '<' ? QStringLiteral(" < ") : QStringLiteral(" > ")) +
           qt_text(metric.format_value(condition.threshold));
}

// Sort key for optional scores (NaN sorts last via SortedItem).
double key_of(const std::optional<double>& value) { return value.value_or(std::numeric_limits<double>::quiet_NaN()); }

QString time_text(double seconds) { return qt_text(format_hms(seconds, 3)); }

// Pixel radius within which hovering the chart snaps to a marked worst-frame dot.
constexpr int snap_pixels = 6;

// Formats (label, value) pairs into aligned columns for the monospaced Details panel.
QStringList aligned(const std::vector<std::pair<QString, QString>>& rows) {
    qsizetype width = 0;
    for (const auto& [label, value] : rows) {
        width = std::max(width, label.size());
    }
    QStringList lines;
    for (const auto& [label, value] : rows) {
        lines << label.leftJustified(width + 2) + value;
    }
    return lines;
}

// Column header for a segment's extreme score ("worst", "highest", or "lowest").
QString end_heading(const MetricDefinition& metric, SegmentEnd end) {
    const QString label = qt_text(metric.short_label);
    return is_worst_end(end, metric)     ? app::tr("{metric} worst", {{"metric", label}})
           : end == SegmentEnd::highest ? app::tr("{metric} highest", {{"metric", label}})
                                        : app::tr("{metric} lowest", {{"metric", label}});
}

// Finds the worst finite score in `samples` within `ranges` (all frames if empty).
std::optional<double> worst_score(const ScoreSamples& samples, MetricDirection direction,
                                  const std::vector<FrameInterval>& ranges) {
    std::optional<double> worst;
    for (std::size_t i = 0; i < samples.values.size(); ++i) {
        const int frame = samples.frame[i];
        if (!ranges.empty() && std::none_of(ranges.begin(), ranges.end(), [frame](const FrameInterval& range) {
                return frame >= range.first && frame <= range.last;
            })) {
            continue;
        }
        const double value = samples.values[i];
        if (!std::isfinite(value)) {
            continue;
        }
        if (!worst || (direction == MetricDirection::lower_is_better ? value > *worst : value < *worst)) {
            worst = value;
        }
    }
    return worst;
}

}  // namespace

// ------------------------------------------------------------------ Refreshing

void WorstFramesTab::refresh() {
    if (building_) {
        return;
    }
    const SegmentRules current = rules();
    const WeakFramesVideo* video = chosen_video();
    segments_.clear();
    if (editor_ && video) segments_ = weak_segments(*video->result, current);
    long long frames = 0;
    for (const WeakSegment& segment : segments_) {
        frames += segment.frames();
    }
    // Format segment and frame counts with independent plural forms.
    QString summary = ntr("{count} segment", "{count} segments", static_cast<long long>(segments_.size())) + ", " +
                      ntr("{count} frame in all.", "{count} frames in all.", frames);
    if (segments_.size() > static_cast<std::size_t>(listed_segments)) {
        summary += " " + app::tr("The first {count} are listed; the exports have them all.",
                                 {{"count", listed_segments}});
    }
    if (range_) {
        summary += " " + app::tr("Only the selected frames, {first} to {last}.",
                                 {{"first", range_->first}, {"last", range_->second}});
    }
    summary_->setText(video != nullptr ? summary : QString());
    show_condition_counts(current);
    show_saved_state();
    fill_segments(current);
    {
        const QSignalBlocker blocker(videos_table_);
        for (std::size_t i = 0; i < videos_.size(); ++i) {
            const auto& item = videos_[i];
            const auto count = !editor_ ? 0 : &item == video ? segments_.size()
                                                            : weak_segments(*item.result, current).size();
            videos_table_->setItem(static_cast<int>(i), 1, cell(QString::number(count)));
        }
    }
    refresh_metric(current);
}

void WorstFramesTab::refresh_metric(const SegmentRules& current) {
    refresh_worst(current);
    const QSignalBlocker blocker(videos_table_);
    for (std::size_t i = 0; i < videos_.size(); ++i) {
        const auto& video = videos_[i];
        QString worst;
        if (metric_ != nullptr) {
            if (const std::optional<ScoreSamples> samples =
                    score_samples(video.result->metric_results, metric_->key)) {
                if (const std::optional<double> score = worst_score(*samples, metric_->direction, current.ranges)) {
                    worst = qt_text(metric_->format_value(*score));
                }
            }
        }
        videos_table_->setItem(static_cast<int>(i), 2, cell(worst));
    }
    for (SaveButton* save : saves_) save->refresh();
}

void WorstFramesTab::refresh_worst(const SegmentRules& current) {
    fill_worst(current);
    refresh_chart();
    show_details();
    select_kept();
}

void WorstFramesTab::refresh_chart() {
    // Configure Y-axis scale/direction for the active metric (inverting lower-is-better).
    const WeakFramesVideo* video = chosen_video();
    if (charted_ != metric_) {
        charted_ = metric_;
        hover_frame_.reset();
        if (metric_ != nullptr) {
            chart_->set_scale(axis_title(*metric_), metric_->fixed_y_max, worst_is_high(*metric_));
        } else {
            chart_->set_scale({}, std::nullopt, false);  // clear previous video's scale
        }
    }
    if (video != nullptr) {
        video_title_->set_text(video->label);
    } else {
        video_title_->clear_text();
    }
    if (metric_ == nullptr || video == nullptr) {
        return;
    }
    const std::optional<ScoreSamples> samples = score_samples(video->result->metric_results, metric_->key);
    if (!samples) {
        chart_->clear();
        return;
    }
    // Mark each listed worst frame with a dot on the series.
    marks_.assign(samples->values.size(), 0);
    marked_points_.clear();
    for (const WorstFrame& worst : worst_) {
        const auto at = std::lower_bound(samples->frame.begin(), samples->frame.end(), worst.frame);
        if (at != samples->frame.end() && *at == worst.frame) {
            const auto point = static_cast<std::size_t>(at - samples->frame.begin());
            marks_[point] = 1;
            marked_points_[worst.frame] = point;
        }
    }
    refresh_mark_colors();
    const VideoLook look = line_look();
    ChartSeries series{samples->time, samples->values, video->result, look.color, true};
    series.dash = look.dash;
    series.marks = marks_;
    series.mark_colors = mark_colors_;
    chart_->set_series(0, series);
    std::vector<std::pair<double, double>> shaded;
    shaded.reserve(segments_.size());
    for (const WeakSegment& segment : segments_) {
        shaded.emplace_back(segment.start_time, segment.end_time);
    }
    chart_->set_shaded(std::move(shaded));
    chart_->set_highlight(std::nullopt);
    chart_->set_cursor_time(std::nullopt);
}

void WorstFramesTab::fill_worst(const SegmentRules& current) {
    // Always apply active sort and refit columns on exit (even when emptied).
    const auto fitted = qScopeGuard([this] {
        sort_list(worst_table_, worst_sort_);
        fit_list(worst_table_, worst_width_);
        filling_ = false;
    });
    filling_ = true;
    worst_table_->clearContents();
    worst_table_->setRowCount(0);
    worst_.clear();
    const WeakFramesVideo* video = chosen_video();
    if (video == nullptr || metric_ == nullptr) {
        worst_table_->setColumnCount(0);
        worst_note_->clear();
        return;
    }
    const MetricResultSet& results = video->result->metric_results;
    const std::optional<ScoreSamples> samples = score_samples(results, metric_->key);
    if (!samples) {
        return;
    }
    // Tooltips follow display order. Columns start with the active metric, then each distinct condition.
    struct Column {
        const MetricDefinition* metric;
        ScoreSamples samples;
        int index = -1;
    };
    std::vector<Column> all;
    for (const auto* other : shown_metrics()) {
        if (const auto found = other == metric_ ? samples : score_samples(results, other->key)) {
            all.push_back({other, *found});
        }
    }
    QStringList headers{app::tr("Frame"), app::tr("Time")};
    const auto show_column = [&](const MetricDefinition* metric) {
        const auto found = std::ranges::find(all, metric, &Column::metric);
        if (found == all.end() || found->index >= 0) return;
        found->index = static_cast<int>(headers.size());
        headers.append(qt_text(metric->short_label));
    };
    show_column(metric_);
    if (editor_) {
        for (const auto& condition : current.conditions) show_column(&metric_definition(condition.key));
    }
    worst_table_->setColumnCount(static_cast<int>(headers.size()));
    worst_table_->setHorizontalHeaderLabels(headers);

    worst_ = worst_frames(*samples, metric_->direction, static_cast<std::size_t>(count_), current.ranges);
    worst_table_->setRowCount(static_cast<int>(worst_.size()));
    for (std::size_t row = 0; row < worst_.size(); ++row) {
        const int r = static_cast<int>(row);
        const auto& dip = worst_[row];
        auto* frame = cell(QString::number(dip.frame), true, dip.frame);
        frame->setData(Qt::UserRole, dip.frame);
        worst_table_->setItem(r, 0, frame);
        worst_table_->setItem(r, 1, cell(time_text(dip.time), true, dip.time));
        QStringList every;
        for (const auto& [definition, series, column] : all) {
            const auto value = score_at(series, dip.frame);
            const QString text = qt_text(definition->format_value(value));
            every << qt_text(definition->short_label) + ": " + text;
            if (column >= 0) worst_table_->setItem(r, column, cell(text, true, key_of(value)));
        }
        const QString tooltip = every.join(QLatin1Char('\n'));
        for (int column = 0; column < worst_table_->columnCount(); ++column) {
            worst_table_->item(r, column)->setToolTip(tooltip);
        }
    }
    worst_note_->setText(samples->per_second
                             ? app::tr("CVVDP scores each second: a row is its second's first frame, and a dip is the "
                                       "seconds within 1 s of a worse one.")
                             : app::tr("The worst frame of each dip, worst first until a heading is clicked: a frame "
                                       "within 1 s of a worse one is part of its dip."));
}

void WorstFramesTab::fill_segments(const SegmentRules& current) {
    filling_ = true;
    const auto filled = qScopeGuard([this] { filling_ = false; });
    // Omit End time column (Last + Frames suffice) so both tables fit side-by-side.
    QStringList headers{app::tr("First"), app::tr("Last"), app::tr("Frames"), app::tr("Start")};
    // Show "Weak by" only under OR-mode with multiple conditions (under AND-mode all hold).
    const bool weak_by = current.conditions.size() > 1 && !current.all;
    if (weak_by) {
        headers.append(app::tr("Weak by"));
    }
    std::vector<std::string> keys;
    for (const WeakCondition& condition : current.conditions) {
        if (std::find(keys.begin(), keys.end(), condition.key) == keys.end()) {
            keys.push_back(condition.key);
            const MetricDefinition& definition = metric_definition(condition.key);
            headers.append(end_heading(definition, segment_end(current, definition)));
            headers.append(app::tr("{metric} mean", {{"metric", qt_text(definition.short_label)}}));
        }
    }
    segments_table_->clearContents();
    segments_table_->setColumnCount(static_cast<int>(headers.size()));
    segments_table_->setHorizontalHeaderLabels(headers);
    const int rows = static_cast<int>(std::min(segments_.size(), static_cast<std::size_t>(listed_segments)));
    segments_table_->setRowCount(rows);
    for (int r = 0; r < rows; ++r) {
        const WeakSegment& segment = segments_[static_cast<std::size_t>(r)];
        QTableWidgetItem* first = cell(QString::number(segment.first_frame), true, segment.first_frame);
        first->setData(Qt::UserRole, r);  // index into `segments_` (invariant under sorting)
        segments_table_->setItem(r, 0, first);
        segments_table_->setItem(r, 1, cell(QString::number(segment.last_frame), true, segment.last_frame));
        segments_table_->setItem(r, 2, cell(QString::number(segment.frames()), true, segment.frames()));
        QTableWidgetItem* start = cell(time_text(segment.start_time), true, segment.start_time);
        start->setToolTip(app::tr("{start} to {end}", {{"start", time_text(segment.start_time)},
                                                         {"end", time_text(segment.end_time)}}));
        segments_table_->setItem(r, 3, start);
        int column = 4;
        if (weak_by) {
            QStringList held;
            QStringList frames;
            for (std::size_t c = 0; c < current.conditions.size() && c < segment.condition_frames.size(); ++c) {
                const QString condition = condition_label(current.conditions[c]);
                if (segment.condition_frames[c] > 0) {
                    held << condition;
                }
                frames << ntr("{condition}: {count} frame", "{condition}: {count} frames",
                              segment.condition_frames[c], {{"condition", condition}});
            }
            QTableWidgetItem* item = cell(held.join(QStringLiteral(", ")), false);
            item->setToolTip(frames.join(QLatin1Char('\n')));
            segments_table_->setItem(r, column++, item);
        }
        for (const SegmentMetric& metric : segment.metrics) {
            const MetricDefinition& definition = metric_definition(metric.key);
            const std::optional<double> end = segment_end_value(metric, segment_end(current, definition));
            segments_table_->setItem(r, column++, cell(qt_text(definition.format_value(end)), true, key_of(end)));
            segments_table_->setItem(r, column++,
                                     cell(qt_text(definition.format_value(metric.mean)), true, metric.mean));
        }
    }
    sort_list(segments_table_, segments_sort_);
    fit_list(segments_table_, segments_width_);
}

void WorstFramesTab::show_condition_counts(const SegmentRules& current) {
    // Report per-condition matching frame counts and how many survived into segments.
    const WeakFramesVideo* video = chosen_video();
    if (video == nullptr || editor_ == nullptr) {
        conditions_note_->clear();
        return;
    }
    const std::vector<ConditionCount> counts = condition_counts(*video->result, current, segments_);
    QStringList lines;
    bool left_out = false;
    for (std::size_t c = 0; c < counts.size(); ++c) {
        const QString condition = condition_label(current.conditions[c]);
        const ConditionCount& count = counts[c];
        if (count.holds == 0) {
            lines << app::tr("{condition}: no frame", {{"condition", condition}});
        } else if (count.in_segments == 0) {
            lines << ntr("{condition}: {count} frame, in no segment", "{condition}: {count} frames, in no segment",
                         count.holds, {{"condition", condition}});
        } else if (count.in_segments == count.holds) {
            lines << ntr("{condition}: {count} frame, in a segment", "{condition}: {count} frames, all in segments",
                         count.holds, {{"condition", condition}});
        } else {
            lines << ntr("{condition}: {count} frame, {in} of them in segments",
                         "{condition}: {count} frames, {in} of them in segments", count.holds,
                         {{"condition", condition}, {"in", count.in_segments}});
        }
        left_out = left_out || count.in_segments < count.holds;
    }
    QStringList why;
    if (left_out && current.min_frames > 1) {
        why << ntr("Dips shorter than {count} frame are excluded.", "Dips shorter than {count} frames are excluded.",
                   current.min_frames);
    }
    if (left_out && current.all && current.conditions.size() > 1) {
        why << app::tr("A frame is only flagged when every condition is met.");
    }
    if (!why.isEmpty()) {
        lines << why.join(QLatin1Char(' '));
    }
    conditions_note_->setText(lines.join(QLatin1Char('\n')));
}

void WorstFramesTab::show_saved_state() {
    if (editor_ == nullptr) {
        save_button_->setEnabled(false);
        saved_note_->clear();
        return;
    }
    const SegmentRules shown = rules_to_save();
    std::vector<std::string> shown_texts = condition_texts(shown.conditions);
    std::vector<std::string> saved_texts = condition_texts(saved_.conditions);
    std::ranges::sort(shown_texts);
    std::ranges::sort(saved_texts);
    const bool differ = shown_texts != saved_texts || shown.all != saved_.all ||
                        shown.min_frames != saved_.min_frames || shown.merge_frames != saved_.merge_frames;
    save_button_->setEnabled(differ);
    const QString name = profile_combo_->currentText();
    saved_note_->setText(differ ? app::tr("Changed here only: Save to profile keeps these in {profile}.",
                                          {{"profile", name}})
                                : app::tr("As saved in profile {profile}.", {{"profile", name}}));
}

// -------------------------------------------------------------------- Details

void WorstFramesTab::hover_at(double time) {
    const WeakFramesVideo* video = chosen_video();
    if (video == nullptr || metric_ == nullptr) {
        return;
    }
    const std::optional<ScoreSamples> samples = score_samples(video->result->metric_results, metric_->key);
    if (!samples || samples->time.empty()) {
        return;
    }
    // Snap to the nearest worst-frame dot within `snap_pixels`; otherwise use nearest sample.
    const std::span<const double> times = samples->time;
    const std::size_t i = nearest_index(times, time);
    int frame = samples->frame[i];
    double at = times[i];
    const int pointer = chart_->pixel_for_time(time);
    int nearest = snap_pixels + 1;
    for (const WorstFrame& worst : worst_) {
        const int distance = std::abs(chart_->pixel_for_time(worst.time) - pointer);
        if (distance < nearest) {
            nearest = distance;
            frame = worst.frame;
            at = worst.time;
        }
    }
    chart_->set_cursor_time(at);
    if (frame != hover_frame_) {  // skip redraw when pointer stays on the same frame
        hover_frame_ = frame;
        show_details();
    }
}

void WorstFramesTab::hover_left() {
    hover_frame_.reset();
    // Restore cursor line to the selected worst frame (segments use range shading).
    const WorstFrame* selected = selected_worst();
    chart_->set_cursor_time(selected != nullptr ? std::optional(selected->time) : std::nullopt);
    show_details();
}

void WorstFramesTab::show_details() {
    if (details_ == nullptr) {
        return;
    }
    QString text;
    if (hover_frame_) {
        text = frame_details(*hover_frame_);
    }
    const bool hovering = !text.isEmpty();
    if (!hovering) {
        if (const WorstFrame* worst = selected_worst()) {
            text = frame_details(worst->frame);
        } else if (const WeakSegment* segment = selected_segment()) {
            text = segment_details(*segment);
        }
    }
    details_->setText(text);
    details_->setVisible(!text.isEmpty());
    details_hint_->setText(text.isEmpty() ? app::tr("Point at the graph for a frame's scores, or select a row in the "
                                                    "lists. Double-click a row to open it in Video Compare.")
                                          : app::tr("Double-click the row to open it in Video Compare."));
    details_hint_->setVisible(!hovering);
}

QString WorstFramesTab::frame_details(int frame) const {
    const WeakFramesVideo* video = chosen_video();
    if (video == nullptr || metric_ == nullptr) {
        return {};
    }
    const MetricResultSet& results = video->result->metric_results;
    const std::optional<ScoreSamples> graphed = score_samples(results, metric_->key);
    if (!graphed) {
        return {};
    }
    const auto at = std::lower_bound(graphed->frame.begin(), graphed->frame.end(), frame);
    if (at == graphed->frame.end() || *at != frame) {
        return {};
    }
    const double time = graphed->time[static_cast<std::size_t>(at - graphed->frame.begin())];
    QStringList lines{app::tr("Frame {frame}", {{"frame", frame}}) + QStringLiteral("   ") + time_text(time)};
    const auto worst =
        std::find_if(worst_.begin(), worst_.end(), [frame](const WorstFrame& w) { return w.frame == frame; });
    if (worst != worst_.end()) {
        lines << app::tr("Worst frame {rank} of {count}", {{"rank", static_cast<int>(worst - worst_.begin()) + 1},
                                                            {"count", static_cast<int>(worst_.size())}});
    }
    // Locate enclosing weak segment (if any) and list all conditions holding on `frame`.
    const auto after = std::upper_bound(segments_.begin(), segments_.end(), frame,
                                        [](int f, const WeakSegment& segment) { return f < segment.first_frame; });
    if (after != segments_.begin() && std::prev(after)->last_frame >= frame) {
        lines << app::tr("In weak segment {first} to {last}",
                         {{"first", std::prev(after)->first_frame}, {"last", std::prev(after)->last_frame}});
    }
    QStringList held;
    if (editor_ != nullptr) {
        for (const WeakCondition& condition : editor_->rules().conditions) {
            if (const std::optional<ScoreSamples> samples = score_samples(results, condition.key)) {
                if (const std::optional<double> value = score_at(*samples, frame); value && condition.is_weak(*value)) {
                    held << condition_label(condition);
                }
            }
        }
    }
    lines << (held.isEmpty() ? app::tr("No condition holds")
                             : app::tr("Weak by {conditions}", {{"conditions", held.join(QStringLiteral(", "))}}));
    // List every scored metric, starting with the currently graphed metric.
    std::vector<std::string> keys{std::string(metric_->key)};
    for (const std::string& key : keys_) {
        if (key != keys.front()) {
            keys.push_back(key);
        }
    }
    std::vector<std::pair<QString, QString>> scores;
    for (const std::string& key : keys) {
        const MetricDefinition& definition = metric_definition(key);
        const std::optional<ScoreSamples> samples = score_samples(results, key);
        scores.emplace_back(qt_text(definition.short_label),
                            qt_text(definition.format_value(samples ? score_at(*samples, frame) : std::nullopt)));
    }
    lines << QString() << aligned(scores);
    return lines.join(QLatin1Char('\n'));
}

QString WorstFramesTab::segment_details(const WeakSegment& segment) const {
    QStringList lines{
        app::tr("Segment {first} to {last}", {{"first", segment.first_frame}, {"last", segment.last_frame}}),
        app::tr("{start} to {end}", {{"start", time_text(segment.start_time)}, {"end", time_text(segment.end_time)}})};
    const SegmentRules current = rules();
    QStringList held;
    for (std::size_t c = 0; c < current.conditions.size() && c < segment.condition_frames.size(); ++c) {
        if (segment.condition_frames[c] > 0) {
            held << condition_label(current.conditions[c]);
        }
    }
    if (!held.isEmpty()) {
        lines << app::tr("Weak by {conditions}", {{"conditions", held.join(QStringLiteral(", "))}});
    }
    std::vector<std::pair<QString, QString>> rows{{app::tr("Frames"), QString::number(segment.frames())}};
    for (const SegmentMetric& metric : segment.metrics) {
        const MetricDefinition& definition = metric_definition(metric.key);
        const QString label = qt_text(definition.short_label);
        const SegmentEnd end = segment_end(current, definition);
        rows.emplace_back(end_heading(definition, end), qt_text(definition.format_value(segment_end_value(metric, end))));
        rows.emplace_back(app::tr("{metric} mean", {{"metric", label}}), qt_text(definition.format_value(metric.mean)));
    }
    lines << QString() << aligned(rows);
    return lines.join(QLatin1Char('\n'));
}


}  // namespace vml::app
