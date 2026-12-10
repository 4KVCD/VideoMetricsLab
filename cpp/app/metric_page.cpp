#include "metric_page.h"

#include <QLabel>
#include <QResizeEvent>
#include <QStringList>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>
#include <set>

#include "chart.h"
#include "floating_readout.h"
#include "i18n.h"
#include "metric_order.h"
#include "readout_layout.h"
#include "theme.h"
#include "window_helpers.h"
#include "vml/difference.h"
#include "vml/frame_times.h"

namespace vml::app {

namespace {

// The run's metrics besides `metric`, in the app's order: the frame metrics,
// and a whole-video one's seconds (CVVDP's), read as the second the frame is
// in.
std::vector<MetricCurve::Other> other_metrics(const ComparisonResult& result, const MetricDefinition& metric) {
    const auto scored = [](std::span<const float> values) {
        return std::any_of(values.begin(), values.end(), [](float v) { return !std::isnan(v); });
    };
    const FrameMetricResult* own = result.metric_results.frame(std::string(metric.key));
    std::vector<MetricCurve::Other> others;
    for (const MetricDefinition* each : shown_metrics()) {
        if (each == &metric) {
            continue;
        }
        const std::string key(each->key);
        if (const FrameMetricResult* other = result.metric_results.frame(key);
            other != nullptr && scored(other->values)) {
            others.push_back({each, other->frame, other->values, own != nullptr && other->frame == own->frame, false});
        } else if (const SequenceMetricResult* seconds = result.metric_results.sequence(key);
                   seconds != nullptr && !seconds->frame.empty() && seconds->frame.size() == seconds->values.size() &&
                   scored(seconds->values)) {
            others.push_back({each, seconds->frame, seconds->values, false, true, seconds_end(*seconds)});
        }
    }
    return others;
}

}  // namespace

MetricPage::MetricPage(const MetricDefinition& metric, QWidget* parent)
    : QWidget(parent), metric_(&metric), lines_(metric), readout_layout_(metric) {
    // The readout's other metrics in their new order.
    connect(&metric_order_signal(), &MetricOrderSignal::changed, this, [this] { refresh_readout_lines(); });
    auto* layout = new QVBoxLayout(this);
    layout->setContentsMargins(0, 0, 0, 0);

    chart_ = metric_chart(metric).release();
    chart_->set_range_selection(true);  // Shift+drag selects frames (GraphPanel::on_range_dragged)
    layout->addWidget(chart_, 1);

    no_data_label_ = new QLabel(app::tr("No {label} data among the currently visible series -- tick the {label} column "
                                        "header before running to see it here.",
                                        {{"label", qt_text(metric.label)}}));
    no_data_label_->setAlignment(Qt::AlignCenter);
    theme::style(no_data_label_, "color: {faint}; padding: 12px;");
    no_data_label_->setVisible(false);
    layout->addWidget(no_data_label_);

    // Over the chart only while it reads a frame: how to read the graph is
    // the card's hint (GraphPanel's graph_hint_), and no row of the card is
    // kept for it.
    readout_ = new FloatingReadout(chart_, readout_layout_);
    fit_readout();

    connect(chart_, &ChartWidget::left, this, [this] {
        chart_->set_cursor_time(std::nullopt);
        readout_->hide();  // nothing read now
    });
    connect(chart_, &ChartWidget::hovered, this, &MetricPage::on_hover);
}

void MetricPage::set_curve(int series_id, const SeriesEntry& entry) {
    // The difference drawn again once, after the line is replaced, not also
    // when it is taken away (erase_curves, not remove_curves).
    erase_curves({series_id});
    if (std::optional<MetricLine> line = metric_line(entry.result, *metric_)) {
        line->drawn.color = entry.color;
        line->drawn.dash = entry.dash;
        line->drawn.visible = entry.visible;
        chart_->set_series(series_id, std::move(line->drawn));
        line->curve.label = shown_label(entry);
        line->curve.identity = entry.identity;
        line->curve.visible = entry.visible;
        if (metric_->kind == MetricKind::frame) {
            line->curve.others = other_metrics(*entry.result, *metric_);
        }
        lines_.set(series_id, std::move(line->curve));
        fit_readout();
    }
    update_no_data_label();
    refresh_difference();
    refresh_highlight();
}

void MetricPage::remove_curves(const std::vector<int>& series_ids) {
    if (erase_curves(series_ids)) {
        readout_->clear();  // it may be saying a gone line's numbers
        readout_of_ = std::monostate();
        refresh_difference();
        refresh_highlight();
    }
}

bool MetricPage::erase_curves(const std::vector<int>& series_ids) {
    // The readout sized again once, however many go. Whether any went.
    std::vector<int> removed;
    for (const int id : series_ids) {
        if (lines_.erase(id)) {
            removed.push_back(id);
        }
    }
    if (removed.empty()) {
        return false;
    }
    chart_->remove_series(removed);
    update_no_data_label();
    fit_readout();
    return true;
}

void MetricPage::end_batch() {
    if (--batch_depth_ > 0) {
        return;
    }
    if (std::exchange(fit_due_, false)) {
        fit_readout();
    }
    if (std::exchange(difference_due_, false)) {
        refresh_difference();
    }
    if (std::exchange(highlight_due_, false)) {
        refresh_highlight();
    }
}

void MetricPage::renumber(const std::map<int, int>& renumbered) {
    lines_.renumber(renumbered);
    chart_->renumber(renumbered);
    refresh_difference();  // the order may have swapped which is first
    refresh_highlight();
}

void MetricPage::set_visible(int series_id, bool visible) {
    if (!lines_.set_visible(series_id, visible)) {
        return;
    }
    chart_->set_series_visible(series_id, visible);
    fit_readout();
    refresh_difference();
    refresh_highlight();
}

void MetricPage::set_label(int series_id, const QString& label) {
    if (!lines_.set_label(series_id, label)) {
        return;
    }
    fit_readout();
    refresh_difference();
}

void MetricPage::set_difference(bool on) {
    if (on != difference_on_) {
        difference_on_ = on;
        refresh_difference();
    }
}

void MetricPage::refresh_difference() {
    if (batch_depth_ > 0) {
        difference_due_ = true;
        return;
    }
    const auto pair = difference_on_ ? lines_.difference_pair() : std::nullopt;
    if (!pair) {
        chart_->set_band(std::nullopt);
        return;
    }
    const MetricCurve* first = lines_.curve(pair->first);
    const MetricCurve* second = lines_.curve(pair->second);
    // The band's times are the first line's: its owner is kept with the
    // difference, whatever later replaces the line.
    auto drawn = std::make_shared<std::pair<std::shared_ptr<const void>, std::vector<float>>>(
        first->owner, difference_of(*first, *second));
    ChartSeries series{first->times, drawn->second, drawn, QColor(), true};
    const QString label = QStringLiteral("%1 − %2").arg(first->label, second->label);
    chart_->set_band(ChartBand{std::move(series), label, std::pow(10.0, -metric_->decimals)});
}

void MetricPage::set_selected_frames(std::optional<std::pair<int, int>> frames) {
    selected_frames_ = frames;
    refresh_highlight();
}

void MetricPage::refresh_highlight() {
    if (batch_depth_ > 0) {
        highlight_due_ = true;
        return;
    }
    chart_->set_highlight(selected_frames_ ? lines_.highlight_of(*selected_frames_) : std::nullopt);
}

void MetricPage::set_metric_named(bool named) {
    metric_named_ = named;
    update_no_data_label();
}

void MetricPage::set_readout_style(const ReadoutStyle& style) {
    if (style == style_) {
        return;
    }
    style_ = style;
    readout_->set_place(style);
    fit_readout();  // compact or full: other columns and widths
}

bool MetricPage::readout_shown() const { return !readout_->isHidden(); }

void MetricPage::update_no_data_label() { no_data_label_->setVisible(metric_named_ && curves().empty()); }

void MetricPage::fit_readout() {
    // The readout sized to the widest and tallest text it can show, from the
    // lines now: fixed, it cut off long names; sized at each hover, it laid
    // the tab out again each time.
    if (batch_depth_ > 0) {
        fit_due_ = true;
        return;
    }
    refresh_readout_lines();
    readout_layout_.fit_rows(readout_room());
    readout_->fit();
}

int MetricPage::readout_room() const {
    const QMargins margins = layout() != nullptr ? layout()->contentsMargins() : QMargins();
    return readout_->characters_in(width() - margins.left() - margins.right());
}

void MetricPage::refresh_readout_lines() {
    // The other metrics a shown line has, in the app's order: the columns
    // after the "|". A metric no shown line has gets no column.
    std::vector<QString> labels;
    std::set<const MetricDefinition*> present;
    for (const MetricCurve* curve : shown_curves()) {
        labels.push_back(curve->label);
        for (const MetricCurve::Other& other : curve->others) {
            present.insert(other.metric);
        }
    }
    std::vector<const MetricDefinition*> others;
    for (const MetricDefinition* metric : shown_metrics()) {
        if (present.contains(metric)) {
            others.push_back(metric);
        }
    }
    readout_layout_.set_lines(std::move(labels), others, style_.compact);
}

void MetricPage::resizeEvent(QResizeEvent* event) {
    QWidget::resizeEvent(event);
    // Wider or narrower, the other metrics may fit on fewer rows or need
    // more: the readout sized and written again for them.
    if (readout_layout_.fit_rows(readout_room())) {
        fit_readout();
    }
}

std::optional<QString> MetricPage::delta_row(const ReadoutPick& first, const ReadoutPick& second) const {
    // The two lines' difference, as the Difference band pairs them: only for
    // the same frame (CVVDP: the same second), and only where both have a
    // score; XPSNR's infinity in both is 0, in one alone no difference.
    const auto& [first_curve, first_index] = first;
    const auto& [second_curve, second_index] = second;
    if (pairing_key(*first_curve, first_index) != pairing_key(*second_curve, second_index)) {
        return std::nullopt;
    }
    const double delta = point_difference(first_curve->values[first_index], second_curve->values[second_index]);
    if (std::isnan(delta)) {
        return std::nullopt;
    }
    return readout_layout_.difference_line(first_curve->label, second_curve->label, delta);
}

void MetricPage::on_hover(double x, double y) {
    readout_of_ = HoverAt{x, y};
    hover_readout(x, y, true);
}

bool MetricPage::show_frame(int frame) {
    readout_of_ = FrameAt{frame};
    return frame_readout(frame, true);
}

void MetricPage::refresh_readout() {
    // The readout's height is fitted to the lines shown (fit_readout):
    // its text, left listing the lines shown before, would be cut off, or
    // leave room under it, until the pointer came back to the chart.
    if (const auto* hover = std::get_if<HoverAt>(&readout_of_)) {
        hover_readout(hover->x, hover->y, false);
    } else if (const auto* frame = std::get_if<FrameAt>(&readout_of_)) {
        frame_readout(frame->frame, false);
    }
}

std::vector<const MetricCurve*> MetricPage::shown_curves() const {
    std::vector<const MetricCurve*> shown;
    for (const auto& [id, curve] : curves()) {
        if (curve.visible) {
            shown.push_back(&curve);
        }
    }
    return shown;
}

MetricPage::ReadoutPicks MetricPage::readout_picks(double x, double y) const {
    const std::vector<const MetricCurve*> shown = shown_curves();
    ReadoutPicks result;
    if (metric_->kind == MetricKind::sequence) {
        // A per-second line: the second under the pointer. Snapping to dips
        // would look five whole seconds either side.
        for (const MetricCurve* curve : shown) {
            result.picks.emplace_back(curve, second_at(*curve, x));
        }
        return result;
    }
    // Every line at the same frame, the one the pointer picked, as the runs
    // are scored and Go to frame shows them (each snapped to its own dip
    // would compare different frames); a line without that frame (a shorter
    // or subsampled run) at the point nearest its moment.
    const std::optional<PageLines::HoverPoint> anchor =
        lines_.find_hover_point(shown, x, y, chart_->seconds_per_pixel());
    if (anchor) {
        result.cursor_time = anchor->curve->times[anchor->index];
    }
    for (const MetricCurve* curve : shown) {
        // The anchor's own line finds its own point: frames are in order, each once.
        const std::optional<std::size_t> index =
            anchor ? index_of_frame(*curve, anchor->curve->frames[anchor->index]) : std::nullopt;
        // Nothing near the pointer: the point nearest its time.
        result.picks.emplace_back(curve, index.value_or(nearest_index(curve->times, result.cursor_time.value_or(x))));
    }
    return result;
}

std::vector<std::pair<const MetricCurve*, int>> MetricPage::frames_at(double x, double y) const {
    std::vector<std::pair<const MetricCurve*, int>> frames;
    for (const auto& [curve, index] : readout_picks(x, y).picks) {
        frames.emplace_back(curve, curve->frames[index]);
    }
    return frames;
}

void MetricPage::hover_readout(double x, double y, bool place_cursor) {
    const auto [picks, cursor_time] = readout_picks(x, y);
    if (picks.empty()) {
        if (place_cursor) {
            chart_->set_cursor_time(x);
        }
        readout_->say(ReadoutLayout::time_line(x));
        return;
    }
    // The first line's time is the frame read's (the first row's, as its t=
    // gives it in the full readout), not the pointer's, which a snap to a dip
    // five steps away (seconds on a long video) would leave far from it.
    QStringList lines{ReadoutLayout::time_line(start_time(*picks.front().first, picks.front().second))};
    for (const auto& [curve, index] : picks) {
        const double value = curve->values[index];
        const int frame = curve->frames[index];
        const QString prefix = readout_layout_.prefix(curve->label, frame, start_time(*curve, index));
        // NaN: the run has the metric but not this frame (subsampled, or a
        // metric that failed on some frames).
        lines.append(readout_layout_.row(prefix, std::isnan(value) ? std::nullopt : std::optional(value),
                                 other_values(*curve, frame, index)));
    }
    if (picks.size() == 2) {
        if (const std::optional<QString> delta = delta_row(picks[0], picks[1])) {
            lines.append(*delta);
        }
    }
    if (place_cursor) {
        const auto& [curve, index] = picks.front();
        chart_->set_cursor_time(cursor_time.value_or(curve->times[index]));
    }
    readout_->say(lines.join('\n'), picks.size());
}

bool MetricPage::frame_readout(int frame, bool place_cursor) {
    // Every shown line at exactly `frame`: unlike hovering, which snaps to a
    // dip nearby, this is the frame asked for, so that two runs can be
    // compared at one moment.
    const std::vector<const MetricCurve*> shown = shown_curves();
    if (shown.empty()) {
        readout_->say(app::tr("Frame {frame}: no visible series.", {{"frame", frame}}));
        return false;
    }
    QStringList lines{app::tr("Frame {frame}", {{"frame", frame}})};
    std::vector<ReadoutPick> found;  // the lines with a score at the frame
    std::optional<double> cursor_time;
    std::optional<double> first_time;  // the first line with the frame: its time, as its row's t= gives it
    for (const MetricCurve* curve : shown) {
        std::size_t index = 0;
        if (!curve->starts.empty()) {
            // A per-second line: the second the frame is in.
            const std::optional<std::size_t> second = last_at_or_before(curve->frames, frame);
            if (!second) {
                lines.append(readout_layout_.missing_frame(curve->label, frame));
                continue;
            }
            index = *second;
        } else {
            // A run can be shorter, or subsampled: a frame it lacks is said
            // to be missing, not shown with a neighbour's score.
            const std::optional<std::size_t> at = index_of_frame(*curve, frame);
            if (!at) {
                lines.append(readout_layout_.missing_frame(curve->label, frame));
                continue;
            }
            index = *at;
        }
        const double value = curve->values[index];
        const QString prefix = readout_layout_.prefix(curve->label, curve->frames[index], start_time(*curve, index));
        if (!first_time) {
            first_time = start_time(*curve, index);
        }
        const auto others = other_values(*curve, frame, index);
        if (std::isnan(value)) {
            lines.append(readout_layout_.row(prefix, std::nullopt, others));
            continue;
        }
        lines.append(readout_layout_.row(prefix, value, others));
        found.emplace_back(curve, index);
        if (!cursor_time) {
            cursor_time = curve->times[index];
        }
    }
    // Only with two lines shown: with three, two of them would read as the
    // difference of the whole comparison.
    if (shown.size() == 2 && found.size() == 2) {
        if (const std::optional<QString> delta = delta_row(found[0], found[1])) {
            lines.append(*delta);
        }
    }
    if (style_.compact && first_time) {
        // No line gives its own time: the first line's, beside the frame.
        lines.front() = ReadoutLayout::timed_frame_line(frame, *first_time);
    }
    if (cursor_time && place_cursor) {
        chart_->bring_into_view(*cursor_time);  // a zoomed graph moves to the frame (issue #16)
        chart_->set_cursor_time(*cursor_time);
    }
    readout_->say(lines.join('\n'), shown.size());
    return !found.empty();
}

}  // namespace vml::app
