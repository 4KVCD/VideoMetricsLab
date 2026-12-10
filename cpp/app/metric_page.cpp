#include "metric_page.h"

#include <QEvent>
#include <QFontMetrics>
#include <QFrame>
#include <QHBoxLayout>
#include <QLabel>
#include <QMouseEvent>
#include <QPainter>
#include <QPalette>
#include <QPen>
#include <QResizeEvent>
#include <QStringList>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>

#include "chart.h"
#include "export_image.h"
#include "i18n.h"
#include "metric_order.h"
#include "theme.h"
#include "window_helpers.h"
#include "vml/difference.h"
#include "vml/frame_times.h"
#include "vml/time_format.h"

namespace vml::app {

namespace {

// Stands in for a value when sizing a readout column: digits at their
// widest, so that a column's width never depends on the value under the
// pointer.
constexpr double widest_sample = -88.88;
// The same for the difference of two scores of 0 to 100.
constexpr double widest_difference = -888.88;

// How long a text is as Python counts it: in characters, not UTF-16 units.
int length_of(const QString& text) { return static_cast<int>(text.toUcs4().size()); }

// `text` filled with spaces on the right to `width` characters, as Python's
// f"{text:<{width}}".
QString pad_right(const QString& text, int width) {
    const int missing = width - length_of(text);
    return missing > 0 ? text + QString(missing, ' ') : text;
}

// The readout's last line for two lines of `metric` at the same frame: their
// difference, `first`'s score minus `second`'s, by their names as shown.
QString difference_line(const MetricDefinition& metric, const QString& first, const QString& second, double difference) {
    return QStringLiteral("Δ (%1 − %2) = %3").arg(first, second, qt_text(metric.format_delta(difference)));
}

// The readout's room around its text: its 6 px margins each side, and some.
constexpr int readout_padding = 28;
// The readout's panel's distance from the plot's edges.
constexpr int readout_margin = 8;
// The readout's place inside its panel, each side: its 1 px edge, and room
// that keeps the readout's square corners inside the edge's rounded ones
// (radius 6: the arc is 1.8 px in from the corner; 1 px in, the readout drew
// over it and broke the corners).
constexpr int readout_inset = 3;
// The panel's edge and that room, both sides.
constexpr int readout_edge = 2 * readout_inset;
// The panel's corners' radius.
constexpr qreal readout_radius = 6.0;

// The corner on the plot's other side: left for right, the same height.
ReadoutStyle::Corner across(ReadoutStyle::Corner corner) {
    using Corner = ReadoutStyle::Corner;
    switch (corner) {
        case Corner::upper_left:
            return Corner::upper_right;
        case Corner::upper_right:
            return Corner::upper_left;
        case Corner::lower_left:
            return Corner::lower_right;
        case Corner::lower_right:
            return Corner::lower_left;
    }
    return corner;
}
// The corner above or below: upper for lower, the same side.
ReadoutStyle::Corner above_or_below(ReadoutStyle::Corner corner) {
    using Corner = ReadoutStyle::Corner;
    switch (corner) {
        case Corner::upper_left:
            return Corner::lower_left;
        case Corner::upper_right:
            return Corner::lower_right;
        case Corner::lower_left:
            return Corner::upper_left;
        case Corner::lower_right:
            return Corner::upper_right;
    }
    return corner;
}
// Between "VMAF=93.21" and the other metrics' fields.
const QString readout_bar = QStringLiteral("  |  ");

QString trimmed_right(QString text) {
    while (!text.isEmpty() && text.back().isSpace()) {
        text.chop(1);
    }
    return text;
}

// The readout's panel over the chart: the readout's own background (the
// tab's colour, which it is opaque in, so that a new text repaints the text
// alone and not the chart under it) out to a rounded edge in the axes'
// colour, read at each paint (a theme or look changed live is followed). It takes no clicks or wheel turns: the pointer
// over it still reads, zooms and drags the chart under it.
class ReadoutPanel : public QFrame {
public:
    explicit ReadoutPanel(QWidget* parent) : QFrame(parent) { setAttribute(Qt::WA_TransparentForMouseEvents); }

protected:
    void paintEvent(QPaintEvent* /*event*/) override {
        QPainter painter(this);
        painter.setRenderHint(QPainter::Antialiasing, true);
        QColor edge = theme::chart_colours().axis;
        edge.setAlpha(150);
        painter.setPen(QPen(edge, 1.0));
        painter.setBrush(palette().color(QPalette::Base));
        painter.drawRoundedRect(QRectF(rect()).adjusted(0.5, 0.5, -0.5, -0.5), readout_radius, readout_radius);
    }
};

}  // namespace

// A metric's graph's vertical axis name; a lower-is-better metric's says so.
QString axis_title(const MetricDefinition& metric) {
    const QString axis = qt_text(metric.axis_label);
    return worst_is_high(metric) ? app::tr("{axis_label} (lower is better)", {{"axis_label", axis}}) : axis;
}

ReadoutStyle readout_style(const std::string& readout, const std::string& corner, bool flip) {
    using Corner = ReadoutStyle::Corner;
    const Corner place = corner == "upper_right"   ? Corner::upper_right
                         : corner == "lower_left"  ? Corner::lower_left
                         : corner == "lower_right" ? Corner::lower_right
                                                   : Corner::upper_left;
    return {.compact = readout == "compact", .corner = place, .flip = flip};
}

MetricPage::MetricPage(const MetricDefinition& metric, QWidget* parent)
    : QWidget(parent), metric_(&metric), lines_(metric) {
    // The readout's other metrics in their new order (extra_columns).
    connect(&metric_order_signal(), &MetricOrderSignal::changed, this, [this] { refresh_readout_layout(); });
    placeholder_ = worst_is_high(metric)
                       ? app::tr("Hover to inspect a point (locks onto the worst nearby score at or below your "
                                 "cursor, so dips are easy to hit).\nScroll to zoom, drag to pan, Shift+drag to "
                                 "select frames, double-click to reset.")
                       : app::tr("Hover to inspect a point (locks onto the lowest nearby score at or below your "
                                 "cursor, so dips are easy to hit).\nScroll to zoom, drag to pan, Shift+drag to "
                                 "select frames, double-click to reset.");
    auto* layout = new QVBoxLayout(this);
    layout->setContentsMargins(0, 0, 0, 0);

    // A lower-is-better metric is drawn upside down (0 at the top), so that a
    // better encode sits higher on every page, and its bad frames hang down
    // as dips, as VMAF's do.
    chart_ = new ChartWidget(axis_title(metric), metric.fixed_y_max, worst_is_high(metric));
    chart_->set_range_selection(true);  // Shift+drag selects frames (GraphPanel::on_range_dragged)
    layout->addWidget(chart_, 1);

    no_data_label_ = new QLabel(app::tr("No {label} data among the currently visible series -- tick the {label} column "
                                        "header before running to see it here.",
                                        {{"label", qt_text(metric.label)}}));
    no_data_label_->setAlignment(Qt::AlignCenter);
    theme::style(no_data_label_, "color: {faint}; padding: 12px;");
    no_data_label_->setVisible(false);
    layout->addWidget(no_data_label_);

    // The readout, rewritten at each move of the pointer (ReadoutLabel). It
    // is monospaced, so that its columns line up. It floats over the chart
    // (readout_panel_, place_readout) only while it reads a frame: how to
    // read the graph is the card's hint (GraphPanel's graph_hint_), and no
    // row of the card is kept for it. Its width is capped, and where it is
    // taller than the plot it shows the videos that fit and says how many
    // more there are (fitted_readout): it takes no wheel turns or clicks
    // (ReadoutPanel), so it could not be scrolled.
    hover_label_ = new ReadoutLabel(placeholder_);
    readout_font_ = QFont(QString::fromLatin1(number_font_family));
    readout_font_.setStyleHint(QFont::Monospace);
    auto* hover_box = new QWidget;
    auto* hover_row = new QHBoxLayout(hover_box);
    hover_row->setContentsMargins(0, 0, 0, 0);
    hover_row->addWidget(hover_label_, 0, Qt::AlignTop);
    hover_row->addStretch(1);
    // See-through, on the card's colour as the label is.
    hover_box->setObjectName("readoutBox");
    hover_box->setStyleSheet(QStringLiteral("QWidget#readoutBox { background: transparent; }"));
    hover_box->setAutoFillBackground(false);
    readout_panel_ = new ReadoutPanel(chart_);
    readout_panel_->setObjectName("readoutPanel");
    auto* panel_layout = new QVBoxLayout(readout_panel_);
    panel_layout->setContentsMargins(readout_inset, readout_inset, readout_inset, readout_inset);
    // Its size is place_readout's, never raised to the label's: a text
    // taller than a small plot is cut at the plot's edge, not drawn past it.
    panel_layout->setSizeConstraint(QLayout::SetNoConstraint);
    panel_layout->addWidget(hover_box);
    readout_panel_->hide();
    chart_->installEventFilter(this);  // a new size: the panel placed again
    fit_readout_margins();
    fit_hover_label();

    connect(chart_, &ChartWidget::left, this, [this] {
        chart_->set_cursor_time(std::nullopt);
        readout_panel_->hide();  // nothing read now
    });
    // GraphPanel takes the chart's hovered: the readout needs its runs.
}

void MetricPage::set_curve(int series_id, const SeriesEntry& entry) {
    // The difference drawn again once, after the line is replaced, not also
    // when it is taken away (erase_curves, not remove_curves).
    erase_curves({series_id});
    if (metric_->kind == MetricKind::sequence) {
        set_timeline_curve(series_id, entry);
    } else {
        set_frame_curve(series_id, entry);
    }
    refresh_difference();
    refresh_highlight();
}

void MetricPage::set_frame_curve(int series_id, const SeriesEntry& entry) {
    // A metric is calculated for a whole run or not at all, so its scores
    // are there or not, frame for frame.
    const FrameMetricResult* result = entry.result->metric_results.frame(std::string(metric_->key));
    if (result == nullptr || result->values.empty()) {
        update_no_data_label();
        return;
    }
    ChartSeries series{result->time, result->values, entry.result, entry.color, entry.visible};
    series.dash = entry.dash;
    if (metric_->can_be_infinite() &&
        std::any_of(result->values.begin(), result->values.end(), [](float v) { return std::isinf(v) && v > 0; })) {
        // Drawn at a stand-in; the result's own scores, which the statistics,
        // the readout and exports read, keep infinity.
        auto drawn = std::make_shared<std::pair<std::shared_ptr<const ComparisonResult>, std::vector<float>>>(
            entry.result, result->values);
        for (float& value : drawn->second) {
            if (std::isinf(value) && value > 0) {
                value = static_cast<float>(infinity_plot_db);
            }
        }
        series.values = drawn->second;
        series.owner = drawn;
    }
    chart_->set_series(series_id, std::move(series));

    MetricCurve curve;
    curve.stats = stats_of(result->values, *metric_);
    curve.values = result->values;
    curve.frames = result->frame;
    curve.times = result->time;
    curve.owner = entry.result;
    curve.label = shown_label(entry);
    curve.visible = entry.visible;
    // The other metrics in the app's order: the frame metrics, and a whole-
    // video one's seconds (CVVDP's), read as the second the frame is in.
    const auto scored = [](std::span<const float> values) {
        return std::any_of(values.begin(), values.end(), [](float v) { return !std::isnan(v); });
    };
    for (const MetricDefinition* metric : shown_metrics()) {
        if (metric == metric_) {
            continue;
        }
        const std::string key(metric->key);
        if (const FrameMetricResult* other = entry.result->metric_results.frame(key);
            other != nullptr && scored(other->values)) {
            curve.others.push_back({metric, other->frame, other->values, other->frame == result->frame, false});
        } else if (const SequenceMetricResult* seconds = entry.result->metric_results.sequence(key);
                   seconds != nullptr && !seconds->frame.empty() && seconds->frame.size() == seconds->values.size() &&
                   scored(seconds->values)) {
            curve.others.push_back({metric, seconds->frame, seconds->values, false, true, seconds_end(*seconds)});
        }
    }
    lines_.set(series_id, std::move(curve));
    update_no_data_label();
    fit_hover_label();
}

void MetricPage::set_timeline_curve(int series_id, const SeriesEntry& entry) {
    // A whole-video metric's timeline: CVVDP's JOD for each second, drawn at
    // the middle of its second, so that the pointer anywhere over the second
    // lands on it (at its first frame, half a second in would pick the
    // next). The statistics are of the seconds; the whole video's score is
    // in the table's CVVDP column.
    const SequenceMetricResult* result = entry.result->metric_results.sequence(std::string(metric_->key));
    if (result == nullptr || !result->has_timeline()) {
        update_no_data_label();
        return;
    }
    const std::vector<double>& starts = result->time;
    std::vector<double> lengths;
    for (std::size_t i = 1; i < starts.size(); ++i) {
        lengths.push_back(starts[i] - starts[i - 1]);
    }
    const double typical = lengths.empty() ? 1.0 : median(lengths);
    auto middles = std::make_shared<std::pair<std::shared_ptr<const ComparisonResult>, std::vector<double>>>(
        entry.result, std::vector<double>());
    for (std::size_t i = 0; i < starts.size(); ++i) {
        middles->second.push_back(starts[i] + (i < lengths.size() ? lengths[i] : typical) / 2);
    }
    ChartSeries seconds{middles->second, result->values, middles, entry.color, entry.visible};
    seconds.dash = entry.dash;
    chart_->set_series(series_id, std::move(seconds));

    MetricCurve curve;
    curve.stats = stats_of(result->values, *metric_);
    curve.values = result->values;
    curve.frames = result->frame;
    curve.times = middles->second;
    curve.owner = middles;
    curve.label = shown_label(entry);
    curve.visible = entry.visible;
    curve.starts = starts;
    lines_.set(series_id, std::move(curve));
    update_no_data_label();
    fit_hover_label();
}

void MetricPage::remove_curves(const std::vector<int>& series_ids) {
    if (erase_curves(series_ids)) {
        hover_label_->set_hint(placeholder_);  // it may be saying a gone line's numbers
        hover_text_.clear();
        hover_videos_ = 0;
        readout_panel_->hide();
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
    fit_hover_label();
    return true;
}

void MetricPage::end_batch() {
    if (--batch_depth_ > 0) {
        return;
    }
    if (std::exchange(fit_due_, false)) {
        fit_hover_label();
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
    fit_hover_label();
    refresh_difference();
    refresh_highlight();
}

void MetricPage::set_label(int series_id, const QString& label) {
    if (!lines_.set_label(series_id, label)) {
        return;
    }
    fit_hover_label();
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
    flipped_ = false;  // back in its own corner, until the pointer is over it again
    fit_hover_label();  // compact or full: other columns and widths (refresh_readout_layout)
}

bool MetricPage::readout_shown() const { return readout_panel_ != nullptr && !readout_panel_->isHidden(); }

void MetricPage::update_no_data_label() { no_data_label_->setVisible(metric_named_ && curves().empty()); }

void MetricPage::fit_hover_label() {
    // The readout sized to the widest and tallest text it can show, from the
    // lines now: fixed, it cut off long names; sized at each hover, it laid
    // the tab out again each time.
    if (batch_depth_ > 0) {
        fit_due_ = true;
        return;
    }
    refresh_readout_layout();
    rows_ = readout_rows();
    const QFontMetrics metrics(readout_font_);
    const std::vector<QString> labels = visible_labels();
    QStringList lines{app::tr("Time: {time}", {{"time", QStringLiteral("0:00:00.00")}})};
    if (style_.compact) {  // Go to frame's first line names the time too (frame_readout)
        lines.append(compact_frame_line(8'888'888, 0.0));
    }
    std::map<std::string, std::optional<double>> widest;
    for (const auto& [metric, width] : columns_) {
        widest[std::string(metric->key)] = widest_sample;
    }
    for (const QString& label : labels) {
        lines.append(readout_row(readout_prefix(label, 8'888'888, 0.0), widest_sample, widest));
    }
    if (labels.size() == 2) {
        lines.append(difference_line(*metric_, labels[0], labels[1], widest_difference));
    }
    // The label shows the placeholder, in the window's font, until the
    // pointer first comes over the chart, then the readout, as wide for
    // both: sized to the readout alone, a short name left the placeholder
    // cut off.
    // Its rows as shown: wrapped where the other metrics do not fit.
    lines = wrapped(lines.join(QLatin1Char('\n'))).split(QLatin1Char('\n'));
    const QStringList placeholder_lines = placeholder_.split('\n');
    const QFontMetrics hint(font());
    constexpr int padding = readout_padding;
    int width = 0;
    for (const QString& line : lines) {
        width = std::max(width, metrics.horizontalAdvance(line));
    }
    if (!showing_readout_) {  // the label's text, until a frame is read
        for (const QString& line : placeholder_lines) {
            width = std::max(width, hint.horizontalAdvance(line));
        }
    }
    // A maximum, not a fixed width: the label takes no more room than its
    // text needs, and can still shrink with the window.
    hover_label_->setMaximumWidth(width + padding);
    // The label as tall as the text it can show; place_readout fits it to
    // the text it shows now. It floats over the chart, so the chart keeps
    // one height from metric to metric whatever the readout's.
    const int hint_height = static_cast<int>(placeholder_lines.size()) * hint.lineSpacing();
    hover_label_->setFixedHeight(
        (showing_readout_ ? static_cast<int>(lines.size()) * metrics.lineSpacing() : hint_height) + padding);
    place_readout();
}

void MetricPage::place_readout() {
    // In its corner of the plotting area, as large as the text it shows now
    // (it floats: its size moves nothing), up to the plot's size less a
    // margin. Where many videos, or the other metrics wrapped onto rows,
    // make it taller than that, the text is cut to fit (fitted_readout).
    if (readout_panel_ == nullptr) {
        return;
    }
    if (showing_readout_) {
        hover_label_->set_text(fitted_readout());  // for the plot's height now
    }
    const QRect plot = chart_->plot_rect();
    // Its own text's height, not the most it could show: the label's sizeHint
    // is never below its minimum, which fit_hover_label set to that most.
    hover_label_->setMinimumHeight(0);
    const QSize text = hover_label_->sizeHint();
    hover_label_->setFixedHeight(text.height());
    const int room_height = std::max(0, plot.height() - 2 * readout_margin);
    const int width = std::min(std::min(text.width(), hover_label_->maximumWidth()) + readout_edge,
                               std::max(0, plot.width() - 2 * readout_margin));
    const QSize size(width, std::min(text.height() + readout_edge, room_height));
    readout_panel_->setGeometry(readout_place(flipped_ ? flipped_corner(size) : style_.corner, size));
}

ReadoutStyle::Corner MetricPage::flipped_corner(QSize size) const {
    // The other side, at the same height; a panel too wide for its two
    // places to leave a gap between them (every metric, with many) would
    // still be under the pointer there, so it goes up or down instead.
    const int room = chart_->plot_rect().width();
    return 2 * size.width() + 3 * readout_margin <= room ? across(style_.corner) : above_or_below(style_.corner);
}

QRect MetricPage::readout_place(ReadoutStyle::Corner corner, QSize size) const {
    using Corner = ReadoutStyle::Corner;
    const QRect plot = chart_->plot_rect();
    const bool right = corner == Corner::upper_right || corner == Corner::lower_right;
    const bool lower = corner == Corner::lower_left || corner == Corner::lower_right;
    const int x = right ? plot.x() + plot.width() - readout_margin - size.width() : plot.x() + readout_margin;
    const int y = lower ? plot.y() + plot.height() - readout_margin - size.height() : plot.y() + readout_margin;
    return {QPoint(x, y), size};
}

void MetricPage::follow_pointer(std::optional<QPoint> position) {
    // Over the panel's own place (not where it is now: once it has moved
    // away, the pointer would no longer be under it, and it would come back
    // at once) it goes to the other side; off that place, it comes back.
    bool flip = false;
    if (style_.flip && position && readout_panel_ != nullptr) {
        flip = readout_place(style_.corner, readout_panel_->size()).contains(*position);
    }
    if (flip != flipped_ && readout_panel_ != nullptr) {
        // Moved, never resized: measured again, the same text can come out a
        // pixel wider or narrower (fractional advances, as macOS draws them),
        // and the panel would not come back exactly where it was. Its size is
        // worked out when its text, its style or the chart changes.
        flipped_ = flip;
        const QSize size = readout_panel_->size();
        readout_panel_->setGeometry(readout_place(flipped_ ? flipped_corner(size) : style_.corner, size));
    }
}

bool MetricPage::eventFilter(QObject* watched, QEvent* event) {
    if (watched == chart_ && event->type() == QEvent::Resize) {
        place_readout();
    } else if (watched == chart_ && event->type() == QEvent::MouseMove) {
        follow_pointer(static_cast<QMouseEvent*>(event)->position().toPoint());
    } else if (watched == chart_ && event->type() == QEvent::Leave) {
        follow_pointer(std::nullopt);
    }
    return QWidget::eventFilter(watched, event);
}

void MetricPage::fit_readout_margins() {
    // The room around the readout's text: a 6 px margin, the text indented
    // by half an x where it starts and at the top, and room for a whole x.
    // In the label's font, the window's or the readout's.
    const int x = hover_label_->fontMetrics().horizontalAdvance(QLatin1Char('x'));
    hover_label_->set_indent(x / 2, x - x / 2);
    hover_label_->setContentsMargins(6, 6, 6, 6);
}

std::vector<QString> MetricPage::visible_labels() const {
    std::vector<QString> labels;
    for (const auto& [id, curve] : curves()) {
        if (curve.visible) {
            labels.push_back(curve.label);
        }
    }
    return labels;
}

QString MetricPage::readout_prefix(const QString& label, int frame, double time) const {
    // The fields before a value, aligned across the lines: the series' name
    // padded to the longest, so that the columns after it do not zig-zag.
    const QString series = pad_right("[" + label + "]", series_width_);
    if (style_.compact) {  // the time is the readout's first line's alone
        if (metric_->kind == MetricKind::sequence) {
            return app::tr("{series}  second from frame {frame:>6}   ", {{"series", series}, {"frame", frame}});
        }
        return app::tr("{series}  frame {frame:>6}   ", {{"series", series}, {"frame", frame}});
    }
    const QString time_text = qt_text(format_hms(time, 2));
    if (metric_->kind == MetricKind::sequence) {
        return app::tr("{series}  second from frame {frame:>6}   t={time}   ",
                       {{"series", series}, {"frame", frame}, {"time", time_text}});
    }
    return app::tr("{series}  frame {frame:>6}   t={time}   ",
                   {{"series", series}, {"frame", frame}, {"time", time_text}});
}

QString MetricPage::compact_frame_line(int frame, double time) {
    return app::tr("Frame {frame}   Time: {time}", {{"frame", frame}, {"time", qt_text(format_hms(time, 2))}});
}

std::vector<const MetricDefinition*> MetricPage::extra_columns() const {
    // The other metrics a shown line has, in the app's order: the columns
    // after the "|". A metric no shown line has gets no column, and none
    // has one in the compact readout.
    if (style_.compact) {
        return {};
    }
    std::set<const MetricDefinition*> present;
    for (const auto& [id, curve] : curves()) {
        if (curve.visible) {
            for (const MetricCurve::Other& other : curve.others) {
                present.insert(other.metric);
            }
        }
    }
    std::vector<const MetricDefinition*> columns;
    for (const MetricDefinition* metric : shown_metrics()) {
        if (present.contains(metric)) {
            columns.push_back(metric);
        }
    }
    return columns;
}

void MetricPage::refresh_readout_layout() {
    const auto field_width = [](const MetricDefinition& metric) {
        return length_of(qt_text(metric.label) + "=" + qt_text(metric.format_value(widest_sample)));
    };
    series_width_ = 0;
    for (const QString& label : visible_labels()) {
        series_width_ = std::max(series_width_, length_of("[" + label + "]"));
    }
    main_width_ = std::max(field_width(*metric_), length_of(app::tr("no {metric}", {{"metric", qt_text(metric_->label)}})));
    columns_.clear();
    for (const MetricDefinition* metric : extra_columns()) {
        columns_.emplace_back(metric, field_width(*metric));
    }
}

QString MetricPage::readout_row(const QString& prefix, std::optional<double> value,
                                const std::map<std::string, std::optional<double>>& others) const {
    // One line's readout: the shared fields, this page's metric, then "|"
    // and the other metrics, each padded to a width set by the metric, not
    // by the value, so that the columns line up. A line without a column's
    // value leaves it blank rather than shifting the rest along.
    const QString label = qt_text(metric_->label);
    const QString main =
        value ? label + "=" + qt_text(metric_->format_value(*value)) : app::tr("no {metric}", {{"metric", label}});
    if (columns_.empty()) {
        return prefix + main;
    }
    QStringList fields;
    for (const auto& [metric, width] : columns_) {
        const auto found = others.find(std::string(metric->key));
        const QString text = found == others.end() || !found->second
                                 ? QString()
                                 : qt_text(metric->label) + "=" + qt_text(metric->format_value(*found->second));
        fields.append(pad_right(text, width));
    }
    return trimmed_right(prefix + pad_right(main, main_width_) + readout_bar + fields.join(QStringLiteral("  ")));
}

MetricPage::ReadoutRows MetricPage::readout_rows() const {
    // Where a line's other metrics go on to a row of their own, for the
    // room the page gives the readout now (Metric Graphs' 20-odd metrics
    // ran past its right edge). The same rows for every line, so that the
    // columns still line up: every row is laid out from the widest prefix.
    // The room is counted in the font's own advance, not one rounded to
    // whole pixels: Menlo's 7.22 px taken as 7 let rows run 20 px past the
    // edge on macOS.
    const qreal char_width = std::max<qreal>(1.0, QFontMetricsF(readout_font_).horizontalAdvance(QLatin1Char('x')));
    const QMargins margins = layout() != nullptr ? layout()->contentsMargins() : QMargins();
    const int room =
        static_cast<int>(std::floor((width() - margins.left() - margins.right() - readout_padding) / char_width));
    int start = 0;
    for (const QString& label : visible_labels()) {
        start = std::max(start, length_of(readout_prefix(label, 8'888'888, 0.0)));
    }
    start += main_width_ + length_of(readout_bar);
    // The rows after the first start under the first's fields, or further
    // left where long names leave no room there for the widest field.
    int widest = 0;
    for (const auto& [metric, width] : columns_) {
        widest = std::max(widest, width);
    }
    ReadoutRows rows{.breaks = {0}, .indent = std::clamp(room - widest, 0, start)};
    int used = start;
    for (std::size_t column = 0; column < columns_.size(); ++column) {
        const int width = columns_[column].second;
        const bool row_start = column == rows.breaks.back();
        if (!row_start && used + 2 + width > room) {
            rows.breaks.push_back(column);
            used = rows.indent + width;
        } else {
            used += (row_start ? 0 : 2) + width;
        }
    }
    return rows;
}

QString MetricPage::wrapped(const QString& text) const {
    // `text`'s lines with their other metrics in rows at rows_.breaks, the
    // rows after the first indented to where its fields start, at most
    // rows_.indent. A row with no field filled (a metric this line lacks) is
    // left out; lines with no fields (the time, Δ, a frame not in a run) are
    // as they were.
    const std::vector<std::size_t>& breaks = rows_.breaks;
    if (breaks.size() <= 1) {
        return text;
    }
    QStringList rows;
    for (const QString& line : text.split(QLatin1Char('\n'))) {
        // The bracketed name before it is padded to series_width_: the bar
        // is looked for after it, in case a name has one.
        const qsizetype bar = line.indexOf(readout_bar, std::min<qsizetype>(series_width_, line.size()));
        if (bar < 0) {
            rows.append(line);
            continue;
        }
        const qsizetype first = bar + readout_bar.size();
        QStringList fields;
        qsizetype at = first;
        for (const auto& [metric, width] : columns_) {
            fields.append(line.mid(at, width));
            at += width + 2;
        }
        const QString indent(std::min(length_of(line.left(first)), rows_.indent), QLatin1Char(' '));
        for (std::size_t row = 0; row < breaks.size(); ++row) {
            const auto begin = static_cast<qsizetype>(breaks[row]);
            const auto end = row + 1 < breaks.size() ? static_cast<qsizetype>(breaks[row + 1]) : fields.size();
            const QString row_fields = trimmed_right(fields.mid(begin, end - begin).join(QStringLiteral("  ")));
            if (row == 0) {
                rows.append(trimmed_right(line.left(first) + row_fields));
            } else if (!row_fields.isEmpty()) {
                rows.append(indent + row_fields);
            }
        }
    }
    return rows.join(QLatin1Char('\n'));
}

QString MetricPage::fitted_readout() const {
    // The panel takes no wheel turns (the pointer over it still reads the
    // chart, and with "move out of the way" it leaves when the pointer
    // comes), so a readout taller than the plot could not be scrolled: the
    // rows past the bottom were out of reach. Cut instead, after the last
    // whole video that fits, the lines after the videos (Δ) with them.
    const QStringList lines = hover_text_.split(QLatin1Char('\n'));
    QStringList rows;  // each line's rows, as shown
    std::vector<int> counts;
    int total = 0;
    for (const QString& line : lines) {
        rows.append(wrapped(line));
        counts.push_back(static_cast<int>(rows.back().count(QLatin1Char('\n'))) + 1);
        total += counts.back();
    }
    const auto videos = std::min<qsizetype>(static_cast<qsizetype>(hover_videos_), lines.size() - 1);
    // The rows the plot has room for: its height less the panel's margin
    // and edge, the label's margins and the indent above its text
    // (fit_readout_margins), in the font the label draws in.
    const QFontMetrics metrics = hover_label_->fontMetrics();
    const QMargins margins = hover_label_->contentsMargins();
    const int indent = metrics.horizontalAdvance(QLatin1Char('x')) / 2;
    const int room =
        chart_->plot_rect().height() - 2 * readout_margin - readout_edge - margins.top() - margins.bottom() - indent;
    const int fit = std::max(0, room) / std::max(1, metrics.lineSpacing());
    if (total <= fit || videos <= 0) {
        return rows.join(QLatin1Char('\n'));
    }
    int used = counts[0] + 1;  // the first line (the time or frame), and the line saying what is not shown
    qsizetype kept = 0;
    while (kept < videos && used + counts[static_cast<std::size_t>(1 + kept)] <= fit) {
        used += counts[static_cast<std::size_t>(1 + kept)];
        ++kept;
    }
    QStringList shown = rows.mid(0, 1 + kept);
    shown.append(app::ntr("{count} more video not shown", "{count} more videos not shown", videos - kept));
    return shown.join(QLatin1Char('\n'));
}

void MetricPage::resizeEvent(QResizeEvent* event) {
    QWidget::resizeEvent(event);
    // Wider or narrower, the other metrics may fit on fewer rows or need
    // more: the readout sized and written again for them.
    if (readout_rows() != rows_) {
        fit_hover_label();  // and its panel fitted to the rewrapped text (place_readout)
    }
}

QString MetricPage::readout_missing_frame(const QString& label, int frame) const {
    return app::tr("{series}  frame {frame:>6}   not in this run",
                   {{"series", pad_right("[" + label + "]", series_width_)}, {"frame", frame}});
}

void MetricPage::set_hover_text(const QString& text, std::size_t videos) {
    // Dragging across one frame's pixels reports the same each time: not
    // drawn again.
    if (text != hover_text_ || videos != hover_videos_) {
        hover_text_ = text;
        hover_videos_ = videos;
        if (!showing_readout_) {  // the hint gives way, once
            showing_readout_ = true;
            hover_label_->setFont(readout_font_);
            fit_readout_margins();
            fit_hover_label();  // the readout's height, not the hint's
        }
        place_readout();  // the text shown, and its size following it
    }
    if (!readout_panel_->isVisible()) {
        if (flipped_ && !chart_->underMouse()) {
            flipped_ = false;  // the pointer left while the page was out of sight
        }
        place_readout();
        readout_panel_->show();
        readout_panel_->raise();
    }
}

std::optional<QString> MetricPage::delta_row(const ReadoutPick& first, const ReadoutPick& second) const {
    // The two lines' difference, as the Difference band pairs them: only for
    // the same frame (CVVDP: the same second), and only where both have a
    // score; XPSNR's infinity in both is 0, in one alone no difference.
    const auto& [first_entry, first_curve, first_index] = first;
    const auto& [second_entry, second_curve, second_index] = second;
    if (pairing_key(*first_curve, first_index) != pairing_key(*second_curve, second_index)) {
        return std::nullopt;
    }
    const double delta = point_difference(first_curve->values[first_index], second_curve->values[second_index]);
    if (std::isnan(delta)) {
        return std::nullopt;
    }
    return difference_line(*metric_, shown_label(*first_entry), shown_label(*second_entry), delta);
}

void MetricPage::on_hover(double x, double y, const std::map<int, SeriesEntry>& entries) {
    readout_of_ = HoverAt{x, y};
    hover_readout(x, y, entries, true);
}

bool MetricPage::show_frame(int frame, const std::map<int, SeriesEntry>& entries) {
    readout_of_ = FrameAt{frame};
    return frame_readout(frame, entries, true);
}

void MetricPage::refresh_readout(const std::map<int, SeriesEntry>& entries) {
    // The readout's height is fitted to the lines shown (fit_hover_label):
    // its text, left listing the lines shown before, would be cut off, or
    // leave room under it, until the pointer came back to the chart.
    if (const auto* hover = std::get_if<HoverAt>(&readout_of_)) {
        hover_readout(hover->x, hover->y, entries, false);
    } else if (const auto* frame = std::get_if<FrameAt>(&readout_of_)) {
        frame_readout(frame->frame, entries, false);
    }
}

MetricPage::ReadoutPicks MetricPage::readout_picks(double x, double y,
                                                   const std::map<int, SeriesEntry>& entries) const {
    std::vector<std::pair<const SeriesEntry*, const MetricCurve*>> shown;
    for (const auto& [id, curve] : curves()) {
        const auto entry = entries.find(id);
        if (curve.visible && entry != entries.end()) {
            shown.emplace_back(&entry->second, &curve);
        }
    }
    ReadoutPicks result;
    if (shown.empty()) {
        return result;
    }
    std::vector<ReadoutPick>& picks = result.picks;
    const double x_per_pixel = chart_->seconds_per_pixel();
    if (metric_->kind == MetricKind::sequence) {
        // A per-second line: the second under the pointer. Snapping to dips
        // would look five whole seconds either side.
        for (const auto& [entry, curve] : shown) {
            picks.emplace_back(entry, curve, second_at(*curve, x));
        }
    } else if (shown.size() > 1) {
        // Every line at the same frame, the one the pointer picked, as the
        // runs are scored and Go to frame shows them (each snapped to its own
        // dip would compare different frames); a line without that frame (a
        // shorter or subsampled run) at the point nearest its moment.
        std::vector<const MetricCurve*> curves;
        for (const auto& [entry, curve] : shown) {
            curves.push_back(curve);
        }
        const std::optional<PageLines::HoverPoint> anchor = lines_.find_shared_hover_point(curves, x, y, x_per_pixel);
        const double target = anchor ? anchor->curve->times[anchor->index] : x;  // nothing near: the pointer's time
        for (const auto& [entry, curve] : shown) {
            // The anchor's own line finds its own point: frames are in order, each once.
            const std::optional<std::size_t> index =
                anchor ? index_of_frame(*curve, anchor->curve->frames[anchor->index]) : std::nullopt;
            picks.emplace_back(entry, curve, index.value_or(nearest_index(curve->times, target)));
        }
        if (anchor) {
            result.cursor_time = target;
        }
    } else {
        const auto& [entry, curve] = shown.front();
        const double half_window = std::max(step_of(curve->times), x_per_pixel) * hover_search_steps;
        picks.emplace_back(entry, curve, lines_.find_hover_index(*curve, x, y, half_window));
    }
    return result;
}

std::vector<std::pair<const SeriesEntry*, int>> MetricPage::frames_at(double x, double y,
                                                                      const std::map<int, SeriesEntry>& entries) const {
    std::vector<std::pair<const SeriesEntry*, int>> frames;
    for (const auto& [entry, curve, index] : readout_picks(x, y, entries).picks) {
        frames.emplace_back(entry, curve->frames[index]);
    }
    return frames;
}

void MetricPage::hover_readout(double x, double y, const std::map<int, SeriesEntry>& entries, bool place_cursor) {
    const auto time_line = [](double time) {
        return app::tr("Time: {time}", {{"time", qt_text(format_hms(time, 2))}});
    };
    const auto [picks, cursor_time] = readout_picks(x, y, entries);
    if (picks.empty()) {
        if (place_cursor) {
            chart_->set_cursor_time(x);
        }
        set_hover_text(time_line(x));
        return;
    }
    // The first line's time is the frame read's (the first row's, as its t=
    // gives it in the full readout), not the pointer's, which a snap to a dip
    // five steps away (seconds on a long video) would leave far from it.
    QStringList lines{time_line(start_time(*std::get<1>(picks.front()), std::get<2>(picks.front())))};
    for (const auto& [entry, curve, index] : picks) {
        const double value = curve->values[index];
        const int frame = curve->frames[index];
        const QString prefix = readout_prefix(shown_label(*entry), frame, start_time(*curve, index));
        // NaN: the run has the metric but not this frame (subsampled, or a
        // metric that failed on some frames).
        lines.append(readout_row(prefix, std::isnan(value) ? std::nullopt : std::optional(value),
                                 other_values(*curve, frame, index)));
    }
    if (picks.size() == 2) {
        if (const std::optional<QString> delta = delta_row(picks[0], picks[1])) {
            lines.append(*delta);
        }
    }
    if (place_cursor) {
        const auto& [entry, curve, index] = picks.front();
        chart_->set_cursor_time(cursor_time.value_or(curve->times[index]));
    }
    set_hover_text(lines.join('\n'), picks.size());
}

bool MetricPage::frame_readout(int frame, const std::map<int, SeriesEntry>& entries, bool place_cursor) {
    // Every shown line at exactly `frame`: unlike hovering, which snaps to a
    // dip nearby, this is the frame asked for, so that two runs can be
    // compared at one moment.
    std::vector<std::pair<const SeriesEntry*, const MetricCurve*>> shown;
    for (const auto& [id, curve] : curves()) {
        const auto entry = entries.find(id);
        if (curve.visible && entry != entries.end()) {
            shown.emplace_back(&entry->second, &curve);
        }
    }
    if (shown.empty()) {
        set_hover_text(app::tr("Frame {frame}: no visible series.", {{"frame", frame}}));
        return false;
    }
    QStringList lines{app::tr("Frame {frame}", {{"frame", frame}})};
    std::vector<ReadoutPick> found;  // the lines with a score at the frame
    std::optional<double> cursor_time;
    std::optional<double> first_time;  // the first line with the frame: its time, as its row's t= gives it
    for (const auto& [entry, curve] : shown) {
        std::size_t index = 0;
        if (!curve->starts.empty()) {
            // A per-second line: the second the frame is in.
            const std::optional<std::size_t> second = last_at_or_before(curve->frames, frame);
            if (!second) {
                lines.append(readout_missing_frame(shown_label(*entry), frame));
                continue;
            }
            index = *second;
        } else {
            // A run can be shorter, or subsampled: a frame it lacks is said
            // to be missing, not shown with a neighbour's score.
            const std::optional<std::size_t> at = index_of_frame(*curve, frame);
            if (!at) {
                lines.append(readout_missing_frame(shown_label(*entry), frame));
                continue;
            }
            index = *at;
        }
        const double value = curve->values[index];
        const QString prefix = readout_prefix(shown_label(*entry), curve->frames[index], start_time(*curve, index));
        if (!first_time) {
            first_time = start_time(*curve, index);
        }
        const auto others = other_values(*curve, frame, index);
        if (std::isnan(value)) {
            lines.append(readout_row(prefix, std::nullopt, others));
            continue;
        }
        lines.append(readout_row(prefix, value, others));
        found.emplace_back(entry, curve, index);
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
        lines.front() = compact_frame_line(frame, *first_time);
    }
    if (cursor_time && place_cursor) {
        chart_->bring_into_view(*cursor_time);  // a zoomed graph moves to the frame (issue #16)
        chart_->set_cursor_time(*cursor_time);
    }
    set_hover_text(lines.join('\n'), shown.size());
    return !found.empty();
}

}  // namespace vml::app
