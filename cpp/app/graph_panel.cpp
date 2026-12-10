#include "graph_panel.h"

#include <QAbstractItemView>
#include <QApplication>
#include <QCheckBox>
#include <QColor>
#include <QFileInfo>
#include <QFont>
#include <QFontMetrics>
#include <QFrame>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QLabel>
#include <QMenu>
#include <QMouseEvent>
#include <QPalette>
#include <QPixmap>
#include <QPainter>
#include <QPen>
#include <QPointer>
#include <QPushButton>
#include <QScrollBar>
#include <QTabBar>
#include <QTableWidget>
#include <QTableWidgetItem>
#include <QVBoxLayout>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <set>
#include <tuple>
#include <utility>

#include "chart.h"
#include "export_image.h"
#include "file_writes.h"
#include "keyboard.h"
#include "frame_controls.h"
#include "i18n.h"
#include "layout_widgets.h"
#include "metric_list.h"
#include "metric_order.h"
#include "resolved_paths.h"
#include "results_export.h"
#include "series_colors.h"
#include "theme.h"
#include "window_helpers.h"
#include "vml/difference.h"
#include "vml/export_csv.h"
#include "vml/film_grain_scoring.h"
#include "vml/number_format.h"
#include "vml/options.h"
#include "vml/python_json.h"
#include "vml/results_summary.h"
#include "vml/run_file.h"
#include "vml/score_summary.h"
#include "vml/stats.h"
#include "vml/time_format.h"

// The tab's text is app::tr's (i18n.h), as in main_window.cpp.
namespace vml::app {

namespace {

// How many lines the table at the top shows before it scrolls: any more
// would crowd out the graph it describes.
constexpr int visible_series_rows = 4;

// How many steps either side of the pointer the readout looks for a point to
// snap to.
constexpr double hover_search_steps = 5;

// Stands in for a value when sizing a readout column: digits at their
// widest, so that a column's width never depends on the value under the
// pointer.
constexpr double widest_sample = -88.88;

// The metric notes under the graph.
const char* const infinity_note =
    N_("{label}: ∞ is plotted at {db:g} dB; stored scores and statistics retain infinity.");
const char* const cvvdp_note =
    N_("CVVDP: the curve is the JOD of each second, plotted at the middle of the second; the CVVDP column is the "
       "whole video's JOD, which is not the mean of its seconds. Median to Max describe the seconds.");

// The table's first mean column (GraphPanel::mean_column_end).
int first_mean_column() { return 1; }

bool worst_is_high(const MetricDefinition& metric) { return metric.direction == MetricDirection::lower_is_better; }

// A graph that names no metric (nothing scored yet): no axis name, and a
// plain name for screen readers, which otherwise read the axis name.
void unname_chart(ChartWidget& chart) {
    chart.set_y_axis_label(QString());
    chart.setAccessibleName(app::tr("Graph"));
}

// A metric's graph's vertical axis name; a lower-is-better metric's says so.
QString axis_title(const MetricDefinition& metric) {
    const QString axis = qt_text(metric.axis_label);
    return worst_is_high(metric) ? app::tr("{axis_label} (lower is better)", {{"axis_label", axis}}) : axis;
}

// How long a text is as Python counts it: in characters, not UTF-16 units.
int length_of(const QString& text) { return static_cast<int>(text.toUcs4().size()); }

// `text` filled with spaces on the right to `width` characters, as Python's
// f"{text:<{width}}".
QString pad_right(const QString& text, int width) {
    const int missing = width - length_of(text);
    return missing > 0 ? text + QString(missing, ' ') : text;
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

}  // namespace

std::filesystem::path color_path(const ComparisonResult& result) {
    // A resolution test is a video of its own (its made-up path, as its
    // row's): drawn in the reference's gray, several were alike.
    const std::filesystem::path& physical = result.distorted_info.path;
    if (!physical.empty() &&
        result.distorted == synthetic_scale_direction_variant_path(physical, result.scale_direction)) {
        return physical;
    }
    return result.distorted;
}

namespace {

// How many frames score +inf (identical to the reference), by metric, where
// a metric has any.
std::map<std::string, long long> identical_frame_counts(const ComparisonResult& result) {
    std::map<std::string, long long> counts;
    for (const MetricDefinition& metric : metrics()) {
        if (const FrameMetricResult* frame = result.metric_results.frame(std::string(metric.key))) {
            const auto count = std::count_if(frame->values.begin(), frame->values.end(),
                                             [](float value) { return std::isinf(value) && value > 0; });
            if (count > 0) {
                counts[std::string(metric.key)] = count;
            }
        }
    }
    return counts;
}

// Each metric's figure for the whole run: the mean of its frames by the
// metric's own way of averaging, or a whole-video score (CVVDP).
std::map<std::string, std::optional<double>> metric_means(const ComparisonResult& result) {
    std::map<std::string, std::optional<double>> means;
    for (const MetricDefinition& metric : metrics()) {
        const std::string key(metric.key);
        if (const SequenceMetricResult* sequence = result.metric_results.sequence(key)) {
            means[key] = sequence->score;
        } else if (const FrameMetricResult* frame = result.metric_results.frame(key);
                   frame != nullptr && !frame->values.empty()) {
            means[key] = frame->aggregate();
        } else {
            means[key] = std::nullopt;
        }
    }
    return means;
}

// The value recorded for exactly `frame`, or nothing; never a neighbour's.
std::optional<double> value_at_frame(std::span<const int> frames, std::span<const float> values, int frame) {
    const auto found = std::lower_bound(frames.begin(), frames.end(), frame);
    if (found == frames.end() || *found != frame) {
        return std::nullopt;
    }
    const double value = values[static_cast<std::size_t>(found - frames.begin())];
    return std::isnan(value) ? std::nullopt : std::optional(value);
}

// A per-second line's value for `frame`: its second's, the last to start at or
// before it (`starts`, the seconds' first frames). Nothing before the first
// second, or at or past `end`, the frame after the last.
std::optional<double> value_in_second(std::span<const int> starts, std::span<const float> values, int end,
                                      int frame) {
    const auto after = std::upper_bound(starts.begin(), starts.end(), frame);
    if (after == starts.begin() || frame >= end) {
        return std::nullopt;
    }
    const double value = values[static_cast<std::size_t>(after - starts.begin()) - 1];
    return std::isnan(value) ? std::nullopt : std::optional(value);
}

// The frame after a per-second line's last second: where its run reached, as
// it was saved (a ranged run's range_frames end, a whole run's
// cvvdp_frames_reached; vship_run.cpp's cvvdp_result). A ranged run's seconds
// are rounded to whole ones, so they can end before its frames do. Saved
// without either: the last second as long as the longest (seconds at 29.97
// fps are 29 or 30 frames), and a run of one second to the end.
int seconds_end(const SequenceMetricResult& seconds) {
    const auto saved = [&seconds](const char* key, bool second) -> std::optional<int> {
        const auto found = seconds.provenance.parameters.find(key);
        if (found == seconds.provenance.parameters.end()) {
            return std::nullopt;
        }
        const nlohmann::json value = nlohmann::json::parse(found->second, nullptr, false);
        const nlohmann::json& reach = second ? (value.is_array() && value.size() == 2 ? value[1] : nlohmann::json())
                                             : value;
        return reach.is_number_integer() ? std::optional(reach.get<int>()) : std::nullopt;
    };
    if (const std::optional<int> reached = saved("range_frames", true)) {
        return *reached;
    }
    if (const std::optional<int> reached = saved("cvvdp_frames_reached", false)) {
        return *reached;
    }
    int longest = 0;
    for (std::size_t i = 1; i < seconds.frame.size(); ++i) {
        longest = std::max(longest, seconds.frame[i] - seconds.frame[i - 1]);
    }
    return longest == 0 ? std::numeric_limits<int>::max() : seconds.frame.back() + longest;
}

// The index of a per-frame line's point at exactly `frame`, or nothing.
std::optional<std::size_t> index_of_frame(const MetricCurve& curve, int frame) {
    const auto found = std::lower_bound(curve.frames.begin(), curve.frames.end(), frame);
    if (found == curve.frames.end() || *found != frame) {
        return std::nullopt;
    }
    return static_cast<std::size_t>(found - curve.frames.begin());
}

// The index of the time nearest `x`.
std::size_t nearest_index_by_time(std::span<const double> times, double x) {
    const auto index = static_cast<std::size_t>(std::lower_bound(times.begin(), times.end(), x) - times.begin());
    if (index == 0) {
        return 0;
    }
    if (index >= times.size()) {
        return times.size() - 1;
    }
    return times[index] - x < x - times[index - 1] ? index : index - 1;
}

// The typical time between a line's points.
double step_of(std::span<const double> times) {
    return times.size() > 1 ? (times.back() - times.front()) / static_cast<double>(times.size() - 1) : 1.0;
}

// The index of the second containing time `x` on a per-second line.
std::size_t second_at(const MetricCurve& curve, double x) {
    const auto after = std::upper_bound(curve.starts.begin(), curve.starts.end(), x) - curve.starts.begin();
    return static_cast<std::size_t>(std::clamp<std::ptrdiff_t>(after - 1, 0,
                                                              static_cast<std::ptrdiff_t>(curve.starts.size()) - 1));
}

// When point `index` begins: its frame's time, or its second's start.
double start_time(const MetricCurve& curve, std::size_t index) {
    return curve.starts.empty() ? curve.times[index] : curve.starts[index];
}

// The points of a line among frames `range` (first, last) as [begin, end)
// indices into `frames` (ascending): those numbered within it, or for a
// per-second line, whose points are numbered by their second's first frame,
// the seconds that overlap it.
std::pair<std::size_t, std::size_t> points_in_range(std::span<const int> frames, std::pair<int, int> range,
                                                     bool per_second) {
    const auto index = [frames](auto at) { return static_cast<std::size_t>(at - frames.begin()); };
    std::size_t begin = index(std::lower_bound(frames.begin(), frames.end(), range.first));
    const std::size_t end = index(std::upper_bound(frames.begin(), frames.end(), range.second));
    if (per_second && begin > 0 && (begin == frames.size() || frames[begin] != range.first)) {
        --begin;  // the second the range's first frame is in began before it
    }
    return {begin, std::max(begin, end)};
}

// When points `begin` to `end` - 1 of a line begin and end in time: from half
// a frame before the first frame to half a frame after the last, or for a
// per-second line, from the first second's start to the last's end.
std::pair<double, double> time_span(const MetricCurve& curve, std::size_t begin, std::size_t end) {
    if (!curve.starts.empty()) {
        // Each second's point is drawn at its middle, so it ends as far after.
        return {curve.starts[begin], 2 * curve.times[end - 1] - curve.starts[end - 1]};
    }
    // The time of a frame number, from the line's whole span: a subsampled
    // line's points are several frames apart.
    const int numbers = curve.frames.back() - curve.frames.front();
    const double half_frame = numbers > 0 ? (curve.times.back() - curve.times.front()) / numbers / 2 : 0.0;
    return {curve.times[begin] - half_frame, curve.times[end - 1] + half_frame};
}

// A line's scores among frames `range` (points_in_range).
std::span<const float> scores_in_range(const MetricCurve& curve, std::pair<int, int> range) {
    const auto [begin, end] = points_in_range(curve.frames, range, !curve.starts.empty());
    return curve.values.subspan(begin, end - begin);
}

// A metric's figure for frames `range` of a run, as metric_means gives the
// whole run's: their mean by the metric's own way of averaging. Nothing for
// a whole-video score (CVVDP), which has none for part of a video, and where
// no frame in range has a score.
std::optional<double> range_mean(const ComparisonResult& result, const MetricDefinition& metric,
                                 std::pair<int, int> range) {
    const FrameMetricResult* frame = result.metric_results.frame(std::string(metric.key));
    if (frame == nullptr) {
        return std::nullopt;
    }
    const auto [begin, end] = points_in_range(frame->frame, range, false);
    const std::span<const float> values = std::span(frame->values).subspan(begin, end - begin);
    const std::vector<double> scores(values.begin(), values.end());
    return aggregate_scores(scores, metric.aggregation);
}

// How many of frames `range` of a run score +inf for a metric (identical
// to the reference), as identical_frame_counts counts the whole run's.
long long identical_in_range(const ComparisonResult& result, const std::string& key, std::pair<int, int> range) {
    const FrameMetricResult* frame = result.metric_results.frame(key);
    if (frame == nullptr) {
        return 0;
    }
    const auto [begin, end] = points_in_range(frame->frame, range, false);
    const std::span<const float> values = std::span(frame->values).subspan(begin, end - begin);
    return std::count_if(values.begin(), values.end(), [](float value) { return std::isinf(value) && value > 0; });
}

// The median of `values`, as numpy's: the middle one, or the mean of the two.
double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return numpy_median(values);
}

ScoreStats stats_of(std::span<const float> values, const MetricDefinition& metric) {
    const std::vector<double> scores(values.begin(), values.end());
    return compute_stats(scores, metric.thresholds, metric.aggregation, metric.direction);
}

// The statistics as the table and the exported image show them, at the
// metric's precision: mean, median, standard deviation, minimum, maximum,
// then the worst frames' tail.
std::vector<QString> summary(const ScoreStats& stats, const MetricDefinition& metric) {
    std::vector<QString> cells;
    for (const double value : {stats.mean, stats.median, stats.stdev, stats.minimum, stats.maximum,
                               stats.worst_10_percent, stats.worst_5_percent, stats.worst_1_percent,
                               stats.worst_0_1_percent}) {
        cells.push_back(qt_text(metric.format_value(value)));
    }
    return cells;
}

QString threshold_label(const Threshold& threshold) {
    return QString(QChar::fromLatin1(threshold.comparison)) + " " + qt_text(format_general(threshold.value));
}

QString percentage_text(double percentage) { return qt_text(format_fixed(percentage, 1)) + "%"; }

// A line's statistics as the table and the exported image show them: the
// summary, then the share of its frames in each of the metric's score
// bands. A line with no scored frame (every score NaN) has no value in any
// of them: its statistics would read as zeros, and it has no frames to
// share between the bands.
std::vector<QString> statistics_cells(const ScoreStats& stats, const MetricDefinition& metric) {
    std::vector<QString> cells = summary(stats, metric);
    if (stats.count == 0) {
        return std::vector<QString>(cells.size() + metric.thresholds.size(),
                                    qt_text(metric.format_value(std::nullopt)));
    }
    for (const ThresholdCount& count : stats.thresholds) {
        cells.push_back(percentage_text(count.percentage));
    }
    return cells;
}

// The worst frames' tail shares, as the table heads them.
constexpr std::array<const char*, 4> tail_shares{"10%", "5%", "1%", "0.1%"};

// What point `index` of a line is paired by with another's (difference.h):
// its frame number, or for a per-second line (CVVDP) its second's number (a
// run started part way into a second has a shorter first one, paired with
// the other run's whole one).
long long pairing_key(const MetricCurve& curve, std::size_t index) {
    return curve.starts.empty() ? static_cast<long long>(curve.frames[index]) : second_number(curve.starts[index]);
}

// `first` minus `second` at each point of `first` (difference.h), as the band
// draws it: in floats, NaN a gap.
std::vector<float> difference_of(const MetricCurve& first, const MetricCurve& second) {
    const std::vector<double> differences =
        first.starts.empty() ? frame_difference(first.frames, first.values, second.frames, second.values)
                             : second_difference(first.starts, first.values, second.starts, second.values);
    std::vector<float> drawn;
    drawn.reserve(differences.size());
    for (const double difference : differences) {
        drawn.push_back(static_cast<float>(difference));
    }
    return drawn;
}

}  // namespace

// ================================================================ a page

namespace {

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

ReadoutStyle readout_style(const std::string& readout, const std::string& corner, bool flip) {
    using Corner = ReadoutStyle::Corner;
    const Corner place = corner == "upper_right"   ? Corner::upper_right
                         : corner == "lower_left"  ? Corner::lower_left
                         : corner == "lower_right" ? Corner::lower_right
                                                   : Corner::upper_left;
    return {.compact = readout == "compact", .corner = place, .flip = flip};
}

MetricPage::MetricPage(const MetricDefinition& metric, QWidget* parent)
    : QWidget(parent), metric_(&metric), sign_(worst_is_high(metric) ? -1.0F : 1.0F) {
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
    curves_[series_id] = std::move(curve);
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
    curves_[series_id] = std::move(curve);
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
        if (curves_.erase(id) > 0) {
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
    std::map<int, MetricCurve> curves;
    for (auto& [id, curve] : curves_) {
        const auto found = renumbered.find(id);
        curves.emplace(found == renumbered.end() ? id : found->second, std::move(curve));
    }
    curves_ = std::move(curves);
    chart_->renumber(renumbered);
    refresh_difference();  // the order may have swapped which is first
    refresh_highlight();
}

void MetricPage::set_visible(int series_id, bool visible) {
    const auto found = curves_.find(series_id);
    if (found == curves_.end()) {
        return;
    }
    found->second.visible = visible;
    chart_->set_series_visible(series_id, visible);
    fit_hover_label();
    refresh_difference();
    refresh_highlight();
}

void MetricPage::set_label(int series_id, const QString& label) {
    const auto found = curves_.find(series_id);
    if (found == curves_.end() || found->second.label == label) {
        return;
    }
    found->second.label = label;
    fit_hover_label();
    refresh_difference();
}

void MetricPage::set_difference(bool on) {
    if (on != difference_on_) {
        difference_on_ = on;
        refresh_difference();
    }
}

std::optional<std::pair<int, int>> MetricPage::difference_pair() const {
    // The series' ids follow the table's order.
    std::vector<int> shown;
    for (const auto& [id, curve] : curves_) {
        if (curve.visible) {
            shown.push_back(id);
        }
    }
    if (shown.size() != 2) {
        return std::nullopt;
    }
    return std::pair(shown[0], shown[1]);
}

void MetricPage::refresh_difference() {
    if (batch_depth_ > 0) {
        difference_due_ = true;
        return;
    }
    const auto pair = difference_on_ ? difference_pair() : std::nullopt;
    if (!pair) {
        chart_->set_band(std::nullopt);
        return;
    }
    const MetricCurve* first = &curves_.at(pair->first);
    const MetricCurve* second = &curves_.at(pair->second);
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
    // From the shown lines with points among the frames, together: the runs
    // of one video share its times, a shorter line reaches only part of the
    // range, and a subsampled one without a point there is passed over.
    if (batch_depth_ > 0) {
        highlight_due_ = true;
        return;
    }
    std::optional<std::pair<double, double>> seconds;
    if (selected_frames_) {
        for (const auto& [id, curve] : curves_) {
            if (!curve.visible) {
                continue;
            }
            const auto [begin, end] = points_in_range(curve.frames, *selected_frames_, !curve.starts.empty());
            if (begin < end) {
                const auto [first, second] = time_span(curve, begin, end);
                seconds = seconds ? std::pair(std::min(seconds->first, first), std::max(seconds->second, second))
                                  : std::pair(first, second);
            }
        }
    }
    chart_->set_highlight(seconds);
}

std::optional<int> MetricPage::frame_at(double time) const {
    for (const auto& [id, curve] : curves_) {
        if (!curve.visible || curve.frames.empty()) {
            continue;
        }
        if (curve.starts.empty()) {
            return curve.frames[nearest_index_by_time(curve.times, time)];
        }
        // A per-second line: the frame as far into its second as `time` is,
        // counted up to the next second's first frame. The last second's
        // frames are not known: its first.
        const std::size_t second = second_at(curve, time);
        if (second + 1 >= curve.frames.size()) {
            return curve.frames[second];
        }
        const double start = curve.starts[second];
        const double length = curve.starts[second + 1] - start;
        const int count = curve.frames[second + 1] - curve.frames[second];
        const double into = length > 0 ? std::clamp((time - start) / length, 0.0, 1.0) : 0.0;
        return curve.frames[second] + std::clamp(static_cast<int>(into * count), 0, std::max(0, count - 1));
    }
    return std::nullopt;
}

const MetricCurve* MetricPage::curve(int series_id) const {
    const auto found = curves_.find(series_id);
    return found == curves_.end() ? nullptr : &found->second;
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

void MetricPage::update_no_data_label() { no_data_label_->setVisible(metric_named_ && curves_.empty()); }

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
        lines.append(QStringLiteral("Δ (%1 − %2) = -88.88").arg(labels[0], labels[1]));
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
    for (const auto& [id, curve] : curves_) {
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
    for (const auto& [id, curve] : curves_) {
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

std::map<std::string, std::optional<double>> MetricPage::other_values(const MetricCurve& curve, int frame,
                                                                      std::size_t index) {
    // The other metrics at this point: by index where they share the line's
    // frame numbers, by frame number where they do not.
    std::map<std::string, std::optional<double>> values;
    for (const MetricCurve::Other& other : curve.others) {
        const std::string key(other.metric->key);
        if (other.by_second) {
            values[key] = value_in_second(other.frames, other.values, other.seconds_end, frame);
        } else if (other.same_frames) {
            const double value = other.values[index];
            values[key] = std::isnan(value) ? std::nullopt : std::optional(value);  // NaN: not scored here
        } else {
            values[key] = value_at_frame(other.frames, other.values, frame);
        }
    }
    return values;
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

std::size_t MetricPage::find_hover_index(const MetricCurve& curve, double x, double y, double half_window) const {
    // The frame to report for the line at the pointer. Not merely the one
    // nearest in time, which makes a narrow dip hard to land on: of the
    // points within `half_window`, the one nearest in time at or below the
    // pointer's height, else the lowest (mirrored for a lower-is-better
    // metric: the worst frame either way).
    const std::span<const double> times = curve.times;
    const auto lo =
        static_cast<std::size_t>(std::lower_bound(times.begin(), times.end(), x - half_window) - times.begin());
    const auto hi =
        static_cast<std::size_t>(std::upper_bound(times.begin(), times.end(), x + half_window) - times.begin());
    if (lo >= hi) {
        return nearest_index_by_time(times, x);
    }
    if (std::isinf(y)) {
        // The graph's keys (ChartWidget::move_key_cursor): the frame at
        // their cursor itself, scored or not, never a dip near it.
        return nearest_index_by_time(times, x);
    }
    // Compared as 32-bit floats, as numpy compares the scores with the
    // pointer. NaN is never at or below it.
    const auto at_or_below = static_cast<float>(y * sign_);
    std::optional<std::size_t> nearest;
    double nearest_distance = 0;
    std::optional<std::size_t> lowest;
    float lowest_value = 0;
    for (std::size_t i = lo; i < hi; ++i) {
        const float value = curve.values[i] * sign_;
        if (value <= at_or_below) {
            const double distance = std::abs(times[i] - x);
            if (!nearest || distance < nearest_distance) {
                nearest = i;
                nearest_distance = distance;
            }
        }
        if (std::isfinite(value) && (!lowest || value < lowest_value)) {
            lowest = i;
            lowest_value = value;
        }
    }
    if (nearest) {
        return *nearest;
    }
    // Every point near the pointer missing this metric: the nearest frame in
    // time, whose readout says it has no value.
    return lowest ? *lowest : nearest_index_by_time(times, x);
}

std::optional<MetricPage::HoverPoint> MetricPage::find_shared_hover_point(const std::vector<const MetricCurve*>& shown,
                                                                         double x, double y, double x_per_pixel) const {
    // find_hover_index for several lines: one point for all of them, by the
    // same rule over their points together, whose moment and frame every
    // line's readout is of. Nothing when no line has a scored point near `x`.
    if (std::isinf(y)) {
        // The graph's keys (ChartWidget::move_key_cursor): the point nearest
        // their cursor in time, scored or not; the first line's of two as
        // near, the one the cursor steps along (ChartWidget::key_times).
        std::optional<HoverPoint> nearest;
        double nearest_distance = 0;
        for (const MetricCurve* curve : shown) {
            if (curve->times.empty()) {
                continue;
            }
            const std::size_t index = nearest_index_by_time(curve->times, x);
            const double distance = std::abs(curve->times[index] - x);
            if (!nearest || distance < nearest_distance) {
                nearest = HoverPoint{curve, index};
                nearest_distance = distance;
            }
        }
        return nearest;
    }
    const auto at_or_below = static_cast<float>(y * sign_);
    std::optional<HoverPoint> best;
    double best_distance = 0;
    std::optional<HoverPoint> fallback;
    float fallback_value = 0;
    for (const MetricCurve* curve : shown) {
        const std::span<const double> times = curve->times;
        const double half_window = std::max(step_of(times), x_per_pixel) * hover_search_steps;
        const auto lo = std::lower_bound(times.begin(), times.end(), x - half_window) - times.begin();
        const auto hi = std::upper_bound(times.begin(), times.end(), x + half_window) - times.begin();
        if (lo >= hi) {
            continue;
        }
        std::optional<std::ptrdiff_t> lowest;
        float lowest_value = 0;
        std::optional<std::ptrdiff_t> nearest;
        double nearest_distance = 0;
        for (auto i = lo; i < hi; ++i) {
            const float value = curve->values[static_cast<std::size_t>(i)] * sign_;
            if (std::isfinite(value) && (!lowest || value < lowest_value)) {
                lowest = i;
                lowest_value = value;
            }
            if (value <= at_or_below) {
                const double distance = std::abs(times[static_cast<std::size_t>(i)] - x);
                if (!nearest || distance < nearest_distance) {
                    nearest = i;
                    nearest_distance = distance;
                }
            }
        }
        if (lowest && (!fallback || lowest_value < fallback_value)) {
            fallback = HoverPoint{curve, static_cast<std::size_t>(*lowest)};
            fallback_value = lowest_value;
        }
        if (nearest && (!best || nearest_distance < best_distance)) {
            best = HoverPoint{curve, static_cast<std::size_t>(*nearest)};
            best_distance = nearest_distance;
        }
    }
    return best ? best : fallback;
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
    return QStringLiteral("Δ (%1 − %2) = %3")
        .arg(first_entry->label, second_entry->label, qt_text(metric_->format_delta(delta)));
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
    for (const auto& [id, curve] : curves_) {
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
        const std::optional<HoverPoint> anchor = find_shared_hover_point(curves, x, y, x_per_pixel);
        const double target = anchor ? anchor->curve->times[anchor->index] : x;  // nothing near: the pointer's time
        for (const auto& [entry, curve] : shown) {
            // The anchor's own line finds its own point: frames are in order, each once.
            const std::optional<std::size_t> index =
                anchor ? index_of_frame(*curve, anchor->curve->frames[anchor->index]) : std::nullopt;
            picks.emplace_back(entry, curve, index.value_or(nearest_index_by_time(curve->times, target)));
        }
        if (anchor) {
            result.cursor_time = target;
        }
    } else {
        const auto& [entry, curve] = shown.front();
        const double half_window = std::max(step_of(curve->times), x_per_pixel) * hover_search_steps;
        picks.emplace_back(entry, curve, find_hover_index(*curve, x, y, half_window));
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
    for (const auto& [id, curve] : curves_) {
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
            const auto after = std::upper_bound(curve->frames.begin(), curve->frames.end(), frame);
            if (after == curve->frames.begin()) {
                lines.append(readout_missing_frame(shown_label(*entry), frame));
                continue;
            }
            index = static_cast<std::size_t>(after - curve->frames.begin()) - 1;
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

namespace {

// Half a millisecond: a time typed to the millisecond is a frame's when it is
// this near it (as time_text rounds it), and the frames of rates under 1000
// fps are further apart.
constexpr double half_a_millisecond = 0.0005 + 1e-9;

// A line's points in time: each frame's time on a per-frame line, each
// second's start on a per-second one.
std::span<const double> point_times(const MetricCurve& curve) {
    return curve.starts.empty() ? curve.times : std::span<const double>(curve.starts);
}

}  // namespace

std::optional<double> MetricPage::time_of_frame(int frame) const {
    // From the first shown line whose frames reach `frame`, else the first
    // shown line at its own pace: the frame boxes reach the longest line's
    // last frame (frame_range). The first line alone answered before, so a
    // frame past its end was given its pace, not the longer line's time.
    const MetricCurve* chosen = nullptr;
    for (const auto& [id, curve] : curves_) {
        if (!curve.visible || curve.frames.empty() || point_times(curve).size() != curve.frames.size()) {
            continue;
        }
        if (chosen == nullptr || frame <= curve.frames.back()) {
            chosen = &curve;
        }
        if (frame <= curve.frames.back()) {
            break;
        }
    }
    if (chosen == nullptr) {
        return std::nullopt;
    }
    const MetricCurve& curve = *chosen;
    const std::span<const double> times = point_times(curve);
    // Between two points, as far between their times as between their frames.
    const auto after = std::upper_bound(curve.frames.begin(), curve.frames.end(), frame) - curve.frames.begin();
    const auto i = static_cast<std::size_t>(std::max<std::ptrdiff_t>(after - 1, 0));
    if (i + 1 >= curve.frames.size()) {
        // Past the last point: at the line's own pace.
        const double per_frame = curve.frames.size() > 1 && curve.frames.back() > curve.frames.front()
                                     ? (times.back() - times.front()) /
                                           static_cast<double>(curve.frames.back() - curve.frames.front())
                                     : 0.0;
        return times[i] + per_frame * static_cast<double>(frame - curve.frames[i]);
    }
    const double span = static_cast<double>(curve.frames[i + 1] - curve.frames[i]);
    return times[i] + (times[i + 1] - times[i]) * static_cast<double>(frame - curve.frames[i]) / span;
}

std::optional<int> MetricPage::frame_at_time(double seconds, bool at_or_after) const {
    // The first shown line the time is not past the end of answers, as the
    // first line with the frame does in time_of_frame (and as the Bitrate
    // Viewer has it since issue #140).
    std::optional<int> last;  // past every line's end: the latest last frame
    for (const auto& [id, curve] : curves_) {
        // As in time_of_frame: a line whose times are not one a frame (none,
        // say) is passed over, as its times index its frames below.
        if (!curve.visible || curve.frames.empty() || point_times(curve).size() != curve.frames.size()) {
            continue;
        }
        if (!curve.starts.empty()) {
            // A per-second line: its frames are not each known; the frame
            // that far into its second (frame_at), stepped to the side asked.
            const std::optional<int> frame = frame_at(seconds);
            if (!frame) {
                return std::nullopt;
            }
            const std::optional<double> time = time_of_frame(*frame);
            if (time && at_or_after && *time < seconds - half_a_millisecond) {
                return *frame + 1;
            }
            if (time && !at_or_after && *time > seconds + half_a_millisecond) {
                return *frame > 0 ? std::optional(*frame - 1) : std::nullopt;
            }
            return frame;
        }
        const std::span<const double> times = curve.times;
        if (seconds - half_a_millisecond > times.back()) {
            last = std::max(last.value_or(0), curve.frames.back());
            continue;
        }
        if (at_or_after) {
            const auto found = std::lower_bound(times.begin(), times.end(), seconds - half_a_millisecond);
            return curve.frames[static_cast<std::size_t>(found - times.begin())];
        }
        const auto found = std::upper_bound(times.begin(), times.end(), seconds + half_a_millisecond);
        return found == times.begin()
                   ? std::nullopt
                   : std::optional(curve.frames[static_cast<std::size_t>(found - times.begin()) - 1]);
    }
    return at_or_after ? std::nullopt : last;
}

std::pair<int, int> MetricPage::frame_range() const {
    std::optional<int> lo;
    std::optional<int> hi;
    for (const auto& [id, curve] : curves_) {
        if (!curve.visible || curve.frames.empty()) {
            continue;
        }
        lo = lo ? std::min(*lo, curve.frames.front()) : curve.frames.front();
        hi = hi ? std::max(*hi, curve.frames.back()) : curve.frames.back();
    }
    return {lo.value_or(0), hi.value_or(0)};
}

// ================================================================ the tab

GraphPanel::GraphPanel(VideoColors* colors, WriteQueue& writes, PanelExports& exports, Host& host, QWidget* parent)
    : QWidget(parent), exports_(exports), host_(host), colors_(colors) {
    dialogs = standard_dialogs(this);
    // The tabs and the statistics' means in the metrics' new order.
    connect(&metric_order_signal(), &MetricOrderSignal::changed, this, [this] {
        if (!entries_.empty()) {
            view_changed();
        }
    });
    connect(colors_, &VideoColors::looks_changed, this, [this] { on_video_looks_changed(); });
    // Made first: the pages, built before the bar it sits in, take its range.
    frame_controls_ = new FrameControls;
    connect(frame_controls_, &FrameControls::frame_requested, this, [this](int frame) { on_frame_requested(frame); });
    connect(frame_controls_, &FrameControls::range_changed, this, [this](bool finished) { on_range_changed(finished); });
    // Times on the page shown: its first shown line's.
    frame_controls_->set_timeline(FrameControls::Timeline{
        [this](int frame) -> std::optional<double> {
            const auto page = pages_.find(std::string(current_metric().key));
            return page == pages_.end() ? std::nullopt : page->second->time_of_frame(frame);
        },
        [this](double seconds, bool at_or_after) -> std::optional<int> {
            const auto page = pages_.find(std::string(current_metric().key));
            return page == pages_.end() ? std::nullopt : page->second->frame_at_time(seconds, at_or_after);
        }});
    // Exports of a feature-length run take seconds each: written off the
    // window's thread, so that the window does not freeze.
    file_writes_ = new FileWrites(writes, this);

    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(0, 0, 0, 0);
    // VML Modern: the other tabs' room around their cards (their layouts'
    // own, Fusion's 9), so that the cards line up from tab to tab and the
    // first one's top border is not drawn on the tab pane's line.
    theme::modern_margins(this, QMargins(9, 9, 9, 9));

    // At the top, one table that is both the list of lines and their
    // statistics, shared by every metric's page: the first column has each
    // line's colour, its tick box and its name. Four lines high at most,
    // scrolling beyond, so that a long list leaves room for the graph.
    // Its title on the hint's line, not above it, which took a line of its
    // own and the card's room for a title.
    auto* top = new QGroupBox;
    auto* top_layout = new QVBoxLayout(top);
    auto* top_title = new QLabel(app::tr("Series and statistics"));
    theme::set_role(top_title, "title");
    // Without it, nothing said the metric columns could be clicked, or that
    // the detail to their right was of the one clicked.
    stats_hint_ = new QLabel;
    stats_hint_->setWordWrap(true);  // with a frame range it says more: wrapped, not widening the window
    theme::style(stats_hint_, "color: {muted};");
    // The card's save button at its top right (issue #224): the statistics
    // shown, in Settings' Quick saves formats.
    stats_save_ = new SaveButton(app::tr("Save statistics"), SaveKind::data);
    stats_save_->why_not = [this] {
        return export_table().second.empty()                   ? nothing_shown_text()
               : exports_.quick_saves().data_formats().empty() ? no_format_text()
                                                               : QString();
    };
    stats_save_->describe = [this] {
        return quick_save_tooltip(app::tr("the statistics shown"), exports_.quick_saves().data_formats());
    };
    stats_save_->save = [this] { save_statistics(); };
    stats_save_->save_as = [this](QMenu& menu) {
        StatsMenu items;
        add_quick_grabs(menu, items, false, true);
        connect_menu(items);
    };
    auto* hint_row = new QHBoxLayout;
    hint_row->addWidget(top_title, 0, Qt::AlignTop);
    hint_row->addSpacing(12);
    hint_row->addWidget(stats_hint_, 1, Qt::AlignTop);
    hint_row->addWidget(stats_save_, 0, Qt::AlignTop);
    top_layout->addLayout(hint_row);
    stats_table_ = new QTableWidget;
    // Tab leaves the table for the next control; the arrows move between its cells.
    stats_table_->setTabKeyNavigation(false);
    stats_table_->setAccessibleName(app::tr("Series and statistics"));
    auto* swatches = new ColorSwatchDelegate(stats_table_);
    connect(swatches, &ColorSwatchDelegate::clicked, this, [this](int row) { choose_video_color(row); });
    stats_table_->setItemDelegateForColumn(0, swatches);
    remove_marks_ = new RemoveMarkDelegate(stats_table_);  // its items say their line, for the tooltip
    // A Videos row's line has no mark: its item has no text (refresh_stats_table).
    remove_marks_->absent = [](const QModelIndex& index) { return index.data().toString().isEmpty(); };
    RemoveMarkDelegate::track_hover(stats_table_);
    stats_table_->setEditTriggers(QAbstractItemView::NoEditTriggers);
    connect(stats_table_, &QTableWidget::itemChanged, this,
            [this](QTableWidgetItem* item) { on_stats_item_changed(item); });
    connect(stats_table_, &QTableWidget::cellClicked, this,
            [this](int row, int column) { on_stats_cell_clicked(row, column); });
    stats_table_->horizontalHeader()->setSectionsClickable(true);
    // A clicked cell would turn its heading bold; only the chosen metric's is.
    stats_table_->horizontalHeader()->setHighlightSections(false);
    connect(stats_table_->horizontalHeader(), &QHeaderView::sectionClicked, this,
            [this](int column) { on_stats_header_clicked(column); });
    stats_table_->setContextMenuPolicy(Qt::CustomContextMenu);
    connect(stats_table_, &QWidget::customContextMenuRequested, this,
            [this](const QPoint& position) { show_stats_menu(position); });
    top_layout->addWidget(stats_table_, 1);
    root->addWidget(top);

    // Below, a tab per metric a line has scores of (select_available_metric),
    // each with its full-width chart. Each chart keeps a pixmap of its
    // drawing, its main cost, so pages are built when first shown. Until a
    // line comes, the preferred metric's tab alone.
    tabs_ = new QuietTabWidget;
    pass_ctrl_tab_up(tabs_);  // Ctrl+Tab: the window's tabs; Ctrl+PgDn and PgUp: the metrics
    theme::set_role(tabs_, "segmented");
    // The metrics are pills in rows that wrap (TabPills), every name whole:
    // the tab bar, scrolling, cut one at an end. The bar stays, hidden.
    tabs_->tabBar()->hide();
    // The pills choose the metric, so the tab widget and its hidden bar (its
    // focus proxy) are no Tab stop: Tab would go to the hidden bar, which can't
    // take the focus, and stay where it was (the graph's Save), never reaching
    // the chart or the Go to frame row.
    tabs_->tabBar()->setFocusPolicy(Qt::NoFocus);
    tabs_->setFocusPolicy(Qt::NoFocus);
    const MetricDefinition& first = *find_metric(preferred_metric_);
    shown_metrics_ = {&first};
    tabs_->addTab(build_page(first), qt_text(first.label));
    connect(tabs_, &QTabWidget::currentChanged, this, [this](int index) { on_tab_changed(index); });
    metric_pills_ = new TabPills(tabs_->tabBar());
    metric_pills_->setAccessibleName(app::tr("Metrics"));
    // The chart and its readout one card, as the stats are
    // (theme::container); the metrics' pills a bar at the tab's top.
    QBoxLayout* graph_layout = nullptr;
    QWidget* graph_card = theme::container("card", false, &graph_layout);
    graph_card->setObjectName("graphCard");
    // The graph's save button, at the graph card's top right: the graph
    // shown as PNG. No arrow: its Save as... would only repeat the
    // graph's right-click menu (Graph as PNG..., Difference as CSV...).
    graph_save_ = new SaveButton(app::tr("Save graph"), SaveKind::picture);
    graph_save_->why_not = [this] { return shown_graph() ? QString() : nothing_shown_text(); };
    graph_save_->describe = [] {
        return app::tr("Save {what} in the export folder.", {{"what", app::tr("this graph as PNG")}});
    };
    graph_save_->save = [this] { save_graph(); };
    // The metrics' pills at the tab's top, above Series and statistics, in a bar as Worst Frames' is: one
    // place on every tab to change the metric in focus, which steers the statistics' column and detail as well
    // as the graph. "Metric" before them; both shown with them (show_metric_names).
    QBoxLayout* pills_row = nullptr;
    QWidget* metric_bar = theme::container("toolbar", true, &pills_row);
    metric_bar->setObjectName("graphMetricBar");
    metric_label_ = new QLabel(app::tr("Metric"));
    metric_label_->setObjectName("graphMetricLabel");
    pills_row->addWidget(metric_label_, 0);
    pills_row->addWidget(metric_pills_, 1);
    root->insertWidget(0, metric_bar);
    // The graph's save button stays the graph card's, at its top right.
    // The card's title on its hint's line, as Series and statistics' is, and
    // its save button at the right: one row. The hint is how to read the
    // graph, one line, cut with "..." where narrow and whole in its tooltip;
    // the scores at a frame float over the graph (MetricPage's readout).
    auto* graph_title = new QLabel(app::tr("Graph"));
    theme::set_role(graph_title, "title");
    graph_hint_ = new ElidedLabel;
    graph_hint_->setObjectName("graphHint");
    theme::style(graph_hint_, "color: {muted};");
    graph_hint_->set_text(
        app::tr("Hover for the scores at a frame. Scroll to zoom, drag to pan, Shift+drag to select frames, "
                "double-click to reset."),
        app::tr("Hover for the scores at a frame: the pointer locks onto the worst score near it, so dips are "
                "easy to hit.\nScroll to zoom, drag to pan, Shift+drag to select frames, double-click to reset."));
    auto* graph_row = new QHBoxLayout;
    graph_row->setContentsMargins(0, 0, 0, 6);
    graph_row->addWidget(graph_title, 0, Qt::AlignTop);
    graph_row->addSpacing(12);
    graph_row->addWidget(graph_hint_, 1, Qt::AlignTop);
    graph_row->addWidget(graph_save_, 0, Qt::AlignTop);
    graph_layout->addLayout(graph_row);
    show_metric_names(false);  // nothing scored yet
    graph_layout->addWidget(tabs_);
    root->addWidget(graph_card, 1);
    // Tab in reading order: the metrics' bar, now at the top though made after the statistics, then the
    // statistics' Save and table, then the graph's Save and the rest as they were.
    QWidget::setTabOrder(metric_pills_, stats_save_);
    QWidget::setTabOrder(stats_save_, stats_table_);
    QWidget::setTabOrder(stats_table_, graph_save_);
    root->addWidget(build_action_bar());

    metric_hint_ = new ElidedLabel;
    metric_hint_->set_text(app::tr("Calculate metrics or import a run file to view graphs."));
    root->addWidget(metric_hint_);

    setup_stats_table();
    cap_panel_heights();
}

GraphPanel::~GraphPanel() = default;

MetricPage* GraphPanel::build_page(const MetricDefinition& metric) {
    auto* page = new MetricPage(metric);
    page->set_readout_style(readout_style_);
    page->set_difference(difference_on_);
    page->set_selected_frames(selected_frames());
    connect(&page->chart(), &ChartWidget::hovered, this,
            [this, page](double x, double y) { page->on_hover(x, y, entries_); });
    connect(&page->chart(), &ChartWidget::range_dragged, this,
            [this, page](double start, double now, bool finished) { on_range_dragged(page, start, now, finished); });
    page->chart().setContextMenuPolicy(Qt::CustomContextMenu);
    connect(&page->chart(), &QWidget::customContextMenuRequested, this,
            [this, page](const QPoint& position) { show_graph_menu(*page, position); });
    if (!metrics_named_) {
        unname_chart(page->chart());  // no metric scored yet (show_metric_names)
        page->set_metric_named(false);
    }
    pages_[std::string(metric.key)] = page;
    return page;
}

void GraphPanel::show_metric_names(bool named) {
    // With nothing scored the tab still holds a page, the preferred metric's
    // (select_available_metric), but names no metric: neither its pill nor
    // its graph's axis, nor the note under the graph that no line has its
    // data. Shown, they named a metric with no scores, maybe one not part of
    // the run, over an empty graph (issue #320).
    const bool changed = named != metrics_named_;
    metrics_named_ = named;
    if (changed && stats_table_ != nullptr && stats_hint_ != nullptr) {
        setup_stats_table();  // its headings and "showing" line too
    }
    if (metric_pills_ != nullptr) {
        metric_pills_->setVisible(named);
        metric_label_->setVisible(named);
        metric_label_->parentWidget()->setVisible(named);  // the bar at the tab's top, not left empty
    }
    for (const auto& [key, page] : pages_) {
        if (named) {
            page->chart().set_y_axis_label(axis_title(*find_metric(key)));  // its accessible name too
        } else {
            unname_chart(page->chart());
        }
        page->set_metric_named(named);
    }
}

void GraphPanel::set_run_active(bool active) {
    run_active_ = active;
    update_metric_hint();  // with nothing scored, the hint says scores are coming
}

void GraphPanel::on_tab_changed(int index) {
    // Builds a page when first shown, and brings the table and the hint up
    // to date for it.
    if (index < 0 || index >= static_cast<int>(shown_metrics_.size())) {
        return;
    }
    build_current_page();
    if (!selecting_available_metric_) {
        preferred_metric_ = shown_metrics_[static_cast<std::size_t>(index)]->key;
        emit metric_changed(QString::fromStdString(preferred_metric_));
    }
    update_metric_hint();
    refresh_stats_table();
    refresh_page_controls();
}

void GraphPanel::build_current_page() {
    const int index = tabs_->currentIndex();
    const MetricDefinition& metric = current_metric();
    if (index < 0 || pages_.contains(std::string(metric.key))) {
        return;
    }
    MetricPage* page = build_page(metric);
    const bool blocked = tabs_->blockSignals(true);
    QWidget* placeholder = tabs_->widget(index);
    tabs_->removeTab(index);
    delete placeholder;
    tabs_->insertTab(index, page, qt_text(metric.label));
    tabs_->setCurrentIndex(index);
    tabs_->blockSignals(blocked);
    // Tab reaches its graph where it is read: after the graph's Save, before
    // the bar under it. Made after the window, it came last, after the status
    // line (Worst Frames and Video Compare place theirs the same way).
    QWidget::setTabOrder(graph_save_, &page->chart());
    // The runs already shown: lines are added only to the pages there are.
    const MetricPage::Batch batch(*page);
    for (const auto& [id, entry] : entries_) {
        page->set_curve(id, entry);
    }
}

void GraphPanel::set_readout_style(const ReadoutStyle& style) {
    readout_style_ = style;
    for (const auto& [key, page] : pages_) {
        page->set_readout_style(style);
        if (page->readout_shown()) {
            page->refresh_readout(entries_);  // in its new form; one not shown stays hidden
        }
    }
}

void GraphPanel::set_preferred_metric(const std::string& key) {
    preferred_metric_ = find_metric(key) != nullptr ? key : "vmaf";
    view_changed();
}

void GraphPanel::update_metric_hint() {
    // A note under the page: what the metric measures, as Add/remove metrics
    // says it (the first part of its tooltip, metric_tip), then how to read
    // its graph where that needs saying (XPSNR's infinity, CVVDP's seconds);
    // or with no line to show (a tab is shown only for a metric a line has),
    // how to get one. Every metric has one, so that the notes read alike.
    const MetricDefinition& metric = current_metric();
    QStringList parts;
    if (scored_metrics().empty()) {
        // During a run its scores are on the way: not a call to start one.
        parts << (run_active_ ? app::tr("Graphs appear here as each metric's scores arrive.")
                              : app::tr("Calculate metrics or import a run file to view graphs."));
    } else {
        parts << metric_tip(std::string(metric.key)).section(QStringLiteral("\n\n"), 0, 0);
        if (metric.can_be_infinite()) {
            parts << app::tr(infinity_note, {{"label", qt_text(metric.short_label)}, {"db", infinity_plot_db}});
        } else if (metric.kind == MetricKind::sequence) {
            parts << app::tr(cvvdp_note);
        }
    }
    parts.removeAll(QString());
    // One line on every metric's page, so that the graph keeps its height:
    // a longer note is cut at the line's end, whole in its tooltip. (Its
    // line kept when it is empty: the graph grew and shrank by a line at a
    // switch between metrics with a note and those without.)
    metric_hint_->setMinimumHeight(metric_hint_->fontMetrics().height());
    metric_hint_->set_text(parts.join(QLatin1Char(' ')));
}

bool GraphPanel::select_available_metric() {
    // The tabs of the metrics the lines have (the export's, scored_metrics),
    // or the preferred metric's alone while none has any. The preferred
    // metric (Settings.graph_metric) shown if a line has it, else the first
    // shown; the preference itself stays, to be shown when a line brings it.
    const MetricDefinition& preferred = *find_metric(preferred_metric_);
    std::vector<const MetricDefinition*> shown;
    for (const std::string& key : scored_metrics()) {
        shown.push_back(find_metric(key));
    }
    const bool scored = !shown.empty();
    if (!scored) {
        shown.push_back(&preferred);
    }
    const MetricDefinition& current =
        std::find(shown.begin(), shown.end(), &preferred) != shown.end() ? preferred : *shown.front();
    const bool changed = shown != shown_metrics_;
    if (changed) {
        set_metric_tabs(std::move(shown), current);
    }
    const auto at = std::find(shown_metrics_.begin(), shown_metrics_.end(), &current);
    selecting_available_metric_ = true;
    tabs_->setCurrentIndex(static_cast<int>(at - shown_metrics_.begin()));
    selecting_available_metric_ = false;
    show_metric_names(scored);
    update_metric_hint();
    return changed;
}

void GraphPanel::set_metric_tabs(std::vector<const MetricDefinition*> shown, const MetricDefinition& current) {
    // The tabs laid out again, `current`'s shown and built. A page built is
    // kept while its metric stays; one whose metric goes has no line left
    // and is deleted, with the stand-ins of pages never shown.
    // Taken out and put back, a kept page loses the focus its chart (or any
    // control of it) had: given back after, ringed if it was, so the keys
    // go on working where the user was (a run bringing a new metric).
    QPointer<QWidget> focus = QApplication::focusWidget();
    if (focus != nullptr && !tabs_->isAncestorOf(focus)) {
        focus = nullptr;
    }
    const bool ringed = focus != nullptr && keyboard::focus_visible();
    const bool blocked = tabs_->blockSignals(true);
    std::vector<QWidget*> old;
    while (tabs_->count() > 0) {
        old.push_back(tabs_->widget(0));
        tabs_->removeTab(0);
    }
    for (auto page = pages_.begin(); page != pages_.end();) {
        const bool stays = std::any_of(shown.begin(), shown.end(),
                                       [&page](const MetricDefinition* metric) { return metric->key == page->first; });
        page = stays ? std::next(page) : pages_.erase(page);
    }
    for (QWidget* widget : old) {
        if (std::none_of(pages_.begin(), pages_.end(), [widget](const auto& page) { return page.second == widget; })) {
            delete widget;
        }
    }
    shown_metrics_ = std::move(shown);
    for (const MetricDefinition* metric : shown_metrics_) {
        const auto page = pages_.find(std::string(metric->key));
        tabs_->addTab(page != pages_.end() ? static_cast<QWidget*>(page->second) : new QWidget, qt_text(metric->label));
    }
    const auto at = std::find(shown_metrics_.begin(), shown_metrics_.end(), &current);
    tabs_->setCurrentIndex(static_cast<int>(at - shown_metrics_.begin()));
    tabs_->blockSignals(blocked);
    metric_pills_->rebuild();  // now, not after the next event loop pass
    build_current_page();
    if (focus != nullptr && focus->isVisible()) {
        focus->setFocus(Qt::OtherFocusReason);
        if (ringed) {
            keyboard::set_focus_visible(true);
        }
    }
}

QWidget* GraphPanel::build_action_bar() {
    // The buttons under the graph, a toolbar of its own in VML Modern, in
    // groups a line apart: add saved results and export; go to a frame and
    // the range; the view (Difference). A video's worst frames and weak
    // segments are the Worst Frames tab's. The groups go on to another
    // line where the window is too narrow for them on one (a longer
    // language, a larger text size): on one, they made the tab wider than
    // the window at its least width, cutting off its right side.
    auto* bar = new WrapRow;
    theme::set_role(bar, "toolbar");
    FlowLayout* layout = bar->flow();
    // A run file's line on the graph, whatever its reference, the Videos
    // table left as it is (the Videos tab's Import run file... adds a row).
    auto* add_button = new QPushButton(app::tr("Import run file..."));
    connect(add_button, &QPushButton::clicked, this, [this] { on_add_saved_run(); });
    layout->addWidget(add_button);
    layout->add_separator(theme::separator());
    layout->addWidget(frame_controls_);  // made in the constructor
    layout->add_separator(theme::separator());
    // Usable once a page shows two lines (refresh_page_controls).
    difference_box_ = new QCheckBox(app::tr("Difference"));
    difference_box_->setEnabled(false);
    connect(difference_box_, &QCheckBox::toggled, this, [this](bool on) {
        difference_on_ = on;
        for (const auto& [key, page] : pages_) {
            page->set_difference(on);
        }
    });
    layout->addWidget(difference_box_);
    return bar;
}

void GraphPanel::on_frame_requested(int frame) {
    pages_.at(std::string(current_metric().key))->show_frame(frame, entries_);
}

std::optional<std::pair<int, int>> GraphPanel::selected_frames() const { return frame_controls_->selected_frames(); }

void GraphPanel::on_range_changed(bool finished) {
    // Every page built shades the range (a page built later takes it in
    // build_page). The statistics, which take far longer, come once a drag
    // ends, with the controls brought up to date.
    const std::optional<std::pair<int, int>> frames = selected_frames();
    for (const auto& [key, page] : pages_) {
        page->set_selected_frames(frames);
    }
    if (finished) {
        refresh_stats_table();
        refresh_page_controls();
    }
}

void GraphPanel::on_range_dragged(MetricPage* page, double start, double now, bool finished) {
    // While the drag lasts, the boxes and the shading follow the pointer.
    const std::optional<int> first = page->frame_at(start);
    const std::optional<int> last = page->frame_at(now);
    if (first && last) {
        frame_controls_->set_dragged_range(*first, *last, finished);
    }
}

void GraphPanel::refresh_page_controls() {
    // The controls under the graph brought up to date for the page shown:
    // the Go to frame box bounded by what is drawn, so that it cannot ask
    // for a frame no line has, the range boxes likewise, and the Difference
    // box usable where the page shows two lines. The save buttons greyed or
    // not for it.
    if (stats_save_ != nullptr && graph_save_ != nullptr) {  // made after the first pages are
        stats_save_->refresh();
        graph_save_->refresh();
    }
    const auto page = pages_.find(std::string(current_metric().key));
    if (page == pages_.end()) {
        return;
    }
    auto [lo, hi] = page->second->frame_range();
    hi = std::max(lo, hi);
    frame_controls_->set_bounds(lo, hi);
    const bool possible = page->second->difference_possible();
    difference_box_->setEnabled(possible);
    difference_box_->setToolTip(possible ? app::tr("Draws the first visible series minus the second, frame by frame, "
                                                   "in a band under the graph with its own scale.")
                                         : app::tr("Show exactly two series with this metric's data to draw their "
                                                   "difference."));
}

void GraphPanel::cap_panel_heights() {
    // The table held to four rows, measured from its own font and frame, so
    // that it fits at any text size or display scale. The room for the
    // sideways scroll bar is always kept, shown or not: each metric has its
    // own columns, so some metrics' tables scroll and others don't, and a
    // height that followed the bar moved the table and the graph below it
    // at a metric switch. (It also read the bar before the new columns were
    // laid out: a switch's height was the metric before's.)
    const int row_height = stats_table_->verticalHeader()->defaultSectionSize();
    const int header_height = stats_table_->horizontalHeader()->sizeHint().height();
    const int chrome = 2 * stats_table_->frameWidth() + stats_table_->horizontalScrollBar()->sizeHint().height();
    stats_table_->setMaximumHeight(header_height + visible_series_rows * row_height + chrome + 2);
}

const MetricDefinition& GraphPanel::current_metric() const {
    const int index = tabs_->currentIndex();
    return *shown_metrics_[static_cast<std::size_t>(index >= 0 ? index : 0)];
}

void GraphPanel::setup_stats_table() {
    // The columns: the series, the mean of every metric with a tab (the
    // comparison being made, so always there), then the selected metric's
    // statistics in full.
    const MetricDefinition& metric = current_metric();
    // A frame range named on the table itself, as its numbers are the
    // range's: said only in the hint, frames 0 to 0 set by two clicks of the
    // range boxes' arrows went unseen, and that frame's statistics were taken
    // for the whole video's.
    const std::optional<std::pair<int, int>> range = selected_frames();
    QStringList headers{range ? app::tr("Series, frames {first} to {last}",
                                        {{"first", range->first}, {"last", range->second}})
                              : app::tr("Series")};
    for (const MetricDefinition* each : shown_metrics_) {
        headers.append(qt_text(each->label));
    }
    for (const char* label : {N_("Median"), N_("StDev"), N_("Min"), N_("Max")}) {
        headers.append(app::tr(label));
    }
    for (const char* share : tail_shares) {
        headers.append(worst_is_high(metric) ? app::tr("{share} High", {{"share", share}})
                                             : app::tr("{share} Low", {{"share", share}}));
    }
    for (const Threshold& threshold : metric.thresholds) {
        headers.append(threshold_label(threshold));
    }
    headers.append(QString());  // the remove button
    for (int column = 1; column < stats_table_->columnCount(); ++column) {
        stats_table_->setItemDelegateForColumn(column, nullptr);  // the remove column's, where it was
    }
    stats_table_->setColumnCount(static_cast<int>(headers.size()));
    stats_table_->setHorizontalHeaderLabels(headers);
    // The remove button first, at the start of a line's row, where it is
    // seen; at the end of a wide table it was off to the side, or scrolled
    // out of view. Moved in the header only: every column keeps its number.
    const int remove_column = stats_table_->columnCount() - 1;
    stats_table_->setItemDelegateForColumn(remove_column, remove_marks_);
    QHeaderView* columns = stats_table_->horizontalHeader();
    columns->moveSection(columns->visualIndex(remove_column), 0);
    for (int column = 0; column < remove_column; ++column) {
        columns->moveSection(columns->visualIndex(column), column + 1);  // the rest in their own order after it
    }
    stats_table_->horizontalHeader()->setSectionResizeMode(QHeaderView::ResizeToContents);
    stats_table_->verticalHeader()->setVisible(false);
    // A plane's column (MetricDefinition::plane_of) too only where a line
    // has its scores, as every metric's: shown_metrics_ holds no other.
    for (int column = first_mean_column(); column < mean_column_end(); ++column) {
        QTableWidgetItem* head = stats_table_->horizontalHeaderItem(column);
        if (head == nullptr) {
            continue;
        }
        const MetricDefinition& spec = *shown_metrics_[static_cast<std::size_t>(column - first_mean_column())];
        const bool selected = spec.key == metric.key;
        // The axis label carries the unit ("PSNR (dB)"), which the heading
        // leaves off to keep the column narrow.
        const QString axis = qt_text(spec.axis_label);
        head->setToolTip((spec.kind == MetricKind::sequence
                              ? app::tr("{axis_label} of the whole video (not the mean of its seconds).\n",
                                        {{"axis_label", axis}})
                              : app::tr("Mean {axis_label} over all scored frames.\n", {{"axis_label", axis}})) +
                         (selected ? app::tr("Showing its detailed statistics.")
                                   : app::tr("Click this column to show detailed {label} statistics.",
                                             {{"label", qt_text(spec.label)}})));
        // Link-coloured: the columns that can be clicked look it.
        head->setForeground(theme::color(selected ? "link_selected" : "link"));
        QFont font;
        font.setBold(selected);
        head->setFont(font);
    }
    QString hint = app::tr("Click a metric column for its full statistics — showing {label}.",
                           {{"label", qt_text(metric.label)}});
    if (range) {
        hint = app::tr("Statistics of frames {first} to {last}.", {{"first", range->first}, {"last", range->second}}) +
               " " + hint;
        if (metric.kind == MetricKind::sequence) {
            hint += " " + app::tr("{label}'s statistics are of the whole seconds that contain these frames.",
                                  {{"label", qt_text(metric.label)}});
        }
    }
    // With nothing scored the table names no metric either (show_metric_names):
    // no headings, and no "showing" line, which named the preferred metric.
    stats_table_->horizontalHeader()->setVisible(metrics_named_);
    stats_hint_->setText(metrics_named_ ? hint : QString());
    // In the attention colour (stale's amber) and bold while a range is set
    // (see the Series heading above); the style set only when that changes,
    // not at every refresh (a run's progress refreshes the table).
    if (stats_hint_->property("vmlRanged").toBool() != range.has_value()) {
        stats_hint_->setProperty("vmlRanged", range.has_value());
        theme::style(stats_hint_, range ? "color: {stale}; font-weight: 600;" : "color: {muted};");
    }
}

QTableWidgetItem* GraphPanel::series_name_item(const SeriesEntry& entry) const {
    // The first cell: colour square, tick box and name in one, which makes
    // the table the list of lines too.
    auto* item = new QTableWidgetItem(shown_label(entry));
    item->setFlags(Qt::ItemIsEnabled | Qt::ItemIsUserCheckable | Qt::ItemIsSelectable);
    item->setCheckState(entry.visible ? Qt::Checked : Qt::Unchecked);
    // The square is the legend: the line's colour, and its dashes if it has any.
    item->setData(Qt::DecorationRole,
                  look_swatch({.color = entry.color, .dash = entry.dash}, 12, stats_table_->devicePixelRatioF()));
    QFont font = item->font();
    font.setBold(true);
    item->setFont(font);
    item->setForeground(theme::readable(entry.color));
    const QString hint = app::tr("Click the square to change this video's color or line, on every graph.");
    // The whole name where the cell shows it shortened.
    item->setToolTip(shown_label(entry) == entry.label ? hint : entry.label + "\n\n" + hint);
    return item;
}

void GraphPanel::choose_video_color(int row) {
    if (const std::optional<int> id = series_id_at_row(row); id && entries_.contains(*id)) {
        colors_->choose(color_path(*entries_.at(*id).result), this);
    }
}

VideoLook GraphPanel::look_of(const ComparisonResult& result) { return colors_->look_for(color_path(result)); }

void GraphPanel::on_video_looks_changed() {
    // Every line whose video's look changed in its new one, its statistics
    // untouched.
    populating_stats_ = true;
    int row = 0;
    for (auto& [id, entry] : entries_) {
        const VideoLook look = colors_->look_for(color_path(*entry.result));
        if (look.color != entry.color || look.dash != entry.dash) {
            entry.color = look.color;
            entry.dash = look.dash;
            for (const auto& [key, page] : pages_) {
                page->chart().set_series_look(id, look);
            }
            if (!view_stale_) {  // a table behind the lines is filled again from them (refresh_view)
                QTableWidgetItem* item = series_name_item(entry);
                item->setData(Qt::UserRole, id);
                stats_table_->setItem(row, 0, item);
            }
        }
        ++row;
    }
    populating_stats_ = false;
}

std::optional<int> GraphPanel::series_id_at_row(int row) const {
    const QTableWidgetItem* item = stats_table_->item(row, 0);
    const QVariant id = item == nullptr ? QVariant() : item->data(Qt::UserRole);
    return id.isValid() ? std::optional(id.toInt()) : std::nullopt;
}

void GraphPanel::on_stats_cell_clicked(int row, int column) {
    // The last column's mark (shown first) removes a line of no Videos row;
    // a metric's mean shows its statistics.
    if (is_mean_column(column)) {
        show_metric_detail(column - first_mean_column());
        return;
    }
    if (column != stats_table_->columnCount() - 1) {
        return;
    }
    const std::optional<int> id = series_id_at_row(row);
    if (id && entries_.contains(*id) && removable(entries_.at(*id).identity)) {
        remove_runs({*id});
    }
}

bool GraphPanel::removable(const std::string& identity) const {
    const std::vector<std::string> rows = host_.row_identities();
    return std::find(rows.begin(), rows.end(), identity) == rows.end();
}

void GraphPanel::on_stats_header_clicked(int column) {
    if (is_mean_column(column)) {
        show_metric_detail(column - first_mean_column());
    }
}

void GraphPanel::show_metric_detail(int index) {
    // The metric the table details is the graph's own, rather than one of
    // its own: they are two views of one metric, and must not disagree.
    if (index >= 0 && index < static_cast<int>(shown_metrics_.size()) && index != tabs_->currentIndex()) {
        tabs_->setCurrentIndex(index);
    }
}

void GraphPanel::on_stats_item_changed(QTableWidgetItem* item) {
    // A line's tick box in the table shows or hides it.
    if (populating_stats_ || item->column() != 0) {
        return;
    }
    const QVariant id = item->data(Qt::UserRole);
    if (id.isValid()) {
        set_visible(id.toInt(), item->checkState() == Qt::Checked);
        // Not the table: refreshing it would replace this item while it is
        // still being changed.
        refresh_page_controls();
    }
}

void GraphPanel::add_run(const Run& run) {
    if (add_series(run)) {
        series_changed();
    }
}

void GraphPanel::add_runs(const std::vector<Run>& runs) {
    bool changed = false;
    for (const Run& run : runs) {
        changed = add_series(run) || changed;
    }
    if (changed) {
        series_changed();
    }
}

bool GraphPanel::add_series(const Run& run) {
    // Adds or updates a line; whether anything changed. A line showing this
    // very result under this label is left alone: the window replaces a
    // result to change it, never edits it, and drawing every line again at
    // each visit to the tab would take 0.7 s with six two-hour videos.
    std::string identity = run.identity;
    if (identity.empty()) {
        // Without a row's identity, one line per test video (its path resolved
        // once: resolved_paths.h).
        identity = "path:" + platform::path_text(resolved_path(run.result->distorted));
    }
    // A test video scored without the film grain its stream asks for says so:
    // its scores are not those of the video viewers see. A film grain twin's
    // name ("film [without film grain]") says so already.
    const QString name = run.label.isEmpty() ? text_of(run.result->distorted.stem()) : run.label;
    const QString label = effective_film_grain(run.result->distorted_info).scoring == GrainScoring::without &&
                                  !name.endsWith(QString::fromUtf8(film_grain_variant_suffix(false)))
                              ? app::tr("{name} (without film grain)", {{"name", name}})
                              : name;
    // A resolution test's or a direction companion's made-up path: the
    // colour of the video it is.
    const std::filesystem::path path = color_path(*run.result);
    const VideoLook look = colors_->look_for(path);
    for (auto& [id, existing] : entries_) {
        if (existing.identity != identity) {
            continue;
        }
        if (existing.result == run.result && existing.label == label) {
            return false;
        }
        if (VideoColors::path_key(color_path(*existing.result)) != VideoColors::path_key(path)) {
            existing.color = look.color;
            existing.dash = look.dash;
        }
        existing.result = run.result;
        existing.label = label;
        existing.name = name;
        existing.means = metric_means(*run.result);
        existing.identical = identical_frame_counts(*run.result);
        existing.drawn = false;  // drawn again on the pages by refresh_view
        return true;
    }
    const int id = next_id_++;
    SeriesEntry entry{run.result, label, look.color, true, identity, metric_means(*run.result),
                      identical_frame_counts(*run.result)};
    entry.name = name;
    entry.dash = look.dash;
    entries_.emplace(id, std::move(entry));
    return true;
}

void GraphPanel::series_changed() {
    // The lines' order and names at once, as runs() gives them; the view
    // that shows them may wait.
    apply_order();
    refresh_shown_names();
    view_changed();
    emit lines_changed();
}

void GraphPanel::view_changed() {
    view_stale_ = true;
    if (isVisible()) {
        refresh_view();
    }
}

void GraphPanel::refresh_view() {
    // Hidden, the tab leaves all of this for when it is shown: at start-up,
    // each saved result found laid the table out again and sized every
    // page's readout for every line (more than a fifth of the window's
    // start-up with 41 videos).
    if (!view_stale_) {
        return;
    }
    view_stale_ = false;
    for (const auto& [key, page] : pages_) {
        const MetricPage::Batch batch(*page);
        for (const auto& [id, entry] : entries_) {
            if (entry.drawn) {
                page->set_label(id, shown_label(entry));
            } else {
                page->set_curve(id, entry);
            }
        }
    }
    for (auto& [id, entry] : entries_) {
        entry.drawn = true;
    }
    // After the lines: a page this builds draws every line itself.
    select_available_metric();
    refresh_stats_table();
    refresh_page_controls();
    // A readout shown tells the lines as they are now, a line added or given
    // new scores too, as it does a line ticked on (set_visible).
    for (const auto& [key, page] : pages_) {
        page->refresh_readout(entries_);
    }
}

void GraphPanel::showEvent(QShowEvent* event) {
    QWidget::showEvent(event);
    refresh_view();
}

void GraphPanel::set_order(std::vector<std::string> identities) {
    order_ = std::move(identities);
    if (apply_order()) {
        view_changed();
    }
}

bool GraphPanel::apply_order() {
    // The lines given new ids in the order wanted, as every page and the
    // table go by id; whether any moved.
    std::map<std::string, std::size_t> position;
    for (std::size_t index = 0; index < order_.size(); ++index) {
        position.emplace(order_[index], index);
    }
    std::vector<int> wanted;
    for (const auto& [id, entry] : entries_) {
        wanted.push_back(id);
    }
    const auto place = [&](int id) {
        const auto found = position.find(entries_.at(id).identity);
        return std::pair(found == position.end() ? order_.size() : found->second, id);
    };
    if (std::is_sorted(wanted.begin(), wanted.end(), [&](int a, int b) { return place(a) < place(b); })) {
        return false;
    }
    std::stable_sort(wanted.begin(), wanted.end(), [&](int a, int b) { return place(a) < place(b); });
    std::map<int, int> renumbered;
    std::map<int, SeriesEntry> entries;
    for (const int old : wanted) {
        renumbered.emplace(old, next_id_);
        entries.emplace(next_id_++, std::move(entries_.at(old)));
    }
    entries_ = std::move(entries);
    for (const auto& [key, page] : pages_) {
        page->renumber(renumbered);
    }
    return true;
}

bool GraphPanel::remove_by_path(const std::filesystem::path& distorted) {
    // A test video's line, when its row goes: left, it would show a
    // comparison just discarded, with no row to remove it from.
    for (const auto& [id, entry] : entries_) {
        if (same_path(entry.result->distorted, distorted)) {
            remove_runs({id});
            return true;
        }
    }
    return false;
}

bool GraphPanel::remove_by_identity(const std::string& identity) {
    for (const auto& [id, entry] : entries_) {
        if (entry.identity == identity) {
            remove_runs({id});
            return true;
        }
    }
    return false;
}

void GraphPanel::remove_by_identities(const std::vector<std::string>& identities,
                                      const std::vector<std::filesystem::path>& paths) {
    // remove_by_identity for each, or for one not found remove_by_path for
    // the path beside it (a line added by path). The table, the frame range
    // and the pages brought up to date once: one at a time, three hundred
    // lines would take 12 s.
    std::map<std::string, int> by_identity;
    for (const auto& [id, entry] : entries_) {
        by_identity.emplace(entry.identity, id);
    }
    std::vector<int> chosen;
    for (std::size_t i = 0; i < identities.size(); ++i) {
        std::optional<int> id;
        if (const auto found = by_identity.find(identities[i]); found != by_identity.end()) {
            id = found->second;
        } else if (i < paths.size()) {
            for (const auto& [candidate, entry] : entries_) {
                if (std::find(chosen.begin(), chosen.end(), candidate) == chosen.end() &&
                    same_path(entry.result->distorted, paths[i])) {
                    id = candidate;
                    break;
                }
            }
        }
        if (id && std::find(chosen.begin(), chosen.end(), *id) == chosen.end()) {
            chosen.push_back(*id);
        }
    }
    remove_runs(chosen);
}

void GraphPanel::remove_runs(const std::vector<int>& series_ids) {
    std::vector<int> removed;
    for (const int id : series_ids) {
        const auto found = entries_.find(id);
        if (found == entries_.end()) {
            continue;
        }
        entries_.erase(found);
        removed.push_back(id);
    }
    if (removed.empty()) {
        return;
    }
    const bool none_left = entries_.empty();
    if (none_left) {
        frame_controls_->forget_range();  // a range of frames of no video
    }
    for (const auto& [key, page] : pages_) {
        page->remove_curves(removed);
        if (none_left) {
            page->set_selected_frames(std::nullopt);
        }
    }
    refresh_shown_names();
    view_changed();
    emit lines_changed();
}

void GraphPanel::set_video_name_rule(const VideoNameRule& rule) {
    name_rule_ = rule;
    refresh_shown_names();
    view_changed();
}

void GraphPanel::refresh_shown_names() {
    std::vector<QString> names;
    names.reserve(entries_.size());
    for (const auto& [id, entry] : entries_) {
        names.push_back(entry.name.isEmpty() ? entry.label : entry.name);
    }
    const std::vector<QString> shown = shown_video_names(names, name_rule_);
    std::size_t index = 0;
    for (auto& [id, entry] : entries_) {
        const QString& name = shown[index++];
        // The film grain note kept: it is not a part of the name.
        entry.shown = entry.name.isEmpty() || entry.label == entry.name
                          ? name
                          : app::tr("{name} (without film grain)", {{"name", name}});
    }
}

void GraphPanel::set_series_visible(int series_id, bool visible) {
    set_visible(series_id, visible);
    refresh_stats_table();
    refresh_page_controls();
}

void GraphPanel::set_visible(int series_id, bool visible) {
    const auto found = entries_.find(series_id);
    if (found == entries_.end() || found->second.visible == visible) {
        return;
    }
    found->second.visible = visible;
    for (const auto& [key, page] : pages_) {
        page->set_visible(series_id, visible);
        page->refresh_readout(entries_);
    }
}

void GraphPanel::refresh_theme() { view_changed(); }

void GraphPanel::refresh_stats_table() {
    // A row per line (shown or not: the table is the list of lines, and a
    // hidden one needs its row to be ticked again), the mean of every metric
    // with a tab, and the selected metric's statistics.
    populating_stats_ = true;
    setup_stats_table();
    const MetricDefinition& metric = current_metric();
    const MetricPage* page = pages_.at(std::string(metric.key));
    const auto number_item = [](const QString& text) {
        // Right-aligned in a monospaced face: near-equal numbers (SSIM's
        // 0.9938 against 0.9699) differ in digits that line up.
        auto* item = new QTableWidgetItem(text);
        item->setTextAlignment(Qt::AlignRight | Qt::AlignVCenter);
        item->setFont(QFont(QString::fromLatin1(number_font_family), QFont().pointSize()));
        return item;
    };
    // A frame range's statistics (issue #17), or the whole video's.
    const std::optional<std::pair<int, int>> range = selected_frames();
    stats_table_->setRowCount(static_cast<int>(entries_.size()));
    std::set<std::string> with_rows;  // the lines of Videos rows, which have no remove mark
    for (std::string& identity : host_.row_identities()) {
        with_rows.insert(std::move(identity));
    }
    int row = 0;
    for (const auto& [id, entry] : entries_) {
        QTableWidgetItem* name = series_name_item(entry);
        name->setData(Qt::UserRole, id);
        stats_table_->setItem(row, 0, name);
        // Every metric's mean, its page built or not: a page not yet shown
        // must not decide what the comparison says.
        for (int column = first_mean_column(); column < mean_column_end(); ++column) {
            const MetricDefinition& spec = *shown_metrics_[static_cast<std::size_t>(column - first_mean_column())];
            const std::string key(spec.key);
            const auto mean = entry.means.find(key);
            const std::optional<double> value = range ? range_mean(*entry.result, spec, *range)
                                                : (mean == entry.means.end() ? std::nullopt : mean->second);
            QTableWidgetItem* item = number_item(qt_text(spec.format_value(value)));
            const auto whole_identical = entry.identical.find(key);
            const long long identical = range ? identical_in_range(*entry.result, key, *range)
                                              : (whole_identical == entry.identical.end() ? 0 : whole_identical->second);
            if (identical > 0) {
                item->setToolTip(app::tr("{identical} frames identical to the reference are included in the XPSNR "
                                         "sequence average: zero distortion, with their frames included in the count.",
                                         {{"identical", identical}}));
            }
            if (range && spec.kind == MetricKind::sequence && entry.result->has_metric(key)) {
                item->setToolTip(app::tr("{label} scores whole videos only: it has no score for part of one.",
                                         {{"label", qt_text(spec.label)}}));
            }
            const bool selected = spec.key == metric.key;
            item->setBackground(selected ? theme::selected_column() : theme::color("mean_tint"));
            if (selected) {
                QFont font = item->font();
                font.setBold(true);
                item->setFont(font);
            } else {
                // After what the cell's own tooltip says, if anything.
                const QString click = app::tr("Click this column to show detailed {label} statistics.",
                                              {{"label", qt_text(spec.label)}});
                item->setToolTip(item->toolTip().isEmpty() ? click : item->toolTip() + "\n" + click);
            }
            stats_table_->setItem(row, column, item);
        }
        const int detail_start = mean_column_end();
        std::vector<QString> cells;
        if (const MetricCurve* curve = page->curve(id)) {
            // At the metric's own precision (SSIM's whole range is 0-1); the
            // mean has its own column.
            const std::vector<QString> stats =
                statistics_cells(range ? stats_of(scores_in_range(*curve, *range), metric) : curve->stats, metric);
            cells.assign(stats.begin() + 1, stats.end());
        } else {
            cells.assign(static_cast<std::size_t>(stats_table_->columnCount() - detail_start - 1), QString());
        }
        for (std::size_t i = 0; i < cells.size(); ++i) {
            // Bold as the selected metric's mean is: they are its statistics,
            // set apart from the other metrics' means.
            QTableWidgetItem* item = number_item(cells[i]);
            QFont font = item->font();
            font.setBold(true);
            item->setFont(font);
            stats_table_->setItem(row, detail_start + static_cast<int>(i), item);
        }
        // A plain item, handled by cellClicked: a button in the cell would be
        // drawn over the first column before the widths settled.
        // Its text as the Python app's table had it; drawn by remove_marks_.
        // A line of a Videos row has none: it is hidden with its tick box,
        // and goes with its row. Its cell is there all the same, empty, so
        // the column keeps its width.
        auto* remove = new QTableWidgetItem;
        remove->setFlags(Qt::ItemIsEnabled);
        if (!with_rows.contains(entry.identity)) {
            remove->setText(QStringLiteral("✕"));
            remove->setToolTip(app::tr("Remove {label} from the graph", {{"label", entry.label}}));
            remove->setData(Qt::AccessibleTextRole, remove->toolTip());
        }
        stats_table_->setItem(row, stats_table_->columnCount() - 1, remove);
        ++row;
    }
    populating_stats_ = false;
    cap_panel_heights();
}

// -------------------------------------------------------------- exports

std::vector<GraphPanel::ShownStats> GraphPanel::shown_stats() {
    const MetricDefinition& metric = current_metric();
    const MetricPage* page = pages_.at(std::string(metric.key));
    // The table's statistics: of a frame range when one is chosen (issue #17).
    const std::optional<std::pair<int, int>> range = selected_frames();
    std::vector<ShownStats> shown;
    for (const auto& [id, curve] : page->curves()) {
        const auto entry = entries_.find(id);
        if (!curve.visible || entry == entries_.end()) {
            continue;
        }
        std::optional<double> whole;
        if (metric.kind == MetricKind::sequence && !range) {
            // No whole-video score for part of a video.
            if (const auto overall = entry->second.means.find(std::string(metric.key));
                overall != entry->second.means.end()) {
                whole = overall->second;
            }
        }
        shown.push_back(
            {&entry->second, range ? stats_of(scores_in_range(curve, *range), metric) : curve.stats, whole});
    }
    return shown;
}

ExportTable GraphPanel::export_table() {
    // The exported image's table: its headings, and (label, look, cells)
    // for each line drawn on the chart.
    const MetricDefinition& metric = current_metric();
    const std::vector<ShownStats> shown = shown_stats();
    if (shown.empty()) {
        return {};
    }
    // The statistics' own names, in English as in the Python app's image.
    std::vector<QString> headers{app::tr("Series"), "Mean", "Median", "StDev", "Min", "Max"};
    for (const char* share : tail_shares) {
        headers.push_back(QString::fromLatin1(share) + (worst_is_high(metric) ? " High" : " Low"));
    }
    // The metric's bands, not the first line's: a line with no scored frame
    // has none.
    for (const Threshold& threshold : metric.thresholds) {
        headers.push_back(threshold_label(threshold));
    }
    const bool per_video = metric.kind == MetricKind::sequence;
    if (per_video) {
        // The first statistic would be the mean of the seconds, which is not
        // CVVDP's score: the whole video's JOD takes its place.
        headers[1] = app::tr("Whole video");
    }
    std::vector<std::tuple<QString, VideoLook, std::vector<QString>>> rows;
    for (const ShownStats& line : shown) {
        std::vector<QString> cells = statistics_cells(line.stats, metric);
        if (per_video) {
            cells[0] = qt_text(metric.format_value(line.whole));
        }
        rows.emplace_back(line.entry->label, VideoLook{.color = line.entry->color, .dash = line.entry->dash},
                          std::move(cells));
    }
    return {std::move(headers), std::move(rows)};
}

QString GraphPanel::export_title() const {
    const MetricDefinition& metric = current_metric();
    QString title = app::tr("{label} vs time", {{"label", qt_text(metric.label)}});
    if (metric.can_be_infinite()) {
        title += app::tr(" — ∞ plotted at {db:g} dB (display only)", {{"db", infinity_plot_db}});
    }
    if (const std::optional<std::pair<int, int>> frames = selected_frames()) {
        title += app::tr(" — frames {first} to {last}", {{"first", frames->first}, {"last", frames->second}});
    }
    return title;
}

QPixmap GraphPanel::render_export_image(const QString& title) {
    // The chart with its title, and the lines' statistics keyed by colour.
    refresh_view();  // drawn while the tab is hidden too (the tab bar's Export panel)
    return export_image(pages_.at(std::string(current_metric().key))->chart(), title.isEmpty() ? export_title() : title,
                        export_table(), font(), exports_.export_colours());
}

QPixmap GraphPanel::render_export_image(const std::string& key, const std::vector<std::string>& identities,
                                        QSize size) {
    // Only a metric with a tab: one a line has scores of (scored_metrics).
    refresh_view();  // drawn while the tab is hidden too (graph_bundle.h)
    const auto metric = std::find_if(shown_metrics_.begin(), shown_metrics_.end(),
                                     [&key](const MetricDefinition* each) { return each->key == key; });
    if (metric == shown_metrics_.end()) {
        return {};
    }
    const int shown_page = tabs_->currentIndex();
    tabs_->setCurrentIndex(static_cast<int>(metric - shown_metrics_.begin()));  // builds the page when first shown
    std::map<int, bool> was_visible;
    for (const auto& [id, entry] : entries_) {
        was_visible[id] = entry.visible;
    }
    for (const auto& [id, visible] : was_visible) {
        set_visible(id, identities.empty() || std::find(identities.begin(), identities.end(),
                                                        entries_.at(id).identity) != identities.end());
    }
    ChartWidget& chart = pages_.at(key)->chart();
    const QSize own = chart.size();
    chart.resize(size);
    QPixmap image = render_export_image();
    chart.resize(own);
    for (const auto& [id, visible] : was_visible) {
        set_visible(id, visible);
    }
    tabs_->setCurrentIndex(shown_page);
    return image;
}

std::vector<std::string> GraphPanel::scored_metrics() const {
    std::vector<std::string> keys;
    for (const MetricDefinition* metric : shown_metrics()) {
        const std::string key(metric->key);
        if (std::any_of(entries_.begin(), entries_.end(),
                        [&key](const auto& item) { return item.second.result->has_metric(key); })) {
            keys.push_back(key);
        }
    }
    return keys;
}

std::string saved_run_identity(const std::filesystem::path& file) {
    std::error_code error;
    const std::filesystem::path resolved =
        std::filesystem::weakly_canonical(std::filesystem::absolute(file, error), error);
    return "saved-file:" + platform::path_text(resolved);
}

void GraphPanel::on_add_saved_run() {
    // A saved run's line.
    const QString chosen = dialogs.open_file(
        app::tr("Import run file"),
        app::tr("Run files (*{suffix})",
                {{"suffix", QString::fromUtf8(result_suffix.data(), static_cast<int>(result_suffix.size()))}}));
    if (chosen.isEmpty()) {
        return;
    }
    const std::filesystem::path path = path_of(chosen);
    try {
        auto [result, label] = load_run(path);
        add_run({std::make_shared<const ComparisonResult>(std::move(result)), QString::fromStdString(label),
                 saved_run_identity(path)});
    } catch (const RunFileError& error) {
        exports_.notify_failed(app::tr("Not imported: {file}", {{"file", QFileInfo(chosen).fileName()}}),
                               tr_message(QString::fromStdString(error.what())));
    }
}

QString GraphPanel::export_stem() const {
    // Named after the test video whose line it shows (its label, as the line
    // is named), or after the reference when the lines are of several.
    const std::string key(current_metric().key);
    const SeriesEntry* first = nullptr;
    int lines = 0;
    for (const auto& [id, entry] : entries_) {  // in the order shown
        if (entry.visible && entry.result->has_metric(key)) {
            first = first ? first : &entry;
            ++lines;
        }
    }
    return !first ? QStringLiteral("comparison") : lines == 1 ? first->label : text_of(first->result->source.stem());
}

QString GraphPanel::statistics_stem() const {
    return export_stem() + "_" + QString::fromStdString(std::string(current_metric().key)) + "_statistics";
}

std::string GraphPanel::statistics_text(bool json) {
    const MetricDefinition& metric = current_metric();
    const std::string key(metric.key);
    std::string text;
    if (json) {
        // As the per-frame scores' JSON: the columns, then a list a row. The
        // columns are keys, not the table's translated headings: "label",
        // "mean" ("score", the whole video's, for a per-video metric), the
        // score summary's statistics, then the score bands; the cells
        // numbers (json_number), null where a line has no scored frame.
        using Json = nlohmann::ordered_json;
        const bool per_video = metric.kind == MetricKind::sequence;
        Json columns = Json::array({"label", per_video ? "score" : "mean"});
        for (const std::string& stat : score_stat_keys()) {
            columns.push_back(stat);
        }
        for (const Threshold& threshold : metric.thresholds) {
            columns.push_back(threshold_label(threshold).toStdString());
        }
        Json list = Json::array();
        for (const ShownStats& line : shown_stats()) {
            const bool scored = line.stats.count > 0;
            const std::optional<double> first = per_video ? line.whole
                                                : scored  ? std::optional<double>(line.stats.mean)
                                                          : std::nullopt;
            Json row = Json::array({line.entry->label.toStdString(), json_number(first)});
            for (const std::string& stat : score_stat_keys()) {
                row.push_back(scored ? json_number(score_stat(line.stats, stat)) : Json(nullptr));
            }
            for (std::size_t band = 0; band < metric.thresholds.size(); ++band) {
                row.push_back(scored && band < line.stats.thresholds.size()
                                  ? json_number(line.stats.thresholds[band].percentage)
                                  : Json(nullptr));
            }
            list.push_back(std::move(row));
        }
        const std::optional<std::pair<int, int>> range = selected_frames();
        nlohmann::ordered_json frames = nullptr;
        if (range) {
            frames = {{"first_frame", range->first}, {"last_frame", range->second}};
        }
        text = python_json_dumps(nlohmann::ordered_json{
                   {"metric", key}, {"frames", frames}, {"columns", columns}, {"rows", list}}) +
               "\n";
    } else {
        const auto [headers, rows] = export_table();
        // A cell with a comma or a quote in quotes, its quotes doubled.
        const auto cell = [](const QString& value) {
            if (!value.contains(QLatin1Char(',')) && !value.contains(QLatin1Char('"'))) {
                return value.toStdString();
            }
            QString quoted = value;
            quoted.replace(QStringLiteral("\""), QStringLiteral("\"\""));
            return ("\"" + quoted + "\"").toStdString();
        };
        std::string lines;
        for (std::size_t i = 0; i < headers.size(); ++i) {
            lines += (i > 0 ? "," : "") + cell(headers[i]);
        }
        lines += "\r\n";  // as every CSV of the app's
        for (const auto& [label, colour, cells] : rows) {
            lines += cell(label);
            for (const QString& value : cells) {
                lines += "," + cell(value);
            }
            lines += "\r\n";
        }
        text = lines;
    }
    return text;
}

void GraphPanel::export_statistics(bool json) {
    if (export_table().second.empty()) {
        return;
    }
    const QString suggested = suggested_file_name(statistics_stem(), json ? ".json" : ".csv");
    const QString path = dialogs.save_file(app::tr("Export statistics"), suggested,
                                           json ? app::tr("JSON file (*.json)") : app::tr("CSV file (*.csv)"));
    if (path.isEmpty()) {
        return;
    }
    const std::string text = statistics_text(json);
    report_to(exports_.reporter(), save_as(path, [&text](const QString& out) { return write_export_file(out, text); }));
}

void GraphPanel::save_statistics() {
    if (export_table().second.empty()) {
        return;
    }
    const QuickSaves saves = exports_.quick_saves();
    saves.save_in_export_folder(
        data_files(statistics_stem(), saves.data_formats(),
                   [this](const std::string& format) { return statistics_text(format == "json"); }),
        exports_.reporter());
}

bool GraphPanel::shown_graph() const {
    const auto page = pages_.find(std::string(current_metric().key));
    return page != pages_.end() && page->second->chart().has_data();
}

QString GraphPanel::png_name() const {
    return suggested_file_name(export_stem() + "_" + QString::fromStdString(std::string(current_metric().key)), ".png");
}

void GraphPanel::save_graph() {
    // The graph as PNG alone (issue #261): the difference the band shows is
    // the Save as... menu's own item (on_export_difference).
    if (!shown_graph()) {
        return;
    }
    exports_.quick_saves().save_in_export_folder({image_file(png_name(), [this] { return render_export_image(); })},
                                                 exports_.reporter());
}

void GraphPanel::on_export_png() {
    const std::optional<QString> title = ask_graph_title(dialogs, app::tr("Export graph"), export_title());
    if (!title) {
        return;
    }
    const QString path = dialogs.save_file(app::tr("Export graph"), png_name(), app::tr("PNG image (*.png)"));
    report_to(exports_.reporter(), save_as(path, [this, &title](const QString& out) {
                  return write_image_file(out, render_export_image(*title).toImage());
              }));
}

void GraphPanel::on_export_difference() {
    // The difference the band shows, of the page in view: the two lines'
    // every metric, first minus second, as CSV, off the window's thread (a
    // feature-length run's is big).
    const std::optional<std::pair<int, int>> pair = difference_on_ ? shown_difference_pair() : std::nullopt;
    if (!pair) {
        return;
    }
    const QString path =
        dialogs.save_file(app::tr("Export the difference"), difference_name(*pair), app::tr("CSV file (*.csv)"));
    if (!path.isEmpty()) {
        write_difference(*pair, path);
    }
}

QString GraphPanel::difference_name(const std::pair<int, int>& pair) const {
    // Named after the two test videos, as the command line's --difference
    // names it: a line's label carries " (saved)" and the like. Two runs of
    // one video, or one with no file, keep the lines' labels.
    const SeriesEntry& first = entries_.at(pair.first);
    const SeriesEntry& second = entries_.at(pair.second);
    const std::string first_name = platform::path_text(first.result->distorted.stem());
    const std::string second_name = platform::path_text(second.result->distorted.stem());
    const bool by_video = !first_name.empty() && !second_name.empty() && first_name != second_name;
    return QString::fromStdString(
        safe_filename_stem(by_video ? difference_label(first_name, second_name)
                                    : difference_label(first.label.toStdString(), second.label.toStdString())) +
        ".csv");
}

void GraphPanel::write_difference(const std::pair<int, int>& pair, const QString& path) {
    // Off the window's thread (a feature-length run's is big), said on the
    // indicator once written.
    const QString description = app::tr("export {name}", {{"name", name_of(path_of(path))}});
    file_writes_->submit(
        description,
        [first = entries_.at(pair.first).result, second = entries_.at(pair.second).result, out = path_of(path)] {
            export_difference_csv(*first, *second, out);
        },
        [this, path, description](const QString& error) {
            report_to(exports_.reporter(),
                      error.isEmpty()
                          ? ExportOutcome{QStringList{path}, {}, {}}
                          : ExportOutcome{{},
                                          tr_message(error),
                                          app::tr("Could not {description}: {error}",
                                                  {{"description", description}, {"error", tr_message(error)}})});
        });
}

std::optional<std::pair<int, int>> GraphPanel::shown_difference_pair() const {
    const auto page = pages_.find(std::string(current_metric().key));
    return page == pages_.end() ? std::nullopt : page->second->difference_pair();
}

std::vector<std::string> GraphPanel::selected_identities() {
    refresh_view();  // the table's rows as the lines are now
    std::set<int> rows;
    for (const QModelIndex& index : stats_table_->selectionModel()->selectedIndexes()) {
        rows.insert(index.row());
    }
    std::vector<std::string> identities;
    for (const int row : rows) {
        if (const QTableWidgetItem* item = stats_table_->item(row, 0)) {
            const auto entry = entries_.find(item->data(Qt::UserRole).toInt());
            if (entry != entries_.end()) {
                identities.push_back(entry->second.identity);
            }
        }
    }
    return identities;
}

void GraphPanel::fill_stats_menu(QMenu& menu, int row, StatsMenu& items, bool graph) const {
    // The archive of the clicked line's video first, as the Videos table's
    // menu has it, where the window can export it on its own (not a line of
    // a saved run loaded), of what Settings' Exports include and named
    // after it; then the quick grabs. Every video's archive is the tab
    // bar's Export panel's.
    if (const QTableWidgetItem* item = stats_table_->item(row, 0)) {
        const auto entry = entries_.find(item->data(Qt::UserRole).toInt());
        if (entry != entries_.end()) {
            items.identity = entry->second.identity;
        }
    }
    const std::vector<std::string> chosen = host_.export_items();
    const bool anything = !export_contents(chosen).isEmpty();
    if (!items.identity.empty() && host_.video_exportable(items.identity)) {
        items.this_video = menu.addAction(export_action_text(ExportScope::this_video, chosen));
        items.this_video->setEnabled(anything);
    }
    add_quick_grabs(menu, items, graph, true);
}

void GraphPanel::add_quick_grabs(QMenu& menu, StatsMenu& items, bool graph, bool statistics) const {
    // What the page shows: offered where it shows something.
    const auto page = pages_.find(std::string(current_metric().key));
    const bool shown = page != pages_.end() && page->second->chart().has_data();
    if (!shown) {
        return;
    }
    if (!menu.isEmpty()) {
        menu.addSeparator();
    }
    if (graph) {
        items.graph = menu.addAction(app::tr("Graph as PNG..."));
    }
    if (statistics) {
        items.statistics_csv = menu.addAction(app::tr("Statistics as CSV..."));
        items.statistics_json = menu.addAction(app::tr("Statistics as JSON..."));
    }
    if (difference_on_ && shown_difference_pair()) {
        // What the band shows, which no export of Settings' includes.
        items.difference = menu.addAction(app::tr("Difference as CSV..."));
    }
}

void GraphPanel::connect_menu(const StatsMenu& items) {
    if (items.this_video != nullptr) {
        connect(items.this_video, &QAction::triggered, this,
                [this, identity = items.identity] { emit video_export_requested(identity); });
    }
    if (items.graph != nullptr) {
        connect(items.graph, &QAction::triggered, this, [this] { on_export_png(); });
    }
    if (items.statistics_csv != nullptr) {
        connect(items.statistics_csv, &QAction::triggered, this, [this] { export_statistics(false); });
    }
    if (items.statistics_json != nullptr) {
        connect(items.statistics_json, &QAction::triggered, this, [this] { export_statistics(true); });
    }
    if (items.difference != nullptr) {
        connect(items.difference, &QAction::triggered, this, [this] { on_export_difference(); });
    }
}

void GraphPanel::fill_graph_menu(QMenu& menu, MetricPage& page, const QPoint& position, StatsMenu& items) {
    // The frame the readout reports there, as the pointer reads the chart
    // (ChartWidget::report_hover), over the band too. A line Video Compare
    // does not have (a saved line, a results file's) is offered as well:
    // show_in_video_compare says why it cannot be shown.
    const ChartWidget& chart = page.chart();
    std::vector<std::pair<const SeriesEntry*, int>> frames;
    if (const std::optional<double> keys_at = chart.keys_menu_time()) {
        // The keys' menu: the frame at their cursor, as their readout reports
        // it (the keys' infinite height, find_hover_index). A time read back
        // from the menu's pixel could be a frame or more off when frames are
        // narrower than a pixel (frame 1499 for 1500 on a long video).
        frames = page.frames_at(*keys_at, std::numeric_limits<double>::infinity(), entries_);
    } else if (chart.plot_rect().contains(position)) {
        frames = page.frames_at(chart.time_at(position.x()), chart.value_at(position.y()), entries_);
    }
    const auto add_open = [this](QMenu& into, const QString& text, std::string identity, int frame) {
        connect(into.addAction(text), &QAction::triggered, this,
                [this, identity = std::move(identity), frame] { emit video_compare_requested(identity, frame); });
    };
    if (frames.size() == 1) {
        add_open(menu, app::tr("Show frame {frame} in Video Compare", {{"frame", frames.front().second}}),
                 frames.front().first->identity, frames.front().second);
    } else if (!frames.empty()) {
        // Several lines: whose video, as the readout names them.
        QMenu* videos = menu.addMenu(app::tr("Show frame in Video Compare"));
        for (const auto& [entry, frame] : frames) {
            add_open(*videos, app::tr("{video}: frame {frame}", {{"video", shown_label(*entry)}, {"frame", frame}}),
                     entry->identity, frame);
        }
    }
    if (!frames.empty()) {
        menu.addSeparator();
    }
    add_quick_grabs(menu, items, true, false);
}

void GraphPanel::show_graph_menu(MetricPage& page, const QPoint& position) {
    // The graph's right-click: the frame there in Video Compare, the graph,
    // and the difference it shows.
    QMenu menu(this);
    StatsMenu items;
    fill_graph_menu(menu, page, position, items);
    if (menu.isEmpty()) {
        return;
    }
    connect_menu(items);
    menu.exec(page.chart().mapToGlobal(position));
}

void GraphPanel::show_stats_menu(const QPoint& position) {
    QMenu menu(this);
    StatsMenu items;
    fill_stats_menu(menu, stats_table_->rowAt(position.y()), items);
    if (menu.isEmpty()) {
        return;
    }
    connect_menu(items);
    menu.exec(stats_table_->viewport()->mapToGlobal(position));
}

std::vector<GraphPanel::Run> GraphPanel::runs() const {
    std::vector<Run> runs;
    for (const auto& [id, entry] : entries_) {
        runs.push_back({entry.result, entry.label, entry.identity, entry.shown});
    }
    return runs;
}

}  // namespace vml::app
