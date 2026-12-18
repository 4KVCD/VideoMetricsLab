#include "chart_drawing.h"

#include <QLineF>
#include <QPainter>
#include <QPen>
#include <QPointF>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "chart.h"
#include "series_colors.h"

namespace vml::app {

namespace {

// Builds line segments for finite runs (breaking across NaN/inf gaps). Uses individual segments
// rather than drawPolyline because Qt's stroked-polyline path flattener is ~19x slower at >1x DPI.
template <typename ToX, typename ToY>
std::vector<QLineF> draw_points(QPainter& painter, std::span<const double> times, std::span<const float> values,
                                ToX to_x, ToY to_y) {
    std::vector<QLineF> segments;
    segments.reserve(times.size());
    std::optional<QPointF> previous;  // Last finite point in the current run
    bool joined = false;              // True if `previous` already ended a segment
    const auto end_stretch = [&painter, &previous, &joined] {
        if (previous && !joined) {
            painter.drawPoint(*previous);  // Isolated single-frame run
        }
        previous.reset();
        joined = false;
    };
    for (std::size_t i = 0; i < times.size(); ++i) {
        const auto value = static_cast<double>(values[i]);
        if (!std::isfinite(value)) {
            end_stretch();
            continue;
        }
        const QPointF point(to_x(times[i]), to_y(value));
        if (previous) {
            segments.emplace_back(*previous, point);
        }
        joined = previous.has_value();
        previous = point;
    }
    end_stretch();
    return segments;
}

// Downsamples dense series to one min/max vertical stroke per `cell`-pixel column anchored to
// time 0, so render cost depends on width, no dips are lost, and panning shifts by whole pixels.
// Each column includes the previous finite value to stay connected across jumps, while breaking
// cleanly at non-finite gaps.
template <typename ToY>
std::vector<QLineF> draw_columns(std::span<const double> times, std::span<const float> values,
                                 double seconds_per_screen_pixel, int cell, double origin, ToY to_y) {
    const double seconds_per_column = seconds_per_screen_pixel * cell;
    constexpr float infinity = std::numeric_limits<float>::infinity();
    std::vector<QLineF> lines;
    lines.reserve(static_cast<std::size_t>((times.back() - times.front()) / seconds_per_column) + 2);
    std::optional<double> column;  // the column being summed up
    std::optional<float> before;   // the last finite frame so far, unless a gap came after it
    bool inked = false;            // whether the column has a finite frame of its own
    float low = infinity;
    float high = -infinity;
    const auto end_column = [&] {
        if (column && inked) {
            // The column's middle: the stroke covers its `cell` pixels wherever it falls.
            const double x = *column * cell - origin + cell / 2.0;
            lines.emplace_back(x, to_y(high), x, to_y(low));
        }
    };
    for (std::size_t i = 0; i < times.size(); ++i) {
        const double at = std::floor(times[i] / seconds_per_column);
        if (at != column) {
            end_column();
            column = at;
            inked = false;
            low = before.value_or(infinity);
            high = before.value_or(-infinity);
        }
        const float value = values[i];
        if (!std::isfinite(value)) {
            before.reset();
            if (!inked) {  // the gap comes between the frame before and this column's
                low = infinity;
                high = -infinity;
            }
            continue;
        }
        low = std::min(low, value);
        high = std::max(high, value);
        before = value;
        inked = true;
    }
    end_column();
    return lines;
}

// Clips `lines` against a time-anchored horizontal dash pattern (`lengths`: alternating on/off
// spans in device pixels, aligned to `origin`). Needed because QPen restarts dashes on every
// short segment in drawLines(), which would make dense dashed lines appear solid.
void dash_lines(std::vector<QLineF>& lines, const std::vector<double>& lengths, double origin, double left,
                double right) {
    double period = 0;
    for (const double length : lengths) {
        period += length;
    }
    if (lengths.size() < 2 || period <= 0) {
        return;
    }
    // Where on the pattern a pixel falls: its stretch, and where that stretch ends.
    const auto stretch_at = [&](double x) {
        double phase = std::fmod(x + origin, period);
        if (phase < 0) {
            phase += period;
        }
        std::size_t index = 0;
        double start = 0;
        while (index + 1 < lengths.size() && phase >= start + lengths[index]) {
            start += lengths[index];
            ++index;
        }
        return std::pair{index, x + (start + lengths[index] - phase)};
    };
    std::vector<QLineF> dashed;
    dashed.reserve(lines.size());
    for (const QLineF& line : lines) {
        QPointF a = line.p1();
        QPointF b = line.p2();
        if (a.x() > b.x()) {
            std::swap(a, b);
        }
        const double dx = b.x() - a.x();
        if (dx < 1e-9) {  // a column's stroke: all of it or none
            if (stretch_at(a.x()).first % 2 == 0) {
                dashed.push_back(line);
            }
            continue;
        }
        const auto y_at = [&](double x) { return a.y() + (b.y() - a.y()) * (x - a.x()) / dx; };
        const double end_x = std::min(b.x(), right);
        for (double x = std::max(a.x(), left); x < end_x;) {
            const auto [index, ends] = stretch_at(x);
            const double end = std::min(end_x, std::max(ends, x + 1e-6));
            if (index % 2 == 0) {
                dashed.emplace_back(x, y_at(x), end, y_at(end));
            }
            x = end;
        }
    }
    lines = std::move(dashed);
}

// Draws per-point markers (ChartSeries::marks). If marked points fit within the column budget
// (e.g. Worst Frames dips), draws every marker; otherwise picks the highest-valued marked point
// per time-anchored column (e.g. Bitrate frame-type dots) so panning stays stable.
template <typename ToX, typename ToY>
void draw_marks(QPainter& painter, const ChartSeries& series, std::ptrdiff_t lo, std::ptrdiff_t hi,
                double seconds_per_column, double radius, ToX to_x, ToY to_y) {
    painter.setPen(Qt::NoPen);
    painter.setRenderHint(QPainter::Antialiasing, true);
    const auto draw = [&](std::ptrdiff_t point) {
        const std::uint8_t mark = series.marks[point];
        if (mark != 0 && mark < series.mark_colors.size()) {
            painter.setBrush(series.mark_colors[mark]);
            painter.drawEllipse(QPointF(to_x(series.times[point]), to_y(series.values[point])), radius, radius);
        }
    };
    if (hi <= lo) {
        return;  // no point in view
    }
    const double first_column = std::floor(series.times[lo] / seconds_per_column);
    const auto columns = static_cast<std::ptrdiff_t>(std::floor(series.times[hi - 1] / seconds_per_column) - first_column) + 1;
    std::ptrdiff_t marked = 0;
    for (std::ptrdiff_t point = lo; point < hi && marked <= columns; ++point) {
        marked += series.marks[point] != 0 ? 1 : 0;
    }
    if (marked <= columns) {
        for (std::ptrdiff_t point = lo; point < hi; ++point) {
            draw(point);  // an unmarked one draws nothing
        }
        return;
    }
    const auto better = [&series](std::ptrdiff_t point, std::ptrdiff_t than) {
        const bool marked = series.marks[point] != 0;
        const bool than_marked = series.marks[than] != 0;
        return marked != than_marked ? marked : series.values[point] > series.values[than];
    };
    std::ptrdiff_t kept = lo;
    double column = first_column;
    for (std::ptrdiff_t point = lo + 1; point < hi; ++point) {
        const double its_column = std::floor(series.times[point] / seconds_per_column);
        if (its_column != column) {
            draw(kept);
            kept = point;
            column = its_column;
        } else if (better(point, kept)) {
            kept = point;
        }
    }
    draw(kept);
}

}  // namespace

double rows_spanned(const QRect& rect) { return std::max(1, rect.height() - 1); }

double row_at(const QRect& rect, double fraction) { return rect.bottom() - fraction * rows_spanned(rect); }

double height_fraction(double value_fraction, bool inverted) {
    return inverted ? 1.0 - value_fraction : value_fraction;
}

void draw_line(QPainter& painter, const ChartSeries& series, const LineScale& scale, double width) {
    // Draw in device pixels on a time-0-anchored grid so panning shifts the curve by whole pixels
    // without shimmering. Switch from point-by-point to min/max columns when density exceeds 2
    // frames per logical pixel.
    const QRect& rect = scale.rect;
    const double y0 = scale.range.first;
    const double y1 = scale.range.second;
    const double ratio = painter.device()->devicePixelRatioF();
    const double seconds_per_screen_pixel = std::max(1e-12, scale.span) / (rect.width() * ratio);
    const int cell = std::max(1, static_cast<int>(std::lround(ratio)));
    const double origin = std::nearbyint(scale.start / seconds_per_screen_pixel - rect.left() * ratio);
    const auto to_x = [=](double t) { return t / seconds_per_screen_pixel - origin; };
    const double y_span = std::max(1e-9, y1 - y0);
    const auto to_y = [&](double value) {
        return row_at(rect, height_fraction((value - y0) / y_span, scale.inverted)) * ratio;
    };
    // Include one extra sample on each side so segments entering/leaving the viewport connect cleanly.
    const std::span<const double> times = series.times;
    const auto count_all = static_cast<std::ptrdiff_t>(times.size());
    const double margin = (cell + 1) * seconds_per_screen_pixel;
    std::ptrdiff_t lo = std::lower_bound(times.begin(), times.end(), scale.start - margin) - times.begin();
    std::ptrdiff_t hi = std::upper_bound(times.begin(), times.end(), scale.start + scale.span + margin) - times.begin();
    lo = std::max<std::ptrdiff_t>(0, lo - 1);
    hi = std::min(count_all, hi + 1);
    if (hi - lo < 1) {
        return;
    }
    const std::span<const double> shown_times = times.subspan(lo, hi - lo);
    const std::span<const float> shown_values = series.values.subspan(lo, hi - lo);
    painter.save();
    // Clip horizontally to the plot rect, but leave vertical unclipped so thick lines at min/max
    // frame edges aren't half-cropped.
    painter.setClipRect(QRect(rect.left(), 0, rect.width(), scale.chart_height));
    painter.scale(1.0 / ratio, 1.0 / ratio);
    const double pen_width = ratio * width;
    QPen pen(series.color, pen_width);
    const std::vector<double> pattern = dash_pattern(series.dash);
    painter.setPen(pen);

    // Compute density from average frame rate (not visible sample count) so panning near the
    // threshold doesn't flip between point and column rendering.
    const double data_span = times.back() - times.front();
    const double frames_in_view = data_span > 0 ? static_cast<double>(count_all - 1) / data_span * scale.span : 0.0;
    const bool by_points = frames_in_view <= rect.width() * 2.0;
    std::vector<QLineF> strokes =
        by_points ? draw_points(painter, shown_times, shown_values, to_x, to_y)
                  : draw_columns(shown_times, shown_values, seconds_per_screen_pixel, cell, origin, to_y);
    if (!pattern.empty()) {
        if (by_points) {
            // Flat caps prevent dashes from extending half a pen width at each end; avoided on
            // column strokes where zero-length flat columns would disappear with FlatCap.
            pen.setCapStyle(Qt::FlatCap);
            painter.setPen(pen);
        }
        std::vector<double> lengths;
        for (const double widths : pattern) {
            lengths.push_back(std::max(2.0, widths * std::max(pen_width, 1.5 * ratio)));
        }
        const double view_left = rect.left() * ratio;
        dash_lines(strokes, lengths, origin, view_left - 4 * ratio, view_left + (rect.width() + 4) * ratio);
    }
    painter.drawLines(strokes.data(), static_cast<int>(strokes.size()));
    if (series.marks.size() == times.size()) {
        const double radius = 2 * ratio * std::max(1.0, width);
        draw_marks(painter, series, lo, hi, seconds_per_screen_pixel * 2 * radius, radius, to_x, to_y);
    }
    painter.restore();
}

}  // namespace vml::app
