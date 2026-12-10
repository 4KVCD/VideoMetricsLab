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

// A line's frames drawn point by point, a finite stretch at a time: joined
// across a missing frame, it would invent a line through it, and an
// infinity in a QPointF is undefined. Drawn as segments, not as one
// polyline: with display scaling, which makes the pen wider than a pixel,
// Qt outlines a polyline as a shape and fills it, 19 times slower (three
// lines of 720 frames: 13.7 ms against 0.73 ms at 175%); the segments differ
// from it only by a pixel at the tip of some sharp turns.
template <typename ToX, typename ToY>
std::vector<QLineF> draw_points(QPainter& painter, std::span<const double> times, std::span<const float> values,
                                ToX to_x, ToY to_y) {
    std::vector<QLineF> segments;
    segments.reserve(times.size());
    std::optional<QPointF> previous;  // the stretch's last point
    bool joined = false;              // whether it is in a segment
    const auto end_stretch = [&painter, &previous, &joined] {
        if (previous && !joined) {
            painter.drawPoint(*previous);  // a stretch of one frame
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
    return segments;  // drawn by the caller, dashed if the line is (dash_lines)
}

// More frames than pixels: one min/max stroke per column, so that drawing
// costs what the width does and no dip is lost. A column is `cell` pixels of
// the screen wide, about a pixel of the mouse (2 at 175 %: one a screen
// pixel wide would draw twice the strokes, 23 -> 36 ms for twelve two-hour
// lines), and a whole number of them, so that a drag moves it by
// whole pixels. A frame's column is its time's on the grid of columns that
// starts at time 0; on the screen, a time's x is its grid position in screen
// pixels less `origin`, a whole number of pixels. Each stroke also reaches
// the frame before its column, so that the line stays joined where a column
// holds about one frame, and across a jump. An infinity counts as a gap, not
// as a huge value that would hide the line, and is not joined across.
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

// A dashed line's strokes, cut to the pattern's "on" stretches. The pattern
// runs along the time axis (in screen pixels on the grid from time 0, as the
// columns are), not along each stroke: Qt starts a pen's dashes again at each
// of drawLines' segments, a frame or a column long, which drew dashed lines
// solid; and a drag moves the dashes with the line. `lengths` are on and off
// in turn, in screen pixels; `origin` is the grid's pixel at the plot's left.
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

// The dots on a line's points (ChartSeries::marks). Where the marked points
// in view are no more than the columns of `seconds_per_column` (Worst Frames'
// dips, up to 999), every one, each at its own height: drawing costs no more
// than the width allows. More than fit (the Bitrate Viewer's, every frame
// marked with its type): one point a column, on a grid from time 0 as
// draw_columns' so that a drag does not change which, the largest marked one
// (the largest frame). Kept by size, a column's few marked points lost to an
// unmarked neighbour above them (no dot), or the deepest dip to a shallower
// one beside it.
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
    // Point by point when there are few, else one min/max stroke per column
    // of about a pixel of the mouse (draw_columns).
    //
    // Dragged left or right, the line must move without changing shape. So
    // it is drawn in the screen's own pixels (at 175 %, a pixel of the mouse
    // is 1.75 of the screen's), on a grid of pixels that starts at time 0,
    // not at the view's start: a frame's place within its pixel, and the
    // frames a column sums up, are the same wherever the view starts, and a
    // drag moves the whole drawing by whole pixels.
    const QRect& rect = scale.rect;
    const double y0 = scale.range.first;  // not a structured binding: the lambda below takes it
    const double y1 = scale.range.second;
    const double ratio = painter.device()->devicePixelRatioF();
    const double seconds_per_screen_pixel = std::max(1e-12, scale.span) / (rect.width() * ratio);
    const int cell = std::max(1, static_cast<int>(std::lround(ratio)));  // a column's width (draw_columns)
    // A time's x on the screen: its pixel on the grid, less the grid's pixel
    // at the plot's left edge (a whole number). The view's start falls within
    // half a pixel of the edge.
    const double origin = std::nearbyint(scale.start / seconds_per_screen_pixel - rect.left() * ratio);
    const auto to_x = [=](double t) { return t / seconds_per_screen_pixel - origin; };
    const double y_span = std::max(1e-9, y1 - y0);
    const auto to_y = [&](double value) {
        return row_at(rect, height_fraction((value - y0) / y_span, scale.inverted)) * ratio;
    };
    // The frames in view, those of the edge columns' pixels outside it, and
    // one more each side, which a line in view is joined to.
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
    // What lies outside the view stays out of the side margins. Not clipped
    // above and below: a line at the axis's top or bottom is drawn on the
    // frame's row (to_y), and a pen wider than a screen pixel would lose half
    // of it.
    painter.setClipRect(QRect(rect.left(), 0, rect.width(), scale.chart_height));
    painter.scale(1.0 / ratio, 1.0 / ratio);
    const double pen_width = ratio * width;
    QPen pen(series.color, pen_width);
    const std::vector<double> pattern = dash_pattern(series.dash);
    painter.setPen(pen);

    // Point by point while the view holds at most two frames a pixel of the
    // mouse. Counted from the line's frame rate, not from the frames in
    // view, which a drag changes by one or two: near the threshold, each
    // drag would switch between the two ways of drawing.
    const double data_span = times.back() - times.front();
    const double frames_in_view = data_span > 0 ? static_cast<double>(count_all - 1) / data_span * scale.span : 0.0;
    const bool by_points = frames_in_view <= rect.width() * 2.0;
    std::vector<QLineF> strokes =
        by_points ? draw_points(painter, shown_times, shown_values, to_x, to_y)
                  : draw_columns(shown_times, shown_values, seconds_per_screen_pixel, cell, origin, to_y);
    if (!pattern.empty()) {
        if (by_points) {
            // A dash as long as its stretch, not half a width more each end.
            // Not on columns: a flat column (a line pinned at 100) is a
            // stroke of no length, which a flat cap draws as nothing.
            pen.setCapStyle(Qt::FlatCap);
            painter.setPen(pen);
        }
        // In the line's widths, but never under two screen pixels a stretch.
        std::vector<double> lengths;
        for (const double widths : pattern) {
            lengths.push_back(std::max(2.0, widths * std::max(pen_width, 1.5 * ratio)));
        }
        // Only what is in view is cut: a sparse line deeply zoomed has
        // strokes millions of pixels long.
        const double view_left = rect.left() * ratio;
        dash_lines(strokes, lengths, origin, view_left - 4 * ratio, view_left + (rect.width() + 4) * ratio);
    }
    painter.drawLines(strokes.data(), static_cast<int>(strokes.size()));
    if (series.marks.size() == times.size()) {
        // A dot 4 pixels of the mouse across, and as many apart; wider with a
        // wider line, which would hide it.
        const double radius = 2 * ratio * std::max(1.0, width);
        draw_marks(painter, series, lo, hi, seconds_per_screen_pixel * 2 * radius, radius, to_x, to_y);
    }
    painter.restore();
}

}  // namespace vml::app
