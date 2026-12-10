// How a chart's line is drawn (ChartWidget::draw_series): point by point or
// a stroke a column, its dashes and the dots on its points.
#pragma once

#include <QLineF>
#include <QPainter>
#include <QPointF>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <vector>

#include "chart.h"

namespace vml::app {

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
                double right);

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

}  // namespace vml::app
