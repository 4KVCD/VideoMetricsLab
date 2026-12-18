// Low-level line, dash, and marker rasterization helpers for ChartWidget.
#pragma once

#include <QRect>

#include <utility>

class QPainter;

namespace vml::app {

struct ChartSeries;

// Pixel row span of `rect` (height - 1, min 1) so both min and max values land on the frame edges.
double rows_spanned(const QRect& rect);

// Pixel row in `rect` corresponding to normalized upward fraction `fraction` in [0, 1].
double row_at(const QRect& rect, double fraction);
// Converts normalized value fraction to height fraction (flips when `inverted` is true).
double height_fraction(double value_fraction, bool inverted);

// Coordinate mapping for drawing one ChartSeries inside `rect`.
struct LineScale {
    QRect rect;
    int chart_height = 0;  // Full widget height (lines are clipped horizontally, not vertically)
    double start = 0.0;
    double span = 1.0;
    std::pair<double, double> range;
    bool inverted = false;  // True when lower values map to the top
};
// Draws `series` at logical line width `width`.
void draw_line(QPainter& painter, const ChartSeries& series, const LineScale& scale, double width);

}  // namespace vml::app
