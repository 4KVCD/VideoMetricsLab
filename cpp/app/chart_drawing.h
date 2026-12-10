// How a chart draws a line (ChartWidget::draw_series): point by point or a
// stroke a column, its dashes and the dots on its points.
#pragma once

#include <QRect>

#include <utility>

class QPainter;

namespace vml::app {

struct ChartSeries;

// The rows a value axis spans in `rect`: from its bottom row (the lowest
// value) to its top row (the highest), both on the frame drawn around it.
// Spanning the rect's height instead put the highest value on the row above
// the frame: a VMAF line at 100 over the line for 100.
double rows_spanned(const QRect& rect);

// The row, in `rect`, of a value `fraction` of the way up its axis.
double row_at(const QRect& rect, double fraction);
// A value `value_fraction` of the way up its axis, as a share of the height:
// the same, or from the top on an `inverted` axis (the lowest value at the
// top). And back.
double height_fraction(double value_fraction, bool inverted);

// Where a line is drawn on its chart: the times from `start`, `span` seconds
// long, over the columns of `rect`, the values `range` over its rows.
struct LineScale {
    QRect rect;
    int chart_height = 0;  // the whole chart's: a line is not cut above and below `rect`
    double start = 0.0;
    double span = 1.0;
    std::pair<double, double> range;
    bool inverted = false;  // the lowest value at the top
};
// `width` in pixels of the mouse.
void draw_line(QPainter& painter, const ChartSeries& series, const LineScale& scale, double width);

}  // namespace vml::app
