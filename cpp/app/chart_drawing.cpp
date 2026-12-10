#include "chart_drawing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>

namespace vml::app {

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

}  // namespace vml::app
