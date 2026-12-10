#include "line_statistics.h"

#include <optional>

#include "window_helpers.h"
#include "vml/number_format.h"

namespace vml::app {

namespace {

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

}  // namespace

QString threshold_label(const Threshold& threshold) {
    return QString(QChar::fromLatin1(threshold.comparison)) + " " + qt_text(format_general(threshold.value));
}

namespace {

QString percentage_text(double percentage) { return qt_text(format_fixed(percentage, 1)) + "%"; }

}  // namespace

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

}  // namespace vml::app
