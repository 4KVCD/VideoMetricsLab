#include "line_statistics.h"

#include <string>
#include <tuple>

#include "i18n.h"
#include "metric_graph.h"
#include "window_helpers.h"
#include "vml/metric_presentation.h"
#include "vml/number_format.h"

namespace vml::app {

namespace {

// Formats summary statistics (mean, optional harmonic mean, median, stdev, min, max, worst-tail percentiles)
// at the metric's precision.
std::vector<QString> summary(const ScoreStats& stats, const MetricDefinition& metric) {
    std::vector<QString> cells;
    cells.push_back(qt_text(metric.format_value(stats.mean)));
    if (has_harmonic_mean(metric.key)) {
        cells.push_back(qt_text(metric.format_value(stats.harmonic_mean)));
    }
    for (const double value : {stats.median, stats.stdev, stats.minimum, stats.maximum,
                               stats.worst_10_percent, stats.worst_5_percent, stats.worst_1_percent,
                               stats.worst_0_1_percent}) {
        cells.push_back(qt_text(metric.format_value(value)));
    }
    return cells;
}

QString percentage_text(double percentage) { return qt_text(format_fixed(percentage, 1)) + "%"; }

}  // namespace

QString threshold_label(const Threshold& threshold) {
    return QString(QChar::fromLatin1(threshold.comparison)) + " " + qt_text(format_general(threshold.value));
}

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

ScoreStats statistics_of(const MetricCurve& curve, const MetricDefinition& metric,
                         std::optional<std::pair<int, int>> range) {
    return range ? compute_stats(scores_in_range(curve, *range), metric) : curve.stats;
}

LineStatistics line_statistics(const MetricCurve& curve, const ComparisonResult& result,
                               const MetricDefinition& metric, std::optional<std::pair<int, int>> range,
                               const QString& label, const VideoLook& look) {
    const SequenceMetricResult* sequence = result.metric_results.sequence(metric.key);
    return {label, look, statistics_of(curve, metric, range),
            sequence != nullptr && !range ? std::optional(sequence->score) : std::nullopt};
}

ExportTable export_table(const std::vector<LineStatistics>& lines, const MetricDefinition& metric) {
    if (lines.empty()) {
        return {};
    }
    // Keep statistical column names in English across locales.
    std::vector<QString> headers{app::tr("Series"), "Mean"};
    if (has_harmonic_mean(metric.key)) {
        headers.push_back("Harmonic");
    }
    for (const char* label : {"Median", "StDev", "Min", "Max"}) {
        headers.push_back(QString::fromLatin1(label));
    }
    for (const char* share : tail_shares) {
        headers.push_back(QString::fromLatin1(share) + (worst_is_high(metric) ? " High" : " Low"));
    }
    // Derive threshold headers from the metric definition (an unscored series has empty thresholds).
    for (const Threshold& threshold : metric.thresholds) {
        headers.push_back(threshold_label(threshold));
    }
    const bool per_video = metric.kind == MetricKind::sequence;
    if (per_video) {
        // Replace Mean with Whole video for sequence metrics (CVVDP's JOD is not the mean of its seconds).
        headers[1] = app::tr("Whole video");
    }
    std::vector<std::tuple<QString, VideoLook, std::vector<QString>>> rows;
    for (const LineStatistics& line : lines) {
        std::vector<QString> cells = statistics_cells(line.stats, metric);
        if (per_video) {
            cells[0] = qt_text(metric.format_value(line.whole));
        }
        rows.emplace_back(line.label, line.look, std::move(cells));
    }
    return {std::move(headers), std::move(rows)};
}

QString graph_title(const MetricDefinition& metric, std::optional<std::pair<int, int>> range) {
    QString title = app::tr("{label} vs time", {{"label", qt_text(metric.label)}});
    if (metric.can_be_infinite()) {
        title += app::tr(" — ∞ plotted at {db:g} dB (display only)", {{"db", infinity_plot_db}});
    }
    if (range) {
        title += app::tr(" — frames {first} to {last}", {{"first", range->first}, {"last", range->second}});
    }
    return title;
}

}  // namespace vml::app
