// A line's statistics as Metric Graphs' table, its exports and the pictures
// of its graphs show them.
#pragma once

#include <QString>

#include <array>
#include <optional>
#include <utility>
#include <vector>

#include "export_image.h"
#include "graph_lines.h"
#include "series_colors.h"
#include "vml/metrics.h"
#include "vml/results.h"
#include "vml/stats.h"

namespace vml::app {

QString threshold_label(const Threshold& threshold);

// A line's statistics as the table and the exported image show them: the
// summary, then the share of its frames in each of the metric's score
// bands. A line with no scored frame (every score NaN) has no value in any
// of them: its statistics would read as zeros, and it has no frames to
// share between the bands.
std::vector<QString> statistics_cells(const ScoreStats& stats, const MetricDefinition& metric);

// The worst frames' tail shares, as the table heads them.
inline constexpr std::array<const char*, 4> tail_shares{"10%", "5%", "1%", "0.1%"};

// A line's statistics of frames `range` (issue #17), or of the whole video.
ScoreStats statistics_of(const MetricCurve& curve, const MetricDefinition& metric,
                         std::optional<std::pair<int, int>> range);

// A line drawn on a graph, with its statistics and, for a per-video metric
// (CVVDP), its whole-video score: what the exports of the statistics hold.
struct LineStatistics {
    QString label;
    VideoLook look;
    ScoreStats stats{};
    std::optional<double> whole{};
};
// `curve`'s, of `result`, for frames `range` or the whole video; a range has
// no whole-video score.
LineStatistics line_statistics(const MetricCurve& curve, const ComparisonResult& result,
                               const MetricDefinition& metric, std::optional<std::pair<int, int>> range,
                               const QString& label, const VideoLook& look);

// The exported image's table, and the CSV's: its headings, and a row for
// each line; empty without a line.
ExportTable export_table(const std::vector<LineStatistics>& lines, const MetricDefinition& metric);
// The exported image's own title: the metric, with its notes, and the range.
QString graph_title(const MetricDefinition& metric, std::optional<std::pair<int, int>> range = std::nullopt);

}  // namespace vml::app
