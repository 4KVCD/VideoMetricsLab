// Formatting and export helpers for per-series statistics shown in Metric Graphs,
// exported tables, and rendered chart images.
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

// Formats summary statistics followed by threshold-band percentages.
// Returns placeholder cells when `stats.count == 0` (all scores NaN).
std::vector<QString> statistics_cells(const ScoreStats& stats, const MetricDefinition& metric);

// Worst-tail percentile column labels.
inline constexpr std::array<const char*, 4> tail_shares{"10%", "5%", "1%", "0.1%"};

// Computes statistics over `range` [first, last] (issue #17), or returns full-video `curve.stats`.
ScoreStats statistics_of(const MetricCurve& curve, const MetricDefinition& metric,
                         std::optional<std::pair<int, int>> range);

// Per-series statistics bundle for exports (includes whole-video score for sequence metrics like CVVDP).
struct LineStatistics {
    QString label;
    VideoLook look;
    ScoreStats stats{};
    std::optional<double> whole{};
};
// Builds LineStatistics for `curve` over `range` (or whole video; `whole` is omitted when ranged).
LineStatistics line_statistics(const MetricCurve& curve, const ComparisonResult& result,
                               const MetricDefinition& metric, std::optional<std::pair<int, int>> range,
                               const QString& label, const VideoLook& look);

// Builds an ExportTable (headers + per-series rows) for PNG/CSV export; empty if `lines` is empty.
ExportTable export_table(const std::vector<LineStatistics>& lines, const MetricDefinition& metric);
// Builds the exported chart title including infinity/frame-range notes.
QString graph_title(const MetricDefinition& metric, std::optional<std::pair<int, int>> range = std::nullopt);

}  // namespace vml::app
