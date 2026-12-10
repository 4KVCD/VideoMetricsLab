// A line's statistics as Metric Graphs' table, its exports and their
// pictures show them.
#pragma once

#include <QString>

#include <array>
#include <vector>

#include "vml/metrics.h"
#include "vml/stats.h"

namespace vml::app {

QString threshold_label(const Threshold& threshold);

// A line's statistics: the summary, then the share of its frames in each
// of the metric's score bands; no values for a line with no scored frame.
std::vector<QString> statistics_cells(const ScoreStats& stats, const MetricDefinition& metric);

// The worst frames' tail shares, as the table heads them.
inline constexpr std::array<const char*, 4> tail_shares{"10%", "5%", "1%", "0.1%"};

}  // namespace vml::app
