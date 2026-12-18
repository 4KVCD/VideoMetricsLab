// Standalone metric chart and series construction from ComparisonResults,
// shared between Metric Graphs and off-tab graph exports (graph_bundle.h).
#pragma once

#include <QPixmap>
#include <QSize>
#include <QString>

#include <cstddef>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "chart.h"
#include "graph_lines.h"
#include "series_colors.h"
#include "theme.h"
#include "vml/metrics.h"
#include "vml/results.h"

namespace vml::app {

// Plot stand-in Y value for +infinity frames (e.g. identical XPSNR/PSNR-HVS-M
// frames) so they appear above finite scores instead of dropping off the chart.
// Used for plotting only; stats, readouts, and exports keep +infinity.
inline constexpr double infinity_plot_db = 123.0;

// Plottable series + statistics/points for one result on one metric (caller sets look/label).
struct MetricLine {
    ChartSeries drawn;
    MetricCurve curve;
};
// Build a MetricLine from `result` for `metric` (per-frame or per-second timeline), or nullopt if absent.
std::optional<MetricLine> metric_line(const std::shared_ptr<const ComparisonResult>& result,
                                      const MetricDefinition& metric);

// Y-axis title for `metric` (appends "(lower is better)" when lower scores are better).
QString axis_title(const MetricDefinition& metric);
// Create an empty ChartWidget for `metric`. Lower-is-better metrics invert the
// Y axis (0 at top) so higher always means better and bad frames dip downward.
std::unique_ptr<ChartWidget> metric_chart(const MetricDefinition& metric);

// Display label for `result`, appending " (without film grain)" if scored
// without its stream's grain (unless already suffixed as a film-grain twin).
QString line_label(const ComparisonResult& result, const QString& name);
// Path used to look up line colour in VideoColors: the real media file for
// scale-direction companions so both directions share one colour.
std::filesystem::path color_path(const ComparisonResult& result);

// Snapshot of a video's result, label, and visual style captured when an export starts.
struct ExportedVideo {
    std::shared_ptr<const ComparisonResult> result;
    QString label;
    VideoLook look;
};

// Renders exported metric graph images (per-video and combined), caching each
// video's MetricLine on first use.
class ExportedGraphs {
public:
    ExportedGraphs(std::vector<ExportedVideo> videos, QSize size, theme::ChartColours colours, double line_width);

    // Render `metric` for the video indices in `shown` with title and stats
    // table. Must run on the UI thread (Windows text metrics at 175% DPI differ
    // on worker threads).
    QPixmap draw(const MetricDefinition& metric, std::span<const std::size_t> shown);

private:
    const std::optional<MetricLine>& line(const MetricDefinition& metric, std::size_t video);

    std::vector<ExportedVideo> videos_;
    QSize size_;
    theme::ChartColours colours_;
    double line_width_;
    std::map<std::pair<const MetricDefinition*, std::size_t>, std::optional<MetricLine>> lines_;
};

}  // namespace vml::app
