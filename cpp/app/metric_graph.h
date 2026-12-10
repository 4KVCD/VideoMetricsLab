// A metric's graph made from results alone: a result's line on it, and the
// picture of several lines that an export holds (graph_bundle.h), drawn
// without the Metric Graphs tab.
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

// Where a frame scored +infinity (XPSNR or PSNR-HVS-M found no difference:
// MetricDefinition::can_be_infinite) is drawn: above every real score, or a
// perfect frame would dip below merely good ones. For drawing only: the
// scores, statistics, readout and exports keep infinity.
inline constexpr double infinity_plot_db = 123.0;

// A result's line on a metric's graph: as the chart draws it, and its
// statistics and points. Its look and label are for the caller to set.
struct MetricLine {
    ChartSeries drawn;
    MetricCurve curve;
};
// The line of `result` for `metric`: its frames' scores, or a whole-video
// metric's seconds. None where it has neither.
std::optional<MetricLine> metric_line(const std::shared_ptr<const ComparisonResult>& result,
                                      const MetricDefinition& metric);

// The name of a metric's value axis; a lower-is-better metric's says so.
QString axis_title(const MetricDefinition& metric);
// An empty chart for the metric's lines. A lower-is-better metric's is drawn
// upside down (0 at the top), so that a better encode sits higher on every
// graph, and its bad frames hang down as dips, as VMAF's do.
std::unique_ptr<ChartWidget> metric_chart(const MetricDefinition& metric);

// The name of a result's line: `name`, or without one the test video's, and
// " (without film grain)" where the video was scored without the film grain
// its stream asks for: its scores are not those of the video viewers see. A
// film grain twin's name ("film [without film grain]") says so already.
QString line_label(const ComparisonResult& result, const QString& name);
// The video a result's line takes its look from (VideoColors): the recorded
// test video, but the real file for a scale direction companion (the test
// video it compares the other way), which shares that video's look.
std::filesystem::path color_path(const ComparisonResult& result);

// A video of an export, as its graphs show it: its look and label taken when
// the export starts, whatever the window changes meanwhile.
struct ExportedVideo {
    std::shared_ptr<const ComparisonResult> result;
    QString label;
    VideoLook look;
};

// An export's graphs of one metric after another, each video's and all of
// them together. A video's line is made once, at the first picture it is in.
class ExportedGraphs {
public:
    // Drawn `size` large, in `colours`, the lines `line_width` wide.
    ExportedGraphs(std::vector<ExportedVideo> videos, QSize size, theme::ChartColours colours, double line_width);

    // The graph of `metric` with the videos of `shown` (places in the list),
    // its title above it and their statistics under it. On the window's
    // thread: at 175 % scaling, Windows draws text differently on another.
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
