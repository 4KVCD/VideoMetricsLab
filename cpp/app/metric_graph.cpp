#include "metric_graph.h"

#include <algorithm>
#include <cmath>
#include <string>

#include "export_image.h"
#include "i18n.h"
#include "line_statistics.h"
#include "window_helpers.h"
#include "vml/film_grain_scoring.h"
#include "vml/options.h"

namespace vml::app {

namespace {

std::optional<MetricLine> frame_line(const std::shared_ptr<const ComparisonResult>& result,
                                     const MetricDefinition& metric) {
    // A metric is calculated for a whole run or not at all, so its scores
    // are there or not, frame for frame.
    const FrameMetricResult* scores = result->metric_results.frame(std::string(metric.key));
    if (scores == nullptr || scores->values.empty()) {
        return std::nullopt;
    }
    MetricLine line;
    line.drawn.times = scores->time;
    line.drawn.values = scores->values;
    line.drawn.owner = result;
    if (metric.can_be_infinite() &&
        std::any_of(scores->values.begin(), scores->values.end(), [](float v) { return std::isinf(v) && v > 0; })) {
        // Drawn at a stand-in; the result's own scores, which the statistics,
        // the readout and exports read, keep infinity.
        auto drawn = std::make_shared<std::pair<std::shared_ptr<const ComparisonResult>, std::vector<float>>>(
            result, scores->values);
        for (float& value : drawn->second) {
            if (std::isinf(value) && value > 0) {
                value = static_cast<float>(infinity_plot_db);
            }
        }
        line.drawn.values = drawn->second;
        line.drawn.owner = drawn;
    }
    line.curve.stats = stats_of(scores->values, metric);
    line.curve.values = scores->values;
    line.curve.frames = scores->frame;
    line.curve.times = scores->time;
    line.curve.owner = result;
    return line;
}

std::optional<MetricLine> timeline(const std::shared_ptr<const ComparisonResult>& result,
                                   const MetricDefinition& metric) {
    // A whole-video metric's timeline: CVVDP's JOD for each second, drawn at
    // the middle of its second, so that the pointer anywhere over the second
    // lands on it (at its first frame, half a second in would pick the
    // next). The statistics are of the seconds; the whole video's score is
    // in the table's CVVDP column.
    const SequenceMetricResult* seconds = result->metric_results.sequence(std::string(metric.key));
    if (seconds == nullptr || !seconds->has_timeline()) {
        return std::nullopt;
    }
    const std::vector<double>& starts = seconds->time;
    std::vector<double> lengths;
    for (std::size_t i = 1; i < starts.size(); ++i) {
        lengths.push_back(starts[i] - starts[i - 1]);
    }
    const double typical = lengths.empty() ? 1.0 : median(lengths);
    auto middles = std::make_shared<std::pair<std::shared_ptr<const ComparisonResult>, std::vector<double>>>(
        result, std::vector<double>());
    for (std::size_t i = 0; i < starts.size(); ++i) {
        middles->second.push_back(starts[i] + (i < lengths.size() ? lengths[i] : typical) / 2);
    }
    MetricLine line;
    line.drawn.times = middles->second;
    line.drawn.values = seconds->values;
    line.drawn.owner = middles;
    line.curve.stats = stats_of(seconds->values, metric);
    line.curve.values = seconds->values;
    line.curve.frames = seconds->frame;
    line.curve.times = middles->second;
    line.curve.owner = middles;
    line.curve.starts = starts;
    return line;
}

}  // namespace

std::optional<MetricLine> metric_line(const std::shared_ptr<const ComparisonResult>& result,
                                      const MetricDefinition& metric) {
    return metric.kind == MetricKind::sequence ? timeline(result, metric) : frame_line(result, metric);
}

QString axis_title(const MetricDefinition& metric) {
    const QString axis = qt_text(metric.axis_label);
    return worst_is_high(metric) ? app::tr("{axis_label} (lower is better)", {{"axis_label", axis}}) : axis;
}

std::unique_ptr<ChartWidget> metric_chart(const MetricDefinition& metric) {
    return std::make_unique<ChartWidget>(axis_title(metric), metric.fixed_y_max, worst_is_high(metric));
}

QString line_label(const ComparisonResult& result, const QString& name) {
    return effective_film_grain(result.distorted_info).scoring == GrainScoring::without &&
                   !name.endsWith(QString::fromUtf8(film_grain_variant_suffix(false)))
               ? app::tr("{name} (without film grain)", {{"name", name}})
               : name;
}

std::filesystem::path color_path(const ComparisonResult& result) {
    // A resolution test is a video of its own (its made-up path, as its
    // row's): drawn in the reference's gray, several were alike.
    const std::filesystem::path& physical = result.distorted_info.path;
    if (!physical.empty() &&
        result.distorted == synthetic_scale_direction_variant_path(physical, result.scale_direction)) {
        return physical;
    }
    return result.distorted;
}

ExportedGraphs::ExportedGraphs(std::vector<ExportedVideo> videos, QSize size, theme::ChartColours colours,
                               double line_width)
    : videos_(std::move(videos)), size_(size), colours_(std::move(colours)), line_width_(line_width) {}

const std::optional<MetricLine>& ExportedGraphs::line(const MetricDefinition& metric, std::size_t video) {
    const auto [at, made] = lines_.try_emplace({&metric, video});
    if (made) {
        const ExportedVideo& shown = videos_[video];
        at->second = metric_line(shown.result, metric);
        if (at->second) {
            at->second->drawn.color = shown.look.color;
            at->second->drawn.dash = shown.look.dash;
            at->second->curve.label = shown.label;
        }
    }
    return at->second;
}

QPixmap ExportedGraphs::draw(const MetricDefinition& metric, std::span<const std::size_t> shown) {
    std::map<int, ChartSeries> drawn;
    std::vector<LineStatistics> statistics;
    for (const std::size_t video : shown) {
        if (const std::optional<MetricLine>& line = this->line(metric, video)) {
            drawn.emplace(static_cast<int>(video), line->drawn);
            statistics.push_back(line_statistics(line->curve, *videos_[video].result, metric, std::nullopt,
                                                 videos_[video].label, videos_[video].look));
        }
    }
    const std::unique_ptr<ChartWidget> chart = metric_chart(metric);
    chart->resize(size_);
    chart->set_line_width(line_width_);
    chart->set_series(std::move(drawn));
    return export_image(chart->render(colours_), graph_title(metric), export_table(statistics, metric), chart->font(), colours_);
}

}  // namespace vml::app
