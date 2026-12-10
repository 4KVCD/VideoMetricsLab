// Metric Graphs' lines without their widgets: a run's figures for the
// statistics, and one line's points, by frame and by time.
#pragma once

#include <QString>

#include <cstddef>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "vml/metrics.h"
#include "vml/results.h"
#include "vml/stats.h"

namespace vml::app {

// One run's line on one metric's page: its statistics and points (the
// result's own arrays, or ones made for the line, which `owner` keeps).
struct MetricCurve {
    ScoreStats stats;
    std::span<const float> values;
    std::span<const int> frames;
    std::span<const double> times;
    std::shared_ptr<const void> owner;
    QString label;
    bool visible = true;
    // A per-second line (CVVDP): each second's start; each point is drawn at
    // the middle of its second. Empty for a per-frame line.
    std::vector<double> starts;
    // The run's other metrics with any score, in the app's order, for the
    // readout after the "|": with the same frame numbers as this line (the
    // usual case, read by index) or not (a subsampled one, by frame), or a
    // per-second one (CVVDP), read as the second the frame is in: `frames`
    // are the seconds' first frames, and `seconds_end` the frame after the
    // last second (its start and a typical second's length: a ranged run's
    // seconds can end before its frames do).
    struct Other {
        const MetricDefinition* metric = nullptr;
        std::span<const int> frames;
        std::span<const float> values;
        bool same_frames = false;
        bool by_second = false;
        int seconds_end = std::numeric_limits<int>::max();
    };
    std::vector<Other> others;
};

// ------------------------------------------------------------ a run's figures

// How many frames score +inf (no difference from the reference found), by metric, where
// a metric has any.
std::map<std::string, long long> identical_frame_counts(const ComparisonResult& result);

// Each metric's figure for the whole run: the mean of its frames by the
// metric's own way of averaging, or a whole-video score (CVVDP).
std::map<std::string, std::optional<double>> metric_means(const ComparisonResult& result);

// A metric's figure for frames `range` of a run, as metric_means gives the
// whole run's: their mean by the metric's own way of averaging. Nothing for
// a whole-video score (CVVDP), which has none for part of a video, and where
// no frame in range has a score.
std::optional<double> range_mean(const ComparisonResult& result, const MetricDefinition& metric,
                                 std::pair<int, int> range);

// How many of frames `range` of a run score +inf for a metric, as
// identical_frame_counts counts the whole run's, and how many the metric
// scored.
std::pair<long long, long long> identical_in_range(const ComparisonResult& result, const std::string& key,
                                                   std::pair<int, int> range);

// The same of the whole run, its infinite frames counted already (`identical`, identical_frame_counts).
std::pair<long long, long long> identical_in_run(const ComparisonResult& result, const std::string& key,
                                                 const std::map<std::string, long long>& identical);

ScoreStats stats_of(std::span<const float> values, const MetricDefinition& metric);

// The median of `values`, as numpy's: the middle one, or the mean of the two.
double median(std::vector<double> values);

bool worst_is_high(const MetricDefinition& metric);

// ------------------------------------------------------------- a line's points

// The index of a per-frame line's point at exactly `frame`, or nothing.
std::optional<std::size_t> index_of_frame(const MetricCurve& curve, int frame);

// The typical time between a line's points.
double step_of(std::span<const double> times);

// The index of the second containing time `x` on a per-second line, the first
// for a time before it.
std::size_t second_at(const MetricCurve& curve, double x);

// When point `index` begins: its frame's time, or its second's start.
double start_time(const MetricCurve& curve, std::size_t index);

// A line's scores among frames `range` (points_in_range).
std::span<const float> scores_in_range(const MetricCurve& curve, std::pair<int, int> range);

// The frame after a per-second line's last second: where its run reached, as
// it was saved (a ranged run's range_frames end, a whole run's
// cvvdp_frames_reached; vship_run.cpp's cvvdp_result). A ranged run's seconds
// are rounded to whole ones, so they can end before its frames do. Saved
// without either: the last second as long as the longest (seconds at 29.97
// fps are 29 or 30 frames), and a run of one second to the end.
int seconds_end(const SequenceMetricResult& seconds);

// What point `index` of a line is paired by with another's (difference.h):
// its frame number, or for a per-second line (CVVDP) its second's number (a
// run started part way into a second has a shorter first one, paired with
// the other run's whole one).
long long pairing_key(const MetricCurve& curve, std::size_t index);

// `first` minus `second` at each point of `first` (difference.h), as the band
// draws it: in floats, NaN a gap.
std::vector<float> difference_of(const MetricCurve& first, const MetricCurve& second);

// The other metrics at this point: by index where they share the line's
// frame numbers, by frame number where they do not.
std::map<std::string, std::optional<double>> other_values(const MetricCurve& curve, int frame, std::size_t index);

// How many steps either side of the pointer the readout looks for a point to
// snap to.
inline constexpr double hover_search_steps = 5;

// The lines of one metric's page, by series: what they are asked, by frame,
// by time and by the pointer's place. The series' ids follow the table's order.
class PageLines {
public:
    explicit PageLines(const MetricDefinition& metric);

    const std::map<int, MetricCurve>& curves() const { return curves_; }
    // The line of `series_id`, or none.
    const MetricCurve* curve(int series_id) const;

    // Adds or replaces a line; takes one away, whether there was one.
    void set(int series_id, MetricCurve curve) { curves_[series_id] = std::move(curve); }
    bool erase(int series_id) { return curves_.erase(series_id) > 0; }
    // Gives the lines the new ids `renumbered` names (old to new).
    void renumber(const std::map<int, int>& renumbered);
    // Whether there is such a line; for set_label, whether its name changed.
    bool set_visible(int series_id, bool visible);
    bool set_label(int series_id, const QString& label);

    // The frame numbers the shown lines span, for the Go to frame box.
    std::pair<int, int> frame_range() const;
    // The series ids of the two shown lines, in the table's order, when
    // exactly two are shown: the pair the band draws.
    std::optional<std::pair<int, int>> difference_pair() const;
    // The seconds frames `frames.first` to `frames.second` take, over the
    // shown lines with a point among them; nothing where none has one.
    std::optional<std::pair<double, double>> highlight_of(std::pair<int, int> frames) const;

    // The frame at time `time` on the first shown line, for a range dragged
    // across the chart: its nearest point's, or within a per-second line's
    // second, the frame that far into it. Nothing when no line is shown.
    std::optional<int> frame_at(double time) const;
    // The first shown line's frames in time, for the time boxes
    // (FrameControls::Timeline): a frame's time, and the frame at a time,
    // the first at it or after or the last at it or before, within half a
    // millisecond. A per-second line (CVVDP) places a frame between its
    // seconds' first frames.
    std::optional<double> time_of_frame(int frame) const;
    std::optional<int> frame_at_time(double seconds, bool at_or_after) const;

    // The frame to report for a line at time `x`, value `y` of the pointer: the
    // worst nearby, so that a dip is easy to land on. An infinite `y` (the
    // graph's keys): the frame nearest in time.
    std::size_t find_hover_index(const MetricCurve& curve, double x, double y, double half_window) const;
    // A line's point.
    struct HoverPoint {
        const MetricCurve* curve = nullptr;
        std::size_t index = 0;
    };
    // The same for several lines: one point for all of them.
    std::optional<HoverPoint> find_shared_hover_point(const std::vector<const MetricCurve*>& shown, double x, double y,
                                                      double x_per_pixel) const;

private:
    const MetricDefinition* metric_;
    // Hover snaps to the worst frame nearby: a dip for VMAF, a peak for
    // Butteraugli. The search works on sign * value, so lowest means worst.
    float sign_;
    std::map<int, MetricCurve> curves_;
};

}  // namespace vml::app
