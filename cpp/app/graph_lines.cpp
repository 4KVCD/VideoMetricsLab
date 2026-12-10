#include "graph_lines.h"

#include <algorithm>
#include <cmath>

#include <nlohmann/json.hpp>

#include "vml/difference.h"
#include "vml/frame_times.h"

namespace vml::app {

bool worst_is_high(const MetricDefinition& metric) { return metric.direction == MetricDirection::lower_is_better; }

std::map<std::string, long long> identical_frame_counts(const ComparisonResult& result) {
    std::map<std::string, long long> counts;
    for (const MetricDefinition& metric : metrics()) {
        if (const FrameMetricResult* frame = result.metric_results.frame(std::string(metric.key))) {
            const auto count = std::count_if(frame->values.begin(), frame->values.end(),
                                             [](float value) { return std::isinf(value) && value > 0; });
            if (count > 0) {
                counts[std::string(metric.key)] = count;
            }
        }
    }
    return counts;
}

std::map<std::string, std::optional<double>> metric_means(const ComparisonResult& result) {
    std::map<std::string, std::optional<double>> means;
    for (const MetricDefinition& metric : metrics()) {
        const std::string key(metric.key);
        if (const SequenceMetricResult* sequence = result.metric_results.sequence(key)) {
            means[key] = sequence->score;
        } else if (const FrameMetricResult* frame = result.metric_results.frame(key);
                   frame != nullptr && !frame->values.empty()) {
            means[key] = frame->aggregate();
        } else {
            means[key] = std::nullopt;
        }
    }
    return means;
}

namespace {

// The value recorded for exactly `frame`, or nothing; never a neighbour's.
std::optional<double> value_at_frame(std::span<const int> frames, std::span<const float> values, int frame) {
    const auto found = std::lower_bound(frames.begin(), frames.end(), frame);
    if (found == frames.end() || *found != frame) {
        return std::nullopt;
    }
    const double value = values[static_cast<std::size_t>(found - frames.begin())];
    return std::isnan(value) ? std::nullopt : std::optional(value);
}

// A per-second line's value for `frame`: its second's, the last to start at or
// before it (`starts`, the seconds' first frames). Nothing before the first
// second, or at or past `end`, the frame after the last.
std::optional<double> value_in_second(std::span<const int> starts, std::span<const float> values, int end,
                                      int frame) {
    const std::optional<std::size_t> second = last_at_or_before(starts, frame);
    if (!second || frame >= end) {
        return std::nullopt;
    }
    const double value = values[*second];
    return std::isnan(value) ? std::nullopt : std::optional(value);
}

}  // namespace

int seconds_end(const SequenceMetricResult& seconds) {
    const auto saved = [&seconds](const char* key, bool second) -> std::optional<int> {
        const auto found = seconds.provenance.parameters.find(key);
        if (found == seconds.provenance.parameters.end()) {
            return std::nullopt;
        }
        const nlohmann::json value = nlohmann::json::parse(found->second, nullptr, false);
        const nlohmann::json& reach = second ? (value.is_array() && value.size() == 2 ? value[1] : nlohmann::json())
                                             : value;
        return reach.is_number_integer() ? std::optional(reach.get<int>()) : std::nullopt;
    };
    if (const std::optional<int> reached = saved("range_frames", true)) {
        return *reached;
    }
    if (const std::optional<int> reached = saved("cvvdp_frames_reached", false)) {
        return *reached;
    }
    int longest = 0;
    for (std::size_t i = 1; i < seconds.frame.size(); ++i) {
        longest = std::max(longest, seconds.frame[i] - seconds.frame[i - 1]);
    }
    return longest == 0 ? std::numeric_limits<int>::max() : seconds.frame.back() + longest;
}

std::optional<std::size_t> index_of_frame(const MetricCurve& curve, int frame) {
    const auto found = std::lower_bound(curve.frames.begin(), curve.frames.end(), frame);
    if (found == curve.frames.end() || *found != frame) {
        return std::nullopt;
    }
    return static_cast<std::size_t>(found - curve.frames.begin());
}

double step_of(std::span<const double> times) {
    return times.size() > 1 ? (times.back() - times.front()) / static_cast<double>(times.size() - 1) : 1.0;
}

std::size_t second_at(const MetricCurve& curve, double x) {
    return last_at_or_before<double>(curve.starts, x).value_or(0);
}

double start_time(const MetricCurve& curve, std::size_t index) {
    return curve.starts.empty() ? curve.times[index] : curve.starts[index];
}

namespace {

// The points of a line among frames `range` (first, last) as [begin, end)
// indices into `frames` (ascending): those numbered within it, or for a
// per-second line, whose points are numbered by their second's first frame,
// the seconds that overlap it.
std::pair<std::size_t, std::size_t> points_in_range(std::span<const int> frames, std::pair<int, int> range,
                                                     bool per_second) {
    const auto index = [frames](auto at) { return static_cast<std::size_t>(at - frames.begin()); };
    std::size_t begin = index(std::lower_bound(frames.begin(), frames.end(), range.first));
    const std::size_t end = index(std::upper_bound(frames.begin(), frames.end(), range.second));
    if (per_second && begin > 0 && (begin == frames.size() || frames[begin] != range.first)) {
        --begin;  // the second the range's first frame is in began before it
    }
    return {begin, std::max(begin, end)};
}

// When points `begin` to `end` - 1 of a line begin and end in time: from half
// a frame before the first frame to half a frame after the last, or for a
// per-second line, from the first second's start to the last's end.
std::pair<double, double> time_span(const MetricCurve& curve, std::size_t begin, std::size_t end) {
    if (!curve.starts.empty()) {
        // Each second's point is drawn at its middle, so it ends as far after.
        return {curve.starts[begin], 2 * curve.times[end - 1] - curve.starts[end - 1]};
    }
    // The time of a frame number, from the line's whole span: a subsampled
    // line's points are several frames apart.
    const int numbers = curve.frames.back() - curve.frames.front();
    const double half_frame = numbers > 0 ? (curve.times.back() - curve.times.front()) / numbers / 2 : 0.0;
    return {curve.times[begin] - half_frame, curve.times[end - 1] + half_frame};
}

}  // namespace

std::span<const float> scores_in_range(const MetricCurve& curve, std::pair<int, int> range) {
    const auto [begin, end] = points_in_range(curve.frames, range, !curve.starts.empty());
    return curve.values.subspan(begin, end - begin);
}

std::optional<double> range_mean(const ComparisonResult& result, const MetricDefinition& metric,
                                 std::pair<int, int> range) {
    const FrameMetricResult* frame = result.metric_results.frame(std::string(metric.key));
    if (frame == nullptr) {
        return std::nullopt;
    }
    const auto [begin, end] = points_in_range(frame->frame, range, false);
    const std::span<const float> values = std::span(frame->values).subspan(begin, end - begin);
    const std::vector<double> scores(values.begin(), values.end());
    return aggregate_scores(scores, metric.aggregation);
}

std::pair<long long, long long> identical_in_range(const ComparisonResult& result, const std::string& key,
                                                   std::pair<int, int> range) {
    const FrameMetricResult* frame = result.metric_results.frame(key);
    if (frame == nullptr) {
        return {0, 0};
    }
    const auto [begin, end] = points_in_range(frame->frame, range, false);
    const std::span<const float> values = std::span(frame->values).subspan(begin, end - begin);
    return {std::count_if(values.begin(), values.end(), [](float value) { return std::isinf(value) && value > 0; }),
            static_cast<long long>(values.size())};
}

std::pair<long long, long long> identical_in_run(const ComparisonResult& result, const std::string& key,
                                                 const std::map<std::string, long long>& identical) {
    const auto found = identical.find(key);
    if (found == identical.end()) {
        return {0, 0};
    }
    return {found->second, static_cast<long long>(result.metric_results.frame(key)->values.size())};
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return numpy_median(values);
}

ScoreStats stats_of(std::span<const float> values, const MetricDefinition& metric) {
    const std::vector<double> scores(values.begin(), values.end());
    return compute_stats(scores, metric.thresholds, metric.aggregation, metric.direction);
}

long long pairing_key(const MetricCurve& curve, std::size_t index) {
    return curve.starts.empty() ? static_cast<long long>(curve.frames[index]) : second_number(curve.starts[index]);
}

std::vector<float> difference_of(const MetricCurve& first, const MetricCurve& second) {
    const std::vector<double> differences =
        first.starts.empty() ? frame_difference(first.frames, first.values, second.frames, second.values)
                             : second_difference(first.starts, first.values, second.starts, second.values);
    std::vector<float> drawn;
    drawn.reserve(differences.size());
    for (const double difference : differences) {
        drawn.push_back(static_cast<float>(difference));
    }
    return drawn;
}

std::map<std::string, std::optional<double>> other_values(const MetricCurve& curve, int frame, std::size_t index) {
    std::map<std::string, std::optional<double>> values;
    for (const MetricCurve::Other& other : curve.others) {
        const std::string key(other.metric->key);
        if (other.by_second) {
            values[key] = value_in_second(other.frames, other.values, other.seconds_end, frame);
        } else if (other.same_frames) {
            const double value = other.values[index];
            values[key] = std::isnan(value) ? std::nullopt : std::optional(value);  // NaN: not scored here
        } else {
            values[key] = value_at_frame(other.frames, other.values, frame);
        }
    }
    return values;
}

// ------------------------------------------------------------- a page's lines

namespace {

// A line's points in time: each frame's time on a per-frame line, each
// second's start on a per-second one.
std::span<const double> point_times(const MetricCurve& curve) {
    return curve.starts.empty() ? curve.times : std::span<const double>(curve.starts);
}

// Whether a line is shown with a time for each of its frames, so that a time
// can be found among its frames and the other way round.
bool shown_in_time(const MetricCurve& curve) {
    return curve.visible && !curve.frames.empty() && point_times(curve).size() == curve.frames.size();
}

}  // namespace

PageLines::PageLines(const MetricDefinition& metric)
    : metric_(&metric), sign_(worst_is_high(metric) ? -1.0F : 1.0F) {}

const MetricCurve* PageLines::curve(int series_id) const {
    const auto found = curves_.find(series_id);
    return found == curves_.end() ? nullptr : &found->second;
}

void PageLines::renumber(const std::map<int, int>& renumbered) {
    std::map<int, MetricCurve> curves;
    for (auto& [id, curve] : curves_) {
        const auto found = renumbered.find(id);
        curves.emplace(found == renumbered.end() ? id : found->second, std::move(curve));
    }
    curves_ = std::move(curves);
}

bool PageLines::set_visible(int series_id, bool visible) {
    const auto found = curves_.find(series_id);
    if (found == curves_.end()) {
        return false;
    }
    found->second.visible = visible;
    return true;
}

bool PageLines::set_label(int series_id, const QString& label) {
    const auto found = curves_.find(series_id);
    if (found == curves_.end() || found->second.label == label) {
        return false;
    }
    found->second.label = label;
    return true;
}

std::pair<int, int> PageLines::frame_range() const {
    std::optional<int> lo;
    std::optional<int> hi;
    for (const auto& [id, curve] : curves_) {
        if (!curve.visible || curve.frames.empty()) {
            continue;
        }
        lo = lo ? std::min(*lo, curve.frames.front()) : curve.frames.front();
        hi = hi ? std::max(*hi, curve.frames.back()) : curve.frames.back();
    }
    return {lo.value_or(0), hi.value_or(0)};
}

std::optional<std::pair<int, int>> PageLines::difference_pair() const {
    // The series' ids follow the table's order.
    std::vector<int> shown;
    for (const auto& [id, curve] : curves_) {
        if (curve.visible) {
            shown.push_back(id);
        }
    }
    if (shown.size() != 2) {
        return std::nullopt;
    }
    return std::pair(shown[0], shown[1]);
}

std::optional<std::pair<double, double>> PageLines::highlight_of(std::pair<int, int> frames) const {
    // From the shown lines with points among the frames, together: the runs
    // of one video share its times, a shorter line reaches only part of the
    // range, and a subsampled one without a point there is passed over.
    std::optional<std::pair<double, double>> seconds;
    for (const auto& [id, curve] : curves_) {
        if (!curve.visible) {
            continue;
        }
        const auto [begin, end] = points_in_range(curve.frames, frames, !curve.starts.empty());
        if (begin < end) {
            const auto [first, second] = time_span(curve, begin, end);
            seconds = seconds ? std::pair(std::min(seconds->first, first), std::max(seconds->second, second))
                              : std::pair(first, second);
        }
    }
    return seconds;
}

std::optional<int> PageLines::frame_at(double time) const {
    for (const auto& [id, curve] : curves_) {
        if (!curve.visible || curve.frames.empty()) {
            continue;
        }
        if (curve.starts.empty()) {
            return curve.frames[nearest_index(curve.times, time)];
        }
        // A per-second line: the frame as far into its second as `time` is,
        // counted up to the next second's first frame. The last second's
        // frames are not known: its first.
        const std::size_t second = second_at(curve, time);
        if (second + 1 >= curve.frames.size()) {
            return curve.frames[second];
        }
        const double start = curve.starts[second];
        const double length = curve.starts[second + 1] - start;
        const int count = curve.frames[second + 1] - curve.frames[second];
        const double into = length > 0 ? std::clamp((time - start) / length, 0.0, 1.0) : 0.0;
        return curve.frames[second] + std::clamp(static_cast<int>(into * count), 0, std::max(0, count - 1));
    }
    return std::nullopt;
}

std::optional<double> PageLines::time_of_frame(int frame) const {
    // From the first shown line whose frames reach `frame`, else the first
    // shown line at its own pace: the frame boxes reach the longest line's
    // last frame (frame_range). The first line alone answered before, so a
    // frame past its end was given its pace, not the longer line's time.
    const MetricCurve* chosen = nullptr;
    for (const auto& [id, curve] : curves_) {
        if (!shown_in_time(curve)) {
            continue;
        }
        if (chosen == nullptr || frame <= curve.frames.back()) {
            chosen = &curve;
        }
        if (frame <= curve.frames.back()) {
            break;
        }
    }
    if (chosen == nullptr) {
        return std::nullopt;
    }
    const MetricCurve& curve = *chosen;
    const std::span<const double> times = point_times(curve);
    // Between two points, as far between their times as between their frames.
    const std::size_t i = last_at_or_before(curve.frames, frame).value_or(0);
    if (i + 1 >= curve.frames.size()) {
        // Past the last point: at the line's own pace.
        const double per_frame = curve.frames.size() > 1 && curve.frames.back() > curve.frames.front()
                                     ? (times.back() - times.front()) /
                                           static_cast<double>(curve.frames.back() - curve.frames.front())
                                     : 0.0;
        return times[i] + per_frame * static_cast<double>(frame - curve.frames[i]);
    }
    const double span = static_cast<double>(curve.frames[i + 1] - curve.frames[i]);
    return times[i] + (times[i + 1] - times[i]) * static_cast<double>(frame - curve.frames[i]) / span;
}

std::optional<int> PageLines::frame_at_time(double seconds, bool at_or_after) const {
    if (metric_->kind != MetricKind::sequence) {
        // The first shown line the time is not past the end of answers, as
        // the first line with the frame does in time_of_frame.
        std::vector<LineTimes> lines;
        for (const auto& [id, curve] : curves_) {
            if (shown_in_time(curve)) {
                lines.push_back({curve.frames, curve.times, 0.0});
            }
        }
        return vml::frame_at_time(lines, seconds, at_or_after);
    }
    // A per-second line: its frames are not each known; the frame that far
    // into its second (frame_at), stepped to the side asked.
    if (std::none_of(curves_.begin(), curves_.end(), [](const auto& line) { return shown_in_time(line.second); })) {
        return std::nullopt;
    }
    const std::optional<int> frame = frame_at(seconds);
    if (!frame) {
        return std::nullopt;
    }
    const std::optional<double> time = time_of_frame(*frame);
    if (time && at_or_after && *time < seconds - half_a_millisecond) {
        return *frame + 1;
    }
    if (time && !at_or_after && *time > seconds + half_a_millisecond) {
        return *frame > 0 ? std::optional(*frame - 1) : std::nullopt;
    }
    return frame;
}

std::size_t PageLines::find_hover_index(const MetricCurve& curve, double x, double y, double half_window) const {
    // The frame to report for the line at the pointer. Not merely the one
    // nearest in time, which makes a narrow dip hard to land on: of the
    // points within `half_window`, the one nearest in time at or below the
    // pointer's height, else the lowest (mirrored for a lower-is-better
    // metric: the worst frame either way).
    const std::span<const double> times = curve.times;
    const auto lo =
        static_cast<std::size_t>(std::lower_bound(times.begin(), times.end(), x - half_window) - times.begin());
    const auto hi =
        static_cast<std::size_t>(std::upper_bound(times.begin(), times.end(), x + half_window) - times.begin());
    if (lo >= hi) {
        return nearest_index(times, x);
    }
    if (std::isinf(y)) {
        // The graph's keys (ChartWidget::move_key_cursor): the frame at
        // their cursor itself, scored or not, never a dip near it.
        return nearest_index(times, x);
    }
    // Compared as 32-bit floats, as numpy compares the scores with the
    // pointer. NaN is never at or below it.
    const auto at_or_below = static_cast<float>(y * sign_);
    std::optional<std::size_t> nearest;
    double nearest_distance = 0;
    std::optional<std::size_t> lowest;
    float lowest_value = 0;
    for (std::size_t i = lo; i < hi; ++i) {
        const float value = curve.values[i] * sign_;
        if (value <= at_or_below) {
            const double distance = std::abs(times[i] - x);
            if (!nearest || distance < nearest_distance) {
                nearest = i;
                nearest_distance = distance;
            }
        }
        if (std::isfinite(value) && (!lowest || value < lowest_value)) {
            lowest = i;
            lowest_value = value;
        }
    }
    if (nearest) {
        return *nearest;
    }
    // Every point near the pointer missing this metric: the nearest frame in
    // time, whose readout says it has no value.
    return lowest ? *lowest : nearest_index(times, x);
}

std::optional<PageLines::HoverPoint> PageLines::find_shared_hover_point(const std::vector<const MetricCurve*>& shown,
                                                                       double x, double y, double x_per_pixel) const {
    // find_hover_index for several lines: one point for all of them, by the
    // same rule over their points together, whose moment and frame every
    // line's readout is of. Nothing when no line has a scored point near `x`.
    if (std::isinf(y)) {
        // The graph's keys (ChartWidget::move_key_cursor): the point nearest
        // their cursor in time, scored or not; the first line's of two as
        // near, the one the cursor steps along (ChartWidget::key_times).
        std::optional<HoverPoint> nearest;
        double nearest_distance = 0;
        for (const MetricCurve* curve : shown) {
            if (curve->times.empty()) {
                continue;
            }
            const std::size_t index = nearest_index(curve->times, x);
            const double distance = std::abs(curve->times[index] - x);
            if (!nearest || distance < nearest_distance) {
                nearest = HoverPoint{curve, index};
                nearest_distance = distance;
            }
        }
        return nearest;
    }
    const auto at_or_below = static_cast<float>(y * sign_);
    std::optional<HoverPoint> best;
    double best_distance = 0;
    std::optional<HoverPoint> fallback;
    float fallback_value = 0;
    for (const MetricCurve* curve : shown) {
        const std::span<const double> times = curve->times;
        const double half_window = std::max(step_of(times), x_per_pixel) * hover_search_steps;
        const auto lo = std::lower_bound(times.begin(), times.end(), x - half_window) - times.begin();
        const auto hi = std::upper_bound(times.begin(), times.end(), x + half_window) - times.begin();
        if (lo >= hi) {
            continue;
        }
        std::optional<std::ptrdiff_t> lowest;
        float lowest_value = 0;
        std::optional<std::ptrdiff_t> nearest;
        double nearest_distance = 0;
        for (auto i = lo; i < hi; ++i) {
            const float value = curve->values[static_cast<std::size_t>(i)] * sign_;
            if (std::isfinite(value) && (!lowest || value < lowest_value)) {
                lowest = i;
                lowest_value = value;
            }
            if (value <= at_or_below) {
                const double distance = std::abs(times[static_cast<std::size_t>(i)] - x);
                if (!nearest || distance < nearest_distance) {
                    nearest = i;
                    nearest_distance = distance;
                }
            }
        }
        if (lowest && (!fallback || lowest_value < fallback_value)) {
            fallback = HoverPoint{curve, static_cast<std::size_t>(*lowest)};
            fallback_value = lowest_value;
        }
        if (nearest && (!best || nearest_distance < best_distance)) {
            best = HoverPoint{curve, static_cast<std::size_t>(*nearest)};
            best_distance = nearest_distance;
        }
    }
    return best ? best : fallback;
}

}  // namespace vml::app
