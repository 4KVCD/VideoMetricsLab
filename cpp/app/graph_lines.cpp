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

}  // namespace vml::app
