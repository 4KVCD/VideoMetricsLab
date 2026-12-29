#include "vml/weak_frames.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <iterator>
#include <map>
#include <string_view>
#include <utility>

#include "vml/csv_rows.h"
#include "vml/number_format.h"
#include "vml/python_json.h"
#include "vml/python_text.h"
#include "vml/results_summary.h"
#include "vml/stats.h"

namespace vml {

namespace {

using Json = nlohmann::ordered_json;

// Incrementally visits indices in `order` sorted by `before`, stopping when `visit` returns
// false. Uses geometrically growing nth_element + sort chunks so worst_frames() only sorts
// the worst few hundred frames instead of sorting an entire feature-length timeline.
template <typename Before, typename Visit>
void visit_in_order(std::vector<std::size_t>& order, std::size_t chunk, const Before& before, const Visit& visit) {
    for (std::size_t sorted = 0; sorted < order.size(); chunk *= 2) {
        const auto from = order.begin() + static_cast<std::ptrdiff_t>(sorted);
        const auto to = from + static_cast<std::ptrdiff_t>(std::min(order.size() - sorted, chunk));
        std::nth_element(from, to, order.end(), before);  // No-op when `to == end`.
        std::sort(from, to, before);
        for (auto item = from; item != to; ++item) {
            if (!visit(*item)) {
                return;
            }
        }
        sorted = static_cast<std::size_t>(to - order.begin());
    }
}

bool inside(int frame, std::span<const FrameInterval> ranges) {
    return ranges.empty() || std::any_of(ranges.begin(), ranges.end(), [frame](const FrameInterval& range) {
               return frame >= range.first && frame <= range.last;
           });
}

// Deduplicated metric keys from `rules.conditions`, preserving order of first appearance.
std::vector<std::string> condition_keys(const SegmentRules& rules) {
    std::vector<std::string> keys;
    for (const WeakCondition& condition : rules.conditions) {
        if (std::find(keys.begin(), keys.end(), condition.key) == keys.end()) {
            keys.push_back(condition.key);
        }
    }
    return keys;
}

// Always operate on disjoint intervals. Keep the original selection for export.
std::vector<FrameInterval> eligible_intervals(const SegmentRules& rules, int first, int last) {
    if (first > last) return {};
    if (rules.ranges.empty()) return {{first, last}};
    std::vector<FrameInterval> ranges;
    for (auto range : rules.ranges) {
        range.first = std::max(range.first, first);
        range.last = std::min(range.last, last);
        if (range.first <= range.last) ranges.push_back(range);
    }
    std::ranges::sort(ranges, {}, &FrameInterval::first);
    std::size_t used = 0;
    for (const auto range : ranges) {
        if (used && range.first <= static_cast<long long>(ranges[used - 1].last) + 1) {
            ranges[used - 1].last = std::max(ranges[used - 1].last, range.last);
        } else {
            ranges[used++] = range;
        }
    }
    ranges.resize(used);
    return ranges;
}

// One byte records both facts. A bridge is weak but carries no observation.
// Combining the bytes with AND or OR applies the same rule to both facts.
constexpr char observed_bit = 1;
constexpr char weak_bit = 2;
using Mask = std::vector<char>;

Mask weak_mask(const ScoreSamples& samples, const WeakCondition& condition, int begin,
               const std::vector<FrameInterval>& ranges) {
    if (ranges.empty() || samples.frame.empty() || samples.values.empty()) return {};
    Mask mask(static_cast<std::size_t>(ranges.back().last - begin) + 1);
    const auto frames = samples.frame.first(std::min(samples.frame.size(), samples.values.size()));
    bool observed = false;
    for (const auto range : ranges) {
        auto start = std::lower_bound(frames.begin(), frames.end(), range.first);
        // A second beginning before the selection can still cover its first frame.
        if (samples.per_second && start != frames.begin() && (start == frames.end() || *start > range.first)) --start;
        for (auto i = static_cast<std::size_t>(start - frames.begin()); i < frames.size() && frames[i] <= range.last; ++i) {
            if (std::isnan(samples.values[i])) continue;
            observed = true;
            const int first = std::max(range.first, frames[i]);
            const bool next = i + 1 < frames.size() && frames[i + 1] <= range.last;
            const char value = condition.is_weak(samples.values[i]) ? observed_bit | weak_bit : observed_bit;
            if (samples.per_second) {
                const int last = next ? frames[i + 1] - 1 : range.last;
                std::fill(mask.begin() + (first - begin), mask.begin() + (last - begin) + 1, value);
            } else {
                mask[static_cast<std::size_t>(first - begin)] = value;
                if ((value & weak_bit) && next && frames[i + 1] > first + 1 && condition.is_weak(samples.values[i + 1])) {
                    std::fill(mask.begin() + (first - begin) + 1, mask.begin() + (frames[i + 1] - begin), weak_bit);
                }
            }
        }
    }
    if (!observed) return {};
    return mask;
}

long long weak_count(std::span<const char> mask) {
    return std::count_if(mask.begin(), mask.end(), [](char value) { return (value & weak_bit) != 0; });
}

// Computes min/max/mean for `key` over `segment` (including overlapping per-second windows).
// Uses binary search on sorted frame indices so scanning many segments stays linear.
SegmentMetric segment_metric(const ScoreSamples& samples, const std::string& key, const WeakSegment& segment) {
    const auto frames = samples.frame.first(std::min(samples.frame.size(), samples.values.size()));
    auto from = samples.per_second ? std::upper_bound(frames.begin(), frames.end(), segment.first_frame)
                                   : std::lower_bound(frames.begin(), frames.end(), segment.first_frame);
    if (samples.per_second && from != frames.begin()) {
        --from;  // Include the per-second window that started before segment.first_frame.
    }
    const auto after = std::upper_bound(from, frames.end(), segment.last_frame);
    const auto scores = samples.values.subspan(static_cast<std::size_t>(from - frames.begin()),
                                               static_cast<std::size_t>(after - from));
    SegmentMetric metric{key, std::nullopt, std::nullopt, std::nullopt};
    for (double value : scores) {
        if (std::isnan(value)) continue;
        if (!metric.min || value < *metric.min) metric.min = value;
        if (!metric.max || value >= *metric.max) metric.max = value;
    }
    const MetricDefinition* definition = find_metric(key);
    const MetricAggregation aggregation =
        definition != nullptr ? definition->aggregation : MetricAggregation::arithmetic;
    metric.mean = aggregate_scores(scores, aggregation);
    return metric;
}

std::string csv_number(const std::optional<double>& value) { return value ? python_repr(*value) : std::string(); }

}  // namespace

std::optional<ScoreSamples> score_samples(const MetricResultSet& results, std::string_view key) {
    if (const FrameMetricResult* metric = results.frame(key)) {
        return ScoreSamples{metric->frame, metric->time, metric->values, false};
    }
    if (const SequenceMetricResult* metric = results.sequence(key); metric != nullptr && metric->has_timeline()) {
        return ScoreSamples{metric->frame, metric->time, metric->values, true};
    }
    return std::nullopt;
}

std::optional<double> score_at(const ScoreSamples& samples, int frame) {
    const auto after = std::upper_bound(samples.frame.begin(), samples.frame.end(), frame);
    if (after == samples.frame.begin()) {
        return std::nullopt;
    }
    const auto i = static_cast<std::size_t>(after - samples.frame.begin() - 1);
    if ((!samples.per_second && samples.frame[i] != frame) || std::isnan(samples.values[i])) {
        return std::nullopt;
    }
    return samples.values[i];
}

int last_compared_frame(const ComparisonResult& result) {
    int first = INT_MAX;
    int last = -1;
    for (const std::string& key : result.metric_results.keys()) {
        if (const std::optional<ScoreSamples> samples = score_samples(result.metric_results, key);
            samples && !samples->frame.empty()) {
            first = std::min(first, samples->frame.front());
            last = std::max(last, samples->frame.back());
        }
    }
    if (first == INT_MAX || result.compared_frame_count <= 0) {
        return last;
    }
    return std::max(last, static_cast<int>(first + result.compared_frame_count - 1));
}

std::vector<WorstFrame> worst_frames(const ScoreSamples& samples, MetricDirection direction, std::size_t count,
                                     std::span<const FrameInterval> ranges) {
    const std::size_t size = samples.values.size();
    std::vector<std::size_t> order;
    order.reserve(size);
    for (std::size_t i = 0; i < size; ++i) {
        if (!std::isnan(samples.values[i]) && inside(samples.frame[i], ranges)) {
            order.push_back(i);
        }
    }
    if (order.empty() || count == 0) {
        return {};
    }
    // Sort worst score first, breaking ties by ascending frame order.
    const bool high_is_worse = direction == MetricDirection::lower_is_better;
    const auto worse = [&samples, high_is_worse](std::size_t a, std::size_t b) {
        const float score_a = samples.values[a];
        const float score_b = samples.values[b];
        if (score_a != score_b) {
            return high_is_worse ? score_a > score_b : score_a < score_b;
        }
        return a < b;
    };
    // Minimum separation between distinct dips: 1 s or one sample step (with epsilon for rounding).
    const double step = size > 1 ? (samples.time[size - 1] - samples.time[0]) / static_cast<double>(size - 1) : 0.0;
    const double reach = std::max(1.0, step) + 1e-6;

    // Disjoint [start, end] time intervals covered by dips found so far. Any sample within
    // `reach` of an existing interval extends/merges it; an isolated sample starts a new dip.
    std::map<double, double> covered;
    std::vector<WorstFrame> found;
    visit_in_order(order, std::max<std::size_t>(1024, 64 * count), worse, [&](std::size_t i) {
        const double time = samples.time[i];
        double start = time;
        double end = time;
        bool joined = false;
        const auto after = covered.upper_bound(time + reach);
        while (after != covered.begin()) {
            const auto span = std::prev(after);
            if (span->second < time - reach) {
                break;  // Earlier intervals end even sooner.
            }
            start = std::min(start, span->first);
            end = std::max(end, span->second);
            covered.erase(span);
            joined = true;
        }
        if (!joined) {
            if (found.size() == count) {
                return false;
            }
            found.push_back({samples.frame[i], time, samples.values[i]});
        }
        covered.emplace(start, end);
        return true;
    });
    return found;
}

bool WeakCondition::is_weak(double score) const { return comparison == '>' ? score > threshold : score < threshold; }

std::string WeakCondition::text() const { return key + comparison + format_general(threshold, 12); }

std::optional<WeakCondition> parse_weak_condition(std::string_view text) {
    const std::size_t at = text.find_first_of("<>");
    if (at == std::string_view::npos || at == 0 || at + 1 >= text.size()) {
        return std::nullopt;
    }
    // Use python_float() rather than std::from_chars (floating-point from_chars requires macOS 26+).
    const std::optional<double> threshold = python_float(text.substr(at + 1));
    if (!threshold || !std::isfinite(*threshold)) {
        return std::nullopt;
    }
    return WeakCondition{std::string(text.substr(0, at)), text[at], *threshold};
}

SegmentRules saved_segment_rules(const std::vector<std::string>& conditions, bool all, int min_frames,
                                 int merge_frames) {
    SegmentRules rules;
    for (const std::string& text : conditions) {
        if (const std::optional<WeakCondition> condition = parse_weak_condition(text);
            condition && find_metric(condition->key) != nullptr) {
            rules.conditions.push_back(*condition);
        }
    }
    rules.all = all;
    rules.min_frames = std::max(min_frames, 1);
    rules.merge_frames = std::max(merge_frames, 0);
    return rules;
}

SegmentEnd segment_end(const SegmentRules& rules, const MetricDefinition& metric) {
    bool above = false;
    bool below = false;
    for (const WeakCondition& condition : rules.conditions) {
        if (condition.key == metric.key) {
            (condition.comparison == '>' ? above : below) = true;
        }
    }
    if (above != below) {
        return above ? SegmentEnd::highest : SegmentEnd::lowest;
    }
    return metric.direction == MetricDirection::lower_is_better ? SegmentEnd::highest : SegmentEnd::lowest;
}

std::optional<double> segment_end_value(const SegmentMetric& metric, SegmentEnd end) {
    return end == SegmentEnd::highest ? metric.max : metric.min;
}

bool is_worst_end(SegmentEnd end, const MetricDefinition& metric) {
    return (end == SegmentEnd::highest) == (metric.direction == MetricDirection::lower_is_better);
}

std::vector<std::string> condition_texts(const std::vector<WeakCondition>& conditions) {
    std::vector<std::string> texts;
    for (const WeakCondition& condition : conditions) {
        texts.push_back(condition.text());
    }
    return texts;
}

const MetricDefinition* starting_metric(const std::vector<std::string>& keys, std::string_view preferred) {
    if (std::find(keys.begin(), keys.end(), preferred) != keys.end()) {
        if (const MetricDefinition* metric = find_metric(preferred)) {
            return metric;
        }
    }
    for (const std::string& key : keys) {
        if (const MetricDefinition* metric = find_metric(key)) {
            return metric;
        }
    }
    return nullptr;
}

std::optional<WeakCondition> starting_condition_for(const std::vector<WeakCondition>& conditions,
                                                    const std::vector<std::string>& keys, std::string_view preferred) {
    if (std::any_of(conditions.begin(), conditions.end(), [&keys](const WeakCondition& condition) {
            return std::find(keys.begin(), keys.end(), condition.key) != keys.end();
        })) {
        return std::nullopt;
    }
    const MetricDefinition* metric = starting_metric(keys, preferred);
    return metric != nullptr ? std::optional(default_weak_condition(*metric)) : std::nullopt;
}

// Returns the metric definition supplying thresholds/limits for `metric`
// (planes inherit their parent metric; metrics with bands_of inherit that reference metric).
static const MetricDefinition& judged_as(const MetricDefinition& metric) {
    const MetricDefinition& whole = metric.is_plane() ? metric_definition(metric.plane_of) : metric;
    return whole.bands_of.empty() ? whole : metric_definition(whole.bands_of);
}

WeakCondition default_weak_condition(const MetricDefinition& metric) {
    const std::string key(metric.key);
    const MetricDefinition& judged = judged_as(metric);
    const char worse = judged.direction == MetricDirection::lower_is_better ? '>' : '<';
    for (const Threshold& band : judged.thresholds) {
        if (band.comparison == worse) {  // Pick the mildest bad-side threshold band.
            return {key, worse, band.value};
        }
    }
    return {key, worse, judged.weak_limit.value()};  // Every metric without bands defines weak_limit (tested in AddingAMetric).
}

SegmentRules scored_rules(const MetricResultSet& results, const SegmentRules& rules,
                          std::vector<WeakCondition>* left_out) {
    SegmentRules scored = rules;
    scored.conditions.clear();
    for (const WeakCondition& condition : rules.conditions) {
        const std::optional<ScoreSamples> samples = score_samples(results, condition.key);
        if (samples && !samples->frame.empty()) {
            scored.conditions.push_back(condition);
        } else if (left_out != nullptr) {
            left_out->push_back(condition);
        }
    }
    return scored;
}

// The legacy entry points preserve a column for each requested condition.
// Reports with an evaluation omit unscored columns and name them in left_out.
static std::vector<WeakSegment> find_segments(const MetricResultSet& results, const SegmentRules& rules, double fps,
                                              int last_frame, SegmentEvaluation* evaluation) {
    int begin = last_frame;
    for (const auto& condition : rules.conditions) {
        if (auto samples = score_samples(results, condition.key); samples && !samples->frame.empty()) {
            begin = std::min(begin, samples->frame.front());
        }
    }
    const auto ranges = eligible_intervals(rules, begin, last_frame);
    if (!ranges.empty()) begin = ranges.front().first;

    Mask combined;
    std::vector<Mask> masks;
    for (const auto& condition : rules.conditions) {
        const auto samples = score_samples(results, condition.key);
        auto mask = samples ? weak_mask(*samples, condition, begin, ranges) : Mask{};
        if (mask.empty()) {
            if (evaluation) evaluation->coverage.left_out.push_back(condition);
            else masks.emplace_back();
            continue;
        }
        if (evaluation) {
            evaluation->used.conditions.push_back(condition);
            evaluation->counts.push_back({weak_count(mask), 0});
        }
        if (combined.empty()) {
            combined = mask;
        } else if (rules.all) {
            for (std::size_t i = 0; i < combined.size(); ++i) combined[i] &= mask[i];
        } else {
            for (std::size_t i = 0; i < combined.size(); ++i) combined[i] |= mask[i];
        }
        masks.push_back(std::move(mask));
    }
    if (combined.empty()) return {};
    if (evaluation) evaluation->coverage.conditions_evaluated = masks.size();

    // A merge may bridge a short strong run, never an excluded interval. Under
    // ALL, interpolated weakness alone cannot establish a joint observation.
    std::vector<WeakSegment> segments;
    for (const auto range : ranges) {
        const auto before = segments.size();
        long long observed = 0;
        for (auto index = static_cast<std::size_t>(range.first - begin);
             index <= static_cast<std::size_t>(range.last - begin); ++index) {
            const char state = combined[index];
            observed += state & observed_bit;
            if (!(state & weak_bit)) continue;
            const int frame = begin + static_cast<int>(index);
            if (segments.size() > before && frame - segments.back().last_frame - 1 <= rules.merge_frames) {
                segments.back().last_frame = frame;
            } else {
                segments.push_back(WeakSegment{frame, frame, 0.0, 0.0, {}, {}});
            }
        }
        if (!observed) segments.resize(before);
        if (evaluation) evaluation->coverage.frames_evaluated += observed;
    }
    std::erase_if(segments, [&rules](const WeakSegment& segment) { return segment.frames() < rules.min_frames; });

    const auto keys = condition_keys(evaluation ? evaluation->used : rules);
    for (WeakSegment& segment : segments) {
        segment.start_time = fps > 0.0 ? segment.first_frame / fps : 0.0;
        segment.end_time = fps > 0.0 ? (segment.last_frame + 1.0) / fps : 0.0;
        for (const std::string& key : keys) {
            const auto samples = score_samples(results, key);
            segment.metrics.push_back(samples ? segment_metric(*samples, key, segment)
                                              : SegmentMetric{key, std::nullopt, std::nullopt, std::nullopt});
        }
        const auto from = static_cast<std::size_t>(segment.first_frame - begin);
        const auto length = static_cast<std::size_t>(segment.frames());
        for (std::size_t i = 0; i < masks.size(); ++i) {
            const auto& mask = masks[i];
            const auto frames = mask.empty() ? 0 : weak_count(std::span<const char>(mask).subspan(from, length));
            if (evaluation) evaluation->counts[i].in_segments += frames;
            segment.condition_frames.push_back(frames);
        }
    }
    return segments;
}

std::vector<WeakSegment> weak_segments(const MetricResultSet& results, const SegmentRules& rules, double fps,
                                       int last_frame) {
    return find_segments(results, rules, fps, last_frame, nullptr);
}

SegmentEvaluation evaluate_segments(const ComparisonResult& result, const SegmentRules& rules) {
    SegmentEvaluation evaluation;
    evaluation.used = rules;
    evaluation.used.conditions.clear();
    evaluation.segments = find_segments(result.metric_results, rules, result.fps, last_compared_frame(result), &evaluation);
    return evaluation;
}

void add_segment_coverage(Json& entry, const SegmentCoverage& coverage) {
    entry["conditions_attempted"] = coverage.conditions_evaluated + coverage.left_out.size();
    entry["conditions_evaluated"] = coverage.conditions_evaluated;
    entry["frames_evaluated"] = coverage.frames_evaluated;
    if (!coverage.left_out.empty()) entry["left_out"] = condition_texts(coverage.left_out);
}

std::vector<WeakSegment> weak_segments(const ComparisonResult& result, const SegmentRules& rules) {
    return weak_segments(result.metric_results, rules, result.fps, last_compared_frame(result));
}

// Finds the worst single sample inside `segment` via binary search on sorted frame indices.
std::optional<WorstFrame> segment_worst(const ScoreSamples& samples, bool highest_is_worst,
                                        const WeakSegment& segment) {
    std::optional<WorstFrame> worst;
    const auto first = std::lower_bound(samples.frame.begin(), samples.frame.end(), segment.first_frame);
    for (auto index = static_cast<std::size_t>(first - samples.frame.begin());
         index < samples.frame.size() && samples.frame[index] <= segment.last_frame; ++index) {
        const double score = samples.values[index];
        if (std::isnan(score)) {
            continue;
        }
        if (!worst || (highest_is_worst ? score > worst->score : score < worst->score)) {
            worst = WorstFrame{samples.frame[index], samples.time[index], score};
        }
    }
    return worst;
}

std::vector<ConditionCount> condition_counts(const MetricResultSet& results, const SegmentRules& rules,
                                             int last_frame, const std::vector<WeakSegment>& segments) {
    std::vector<ConditionCount> counts(rules.conditions.size());
    for (std::size_t c = 0; c < rules.conditions.size(); ++c) {
        const std::optional<ScoreSamples> samples = score_samples(results, rules.conditions[c].key);
        if (samples && !samples->frame.empty() && samples->frame.front() <= last_frame) {
            const auto ranges = eligible_intervals(rules, samples->frame.front(), last_frame);
            if (!ranges.empty()) {
                const auto mask = weak_mask(*samples, rules.conditions[c], ranges.front().first, ranges);
                counts[c].holds = weak_count(mask);
            }
        }
        for (const WeakSegment& segment : segments) {
            if (c < segment.condition_frames.size()) {
                counts[c].in_segments += segment.condition_frames[c];
            }
        }
    }
    return counts;
}

std::vector<ConditionCount> condition_counts(const ComparisonResult& result, const SegmentRules& rules,
                                             const std::vector<WeakSegment>& segments) {
    return condition_counts(result.metric_results, rules, last_compared_frame(result), segments);
}

namespace {

// Unlike ordered_json::update, transfer the arrays from the completed fields.
void append_fields(Json& document, Json fields) {
    for (auto& [key, value] : fields.items()) document[key] = std::move(value);
}

Json ranges_json(const std::vector<FrameInterval>& ranges) {
    Json list = Json::array();
    for (const FrameInterval& range : ranges) {
        list.push_back(Json{{"first_frame", range.first}, {"last_frame", range.last}});
    }
    return list;
}

Json segment_rules_json(const SegmentRules& rules, const std::vector<WeakCondition>& left_out) {
    Json json{{"conditions", condition_texts(rules.conditions)}};
    if (!left_out.empty()) json["left_out"] = condition_texts(left_out);
    json["combine"] = rules.all ? "all" : "any";
    json["min_frames"] = rules.min_frames;
    json["merge_frames"] = rules.merge_frames;
    return json;
}

// The combined report keeps every requested column, including those a
// particular video could not supply. Project the missing cells while writing
// instead of copying all segments and inserting blanks into each vector.
struct SegmentColumns {
    std::vector<std::string> keys;
    std::vector<bool> omitted;

    SegmentColumns() = default;
    SegmentColumns(const SegmentRules& rules, const SegmentCoverage& coverage) {
        if (coverage.left_out.empty()) return;
        keys = condition_keys(rules);
        for (const auto& condition : rules.conditions) {
            omitted.push_back(std::ranges::any_of(coverage.left_out, [&](const auto& item) {
                return item.key == condition.key;
            }));
        }
    }

    template <class Write>
    void for_metrics(const WeakSegment& segment, Write write) const {
        if (keys.empty()) {
            for (const auto& metric : segment.metrics) write(metric);
            return;
        }
        auto next = segment.metrics.begin();
        for (const auto& key : keys) {
            if (next != segment.metrics.end() && next->key == key) write(*next++);
            else write(SegmentMetric{key, {}, {}, {}});
        }
    }

    template <class T>
    T next_value(const std::vector<T>& values, std::size_t column, std::size_t& next) const {
        if (!omitted.empty() && omitted[column]) return {};
        return next < values.size() ? values[next++] : T{};
    }
};

Json segment_rows_json(const std::vector<WeakSegment>& segments, const SegmentRules& rules,
                       const SegmentColumns& columns = {}) {
    Json list = Json::array();
    const auto labels = condition_texts(rules.conditions);
    for (const WeakSegment& segment : segments) {
        Json& row = list.emplace_back();
        row["first_frame"] = segment.first_frame;
        row["last_frame"] = segment.last_frame;
        row["start_time"] = segment.start_time;
        row["end_time"] = segment.end_time;
        row["frames"] = segment.frames();
        auto& metrics = row["metrics"] = Json::object();
        columns.for_metrics(segment, [&](const SegmentMetric& metric) {
            auto& values = metrics[metric.key];
            values["min"] = json_number(metric.min);
            values["max"] = json_number(metric.max);
            values["mean"] = json_number(metric.mean);
        });
        row["weak_by"] = Json::array();
        row["condition_frames"] = Json::object();
        auto& weak_by = row["weak_by"];
        auto& condition_frames = row["condition_frames"];
        std::size_t next = 0;
        for (std::size_t c = 0; c < labels.size(); ++c) {
            const auto count = columns.next_value(segment.condition_frames, c, next);
            condition_frames[labels[c]] = count;
            if (count > 0) weak_by.push_back(labels[c]);
        }
    }
    return list;
}

void append_segment_rows(std::string& text, const std::vector<WeakSegment>& segments, std::string_view prefix,
                         const SegmentColumns& columns = {}) {
    for (const WeakSegment& segment : segments) {
        text += prefix;
        text += std::to_string(segment.first_frame) + "," + std::to_string(segment.last_frame) + "," +
                python_repr(segment.start_time) + "," + python_repr(segment.end_time) + "," +
                std::to_string(segment.frames());
        columns.for_metrics(segment, [&](const SegmentMetric& metric) {
            text += "," + csv_number(metric.min) + "," + csv_number(metric.max) + "," + csv_number(metric.mean);
        });
        text += "\r\n";
    }
}

}  // namespace

Json segments_json(const std::vector<WeakSegment>& segments, const SegmentRules& rules,
                   const std::vector<WeakCondition>& left_out) {
    Json json = segment_rules_json(rules, left_out);
    json["ranges"] = ranges_json(rules.ranges);
    json["segments"] = segment_rows_json(segments, rules);
    return json;
}

static Json segment_totals(const ComparisonResult& result, const SegmentRules& rules,
                           const std::vector<WeakSegment>& segments, const std::vector<ConditionCount>& held,
                           const SegmentColumns& columns = {}) {
    long long frames = 0;
    double seconds = 0.0;
    for (const WeakSegment& segment : segments) {
        frames += segment.frames();
        seconds += segment.end_time - segment.start_time;
    }
    // Total candidate frames: full compared range, or the intersection with `rules.ranges`.
    long long counted = result.compared_frame_count;
    if (!rules.ranges.empty() && counted > 0) {
        const int last = last_compared_frame(result);
        const int first = static_cast<int>(std::max(0LL, last - counted + 1));
        counted = 0;
        for (const auto range : eligible_intervals(rules, first, last)) {
            counted += static_cast<long long>(range.last) - range.first + 1;
        }
    }
    Json counts = Json::array();
    std::size_t next = 0;
    for (std::size_t c = 0; c < rules.conditions.size(); ++c) {
        const auto count = columns.next_value(held, c, next);
        counts.push_back(Json{{"condition", rules.conditions[c].text()},
                              {"holds", count.holds},
                              {"in_segments", count.in_segments}});
    }
    return Json{{"segment_count", segments.size()},
                {"weak_frames", frames},
                {"weak_seconds", seconds},
                {"weak_percent", counted > 0 ? Json(100.0 * static_cast<double>(frames) / static_cast<double>(counted))
                                             : Json(nullptr)},
                {"condition_counts", std::move(counts)}};
}

Json segments_summary_json(const ComparisonResult& result, const SegmentRules& rules,
                           const std::vector<WeakSegment>& segments) {
    return segment_totals(result, rules, segments, condition_counts(result, rules, segments));
}

Json evaluated_segments_json(const ComparisonResult& result, const SegmentEvaluation& evaluation, bool include_rows) {
    Json json = include_rows ? segments_json(evaluation.segments, evaluation.used, evaluation.coverage.left_out)
                             : Json::object();
    append_fields(json, segment_totals(result, evaluation.used, evaluation.segments, evaluation.counts));
    add_segment_coverage(json, evaluation.coverage);
    return json;
}

Json video_segments_json(const ComparisonResult& result, const std::vector<WeakSegment>& segments,
                         const SegmentRules& rules, const std::vector<WeakCondition>& left_out) {
    Json json = segments_json(segments, rules, left_out);
    append_fields(json, segments_summary_json(result, rules, segments));
    return json;
}

Json segments_file_json(const ComparisonResult& result, const std::vector<WeakSegment>& segments,
                        const SegmentRules& rules, const std::vector<WeakCondition>& left_out) {
    Json file = document_head(segments_format);
    append_fields(file, video_segments_json(result, segments, rules, left_out));
    return file;
}

VideoSegmentsFile video_segments_file(const ComparisonResult& result, const SegmentRules& rules, bool json, bool csv,
                                      const SegmentEvaluation* evaluation) {
    if (!json && !csv) {
        const auto used = scored_rules(result.metric_results, rules);
        return {segments_file_suffix(used.conditions.empty() ? rules : used), {}, {}};
    }
    SegmentEvaluation local;
    if (!evaluation) {
        local = evaluate_segments(result, rules);
        evaluation = &local;
    }
    const auto& used = evaluation->used;
    VideoSegmentsFile file{segments_file_suffix(used.conditions.empty() ? rules : used), {}, {}};
    if (json) {
        Json document = document_head(segments_format);
        append_fields(document, evaluated_segments_json(result, *evaluation, true));
        file.json = python_json_dumps(document) + "\n";
    }
    if (csv) file.csv = segments_csv(evaluation->segments, used);
    return file;
}

std::string segments_file_suffix(const SegmentRules& rules) {
    return join(condition_keys(rules), "+") + ".segments";
}

std::string segments_csv(const std::vector<WeakSegment>& segments, const SegmentRules& rules) {
    std::string text = "first_frame,last_frame,start_time,end_time,frames";
    for (const std::string& key : condition_keys(rules)) {
        text += "," + key + "_min," + key + "_max," + key + "_mean";
    }
    text += "\r\n";
    append_segment_rows(text, segments, {});
    return text;
}

namespace {

using ScoredMetrics = std::vector<std::pair<std::string, ScoreSamples>>;

// Returns all metrics present in `results` along with their ScoreSamples, in registry order.
ScoredMetrics scored_metrics(const MetricResultSet& results) {
    ScoredMetrics scored;
    for (const MetricDefinition& definition : metrics()) {
        if (std::optional<ScoreSamples> samples = score_samples(results, definition.key)) {
            scored.emplace_back(std::string(definition.key), *samples);
        }
    }
    return scored;
}

Json worst_rows_json(const ScoredMetrics& scored, const std::vector<WorstFrame>& worst) {
    Json list = Json::array();
    for (std::size_t i = 0; i < worst.size(); ++i) {
        Json scores = Json::object();
        for (const auto& [metric, samples] : scored) {
            scores[metric] = json_number(score_at(samples, worst[i].frame));
        }
        list.push_back(Json{{"rank", i + 1},
                            {"frame", worst[i].frame},
                            {"time", worst[i].time},
                            {"scores", std::move(scores)}});
    }
    return list;
}

}  // namespace

Json worst_frames_json(const MetricResultSet& results, const std::string& key, const std::vector<WorstFrame>& worst,
                       std::size_t dips, const std::vector<FrameInterval>& ranges) {
    Json json = document_head(worst_frames_format);
    json["metric"] = key;
    json["dips"] = dips;
    json["ranges"] = ranges_json(ranges);
    json["worst_frames"] = worst_rows_json(scored_metrics(results), worst);
    return json;
}

std::string worst_frames_csv(const MetricResultSet& results, const std::vector<WorstFrame>& worst) {
    const auto scored = scored_metrics(results);
    std::string text = "rank,frame,time";
    for (const auto& [metric, samples] : scored) {
        text += "," + metric;
    }
    text += "\r\n";
    for (std::size_t i = 0; i < worst.size(); ++i) {
        text += std::to_string(i + 1) + "," + std::to_string(worst[i].frame) + "," + python_repr(worst[i].time);
        for (const auto& [metric, samples] : scored) {
            text += "," + csv_number(score_at(samples, worst[i].frame));
        }
        text += "\r\n";
    }
    return text;
}

std::string worst_frames_file_suffix(const std::string& key) { return key + ".worst"; }

namespace {

using EveryMetricsWorst = std::vector<std::pair<std::string, std::vector<WorstFrame>>>;

// Computes worst-frame dips for every scored metric, in registry order.
EveryMetricsWorst every_metrics_worst(const ScoredMetrics& scored, std::size_t dips) {
    EveryMetricsWorst every;
    for (const auto& [key, samples] : scored) {
        every.emplace_back(key, worst_frames(samples, metric_definition(key).direction, dips));
    }
    return every;
}

// Builds the multi-metric worst-frames JSON report.
Json report_json(const ScoredMetrics& scored, const EveryMetricsWorst& every, std::size_t dips) {
    Json list = Json::array();
    for (const auto& [key, worst] : every) {
        list.push_back(Json{{"metric", key}, {"worst_frames", worst_rows_json(scored, worst)}});
    }
    Json report = document_head(worst_frames_report_format);
    report["dips"] = dips;
    report["metrics"] = std::move(list);
    return report;
}

std::string report_csv(const MetricResultSet& results, const EveryMetricsWorst& every) {
    std::string text;
    for (const auto& [key, worst] : every) {
        const std::string table = worst_frames_csv(results, worst);
        const std::size_t header_end = table.find('\n') + 1;
        if (text.empty()) {
            text = "metric," + table.substr(0, header_end);
        }
        for (std::size_t start = header_end; start < table.size();) {
            const std::size_t end = table.find('\n', start) + 1;
            text += key + "," + table.substr(start, end - start);
            start = end;
        }
    }
    return text;
}

}  // namespace

WeakFrameReports worst_frames_reports(const MetricResultSet& results, std::size_t dips, bool json, bool csv) {
    WeakFrameReports reports;
    if (!json && !csv) {
        return reports;
    }
    const auto scored = scored_metrics(results);
    const EveryMetricsWorst every = every_metrics_worst(scored, dips);
    if (json) {
        reports.json = report_json(scored, every, dips);
    }
    if (csv) {
        reports.csv = report_csv(results, every);
    }
    return reports;
}

WeakFrameReports weak_segment_reports(const std::vector<SegmentsReportVideo>& videos, SegmentRules rules,
                                      bool json, bool csv) {
    WeakFrameReports reports;
    if (!json && !csv) return reports;
    rules.ranges.clear();  // The dialog's selection does not restrict a multi-video report.
    if (json) {
        reports.json = document_head(segments_report_format);
        append_fields(reports.json, segment_rules_json(rules, {}));
        reports.json["videos"] = Json::array();
    }
    if (csv) reports.csv = std::string(utf8_bom) + "video,reference," + segments_csv({}, rules);
    for (const auto& video : videos) {
        SegmentEvaluation local;
        const auto* evaluation = video.evaluation;
        if (!evaluation) {
            local = evaluate_segments(*video.result, rules);
            evaluation = &local;
        }
        const SegmentColumns columns(rules, evaluation->coverage);
        const auto& segments = evaluation->segments;
        if (json) {
            Json entry{{"name", video.name}, {"path", video.path}, {"reference", video.reference}};
            append_fields(entry, segment_totals(*video.result, rules, segments, evaluation->counts, columns));
            add_segment_coverage(entry, evaluation->coverage);
            entry["segments"] = segment_rows_json(segments, rules, columns);
            reports.json["videos"].push_back(std::move(entry));
        }
        if (csv) {
            append_segment_rows(reports.csv, segments, csv_cell(video.name) + "," + csv_cell(video.reference) + ",", columns);
        }
    }
    return reports;
}

}  // namespace vml
