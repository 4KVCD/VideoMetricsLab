#include "worst_frame_list.h"

#include <cmath>

#include "metric_order.h"
#include "window_helpers.h"
#include "vml/metrics.h"
#include "vml/results.h"
#include "vml/weak_frames.h"

namespace vml::app {

std::vector<std::string> metric_keys(const ComparisonResult& result) {
    std::vector<std::string> keys;
    for (const MetricDefinition* definition : shown_metrics()) {
        if (score_samples(result.metric_results, std::string(definition->key))) {
            keys.emplace_back(definition->key);
        }
    }
    return keys;
}

WorstFrameList worst_frame_list(const std::string& identity, const ComparisonResult& result, const std::string& key,
                                std::size_t count, std::optional<std::pair<int, int>> range) {
    const MetricDefinition& definition = metric_definition(key);
    WorstFrameList list{identity, key, qt_text(definition.label), count, range, {}};
    const std::optional<ScoreSamples> samples = score_samples(result.metric_results, key);
    if (!samples || count == 0) {
        return list;
    }
    std::vector<FrameInterval> ranges;
    if (range) {
        ranges.push_back({range->first, range->second});
    }
    for (const WorstFrame& worst : worst_frames(*samples, definition.direction, count, ranges)) {
        list.stops.push_back({worst.frame, qt_text(definition.format_value(worst.score))});
    }
    return list;
}

WorstFrameList segment_list(const std::string& identity, const ComparisonResult& result, const SegmentRules& rules,
                            const std::string& key) {
    const MetricDefinition& definition = metric_definition(key);
    WorstFrameList list{identity, key, qt_text(definition.label), 0, std::nullopt, {}};
    list.kind = WorstFrameList::Kind::segments;
    list.rules = rules;
    const std::optional<ScoreSamples> samples = score_samples(result.metric_results, key);
    for (const WeakSegment& segment : weak_segments(result, rules)) {
        const std::optional<WorstFrame> worst =
            samples ? segment_worst(*samples, definition.direction == MetricDirection::lower_is_better, segment)
                    : std::nullopt;
        // None of its own samples in it (a per-second metric's segment under
        // a second, or every one unscored): its first frame, with the score
        // there where it has one (the second holding it).
        const std::optional<double> there = worst || !samples ? std::nullopt : score_at(*samples, segment.first_frame);
        const std::optional<double> score = worst ? std::optional(worst->score) : there;
        list.stops.push_back({worst ? worst->frame : segment.first_frame,
                              score && !std::isnan(*score) ? qt_text(definition.format_value(*score)) : QString(),
                              segment.first_frame, segment.last_frame});
    }
    list.count = list.stops.size();
    return list;
}

SegmentRules segment_rules_for(const ComparisonResult& result, SegmentRules profile, const std::string& preferred) {
    if (const std::optional<WeakCondition> start =
            starting_condition_for(profile.conditions, metric_keys(result), preferred)) {
        profile.conditions = {*start};
    }
    return profile;
}

}  // namespace vml::app
