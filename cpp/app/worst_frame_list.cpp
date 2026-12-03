#include "worst_frame_list.h"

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

}  // namespace vml::app
