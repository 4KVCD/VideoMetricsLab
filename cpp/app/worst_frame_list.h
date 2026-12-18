// Ordered list of worst-frame or weak-segment stops that Video Compare steps
// through with Previous / Next worst (#24), either handed over from Worst
// Frames or computed locally for the active metric.
#pragma once

#include <QString>

#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "vml/weak_frames.h"

namespace vml {
struct ComparisonResult;
}

namespace vml::app {

// Snapshot of worst-frame dips (worst first) or weak segments (time order)
// for a single video (`identity`) and metric (`key`).
struct WorstFrameList {
    enum class Kind { worst, segments };
    struct Stop {
        long long frame = 0;
        QString score;
        long long first = 0;  // segment start frame (Kind::segments)
        long long last = 0;   // segment end frame (Kind::segments)
    };
    std::string identity;
    std::string key;
    QString metric;
    std::size_t count = 0;
    std::optional<std::pair<int, int>> range;
    std::vector<Stop> stops;
    Kind kind = Kind::worst;
    SegmentRules rules{};
};

// Returns scored metric keys in `result` in the app's display order (shown_metrics).
std::vector<std::string> metric_keys(const ComparisonResult& result);

// Finds up to `count` worst-frame dips for metric `key` inside optional `range`,
// ordered worst first with formatted score strings.
WorstFrameList worst_frame_list(const std::string& identity, const ComparisonResult& result, const std::string& key,
                                std::size_t count, std::optional<std::pair<int, int>> range);

// Finds weak segments by `rules` in chronological order, stopping at each
// segment's worst frame for metric `key` (or its first frame if `key` has no
// samples in the segment).
WorstFrameList segment_list(const std::string& identity, const ComparisonResult& result, const SegmentRules& rules,
                            const std::string& key);

// Adapts `profile` rules for `result`: if none of its conditions match a metric
// present in `result`, substitutes a starting condition on `preferred` (or the
// first available metric).
SegmentRules segment_rules_for(const ComparisonResult& result, SegmentRules profile, const std::string& preferred);

}  // namespace vml::app
