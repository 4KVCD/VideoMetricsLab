// The frames Video Compare steps through with Previous / Next worst (issue
// #24): the worst frames of a metric's dips, or the weak segments, each by
// its worst frame. The Worst Frames tab's list as handed over, or made in
// Video Compare itself for the metric chosen there.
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

// Whose frames they are (a graph line's identity, Video Compare's pair), the
// metric (its key, and its label as the lists show it), how they were found
// (the dips asked for, and the frames looked in: none for all), and each
// frame with its score as the list shows it. No stops: none to step through.
// Weak segments' (kind segments): each segment's worst frame by the metric,
// with the segment's first and last frames, in time order, found by `rules`.
struct WorstFrameList {
    enum class Kind { worst, segments };
    struct Stop {
        long long frame = 0;
        QString score;
        long long first = 0;  // a segment's
        long long last = 0;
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

// The metrics `result` has scores of that worst frames can be found by, in
// the order shown (shown_metrics): Worst Frames' and Video Compare's pills.
std::vector<std::string> metric_keys(const ComparisonResult& result);

// `result`'s worst frames by the metric `key`, as Worst Frames finds them:
// the worst frame of each of `count` dips inside `range`, worst first, each
// score written as its list writes it. No stops where `key` has no scores.
WorstFrameList worst_frame_list(const std::string& identity, const ComparisonResult& result, const std::string& key,
                                std::size_t count, std::optional<std::pair<int, int>> range);

// `result`'s weak segments by `rules`, in time order, each stopped at by its
// worst frame by the metric `key` (its first frame, with no score, where `key`
// has none in it).
WorstFrameList segment_list(const std::string& identity, const ComparisonResult& result, const SegmentRules& rules,
                            const std::string& key);

// The rules weak segments are found by on `result` from a profile's: its own,
// or, where none of its conditions is on a metric `result` has, the starting
// condition on `preferred` (or its first metric), as the Worst Frames tab
// starts.
SegmentRules segment_rules_for(const ComparisonResult& result, SegmentRules profile, const std::string& preferred);

}  // namespace vml::app
