// The worst frames Video Compare steps through with Previous / Next worst
// (issue #24): the Worst Frames tab's Worst frames list as handed over, or
// made in Video Compare itself for the metric chosen there.
#pragma once

#include <QString>

#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace vml {
struct ComparisonResult;
}

namespace vml::app {

// Whose frames they are (a graph line's identity, Video Compare's pair), the
// metric (its key, and its label as the lists show it), how they were found
// (the dips asked for, and the frames looked in: none for all), and each
// frame with its score as the list shows it. No stops: none to step through.
struct WorstFrameList {
    struct Stop {
        long long frame = 0;
        QString score;
    };
    std::string identity;
    std::string key;
    QString metric;
    std::size_t count = 0;
    std::optional<std::pair<int, int>> range;
    std::vector<Stop> stops;
};

// The metrics `result` has scores of that worst frames can be found by, in
// the order shown (shown_metrics): Worst Frames' and Video Compare's pills.
std::vector<std::string> metric_keys(const ComparisonResult& result);

// `result`'s worst frames by the metric `key`, as Worst Frames finds them:
// the worst frame of each of `count` dips inside `range`, worst first, each
// score written as its list writes it. No stops where `key` has no scores.
WorstFrameList worst_frame_list(const std::string& identity, const ComparisonResult& result, const std::string& key,
                                std::size_t count, std::optional<std::pair<int, int>> range);

}  // namespace vml::app
