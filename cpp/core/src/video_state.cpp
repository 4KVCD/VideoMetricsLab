#include "vml/video_state.h"

#include <algorithm>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "job_parts.h"

namespace vml {

std::vector<std::string> PassState::left() const {
    std::vector<std::string> keys;
    for (const MetricState& metric : metrics) {
        if (metric.phase == MetricPhase::to_do || metric.phase == MetricPhase::running) {
            keys.push_back(metric.key);
        }
    }
    return keys;
}

std::vector<std::string> asked_keys(const VideoState& state, const PassState& pass) {
    std::vector<std::string> keys;
    for (const MetricState& metric : pass.metrics) {
        keys.push_back(metric.key);
    }
    return job_parts::as_asked(keys, state.asked);
}

namespace {

bool has(const std::vector<std::string>& keys, const std::string& key) {
    return std::find(keys.begin(), keys.end(), key) != keys.end();
}

std::string broken_by_metrics(const PassState& pass) {
    const bool runs = pass.phase != PassPhase::queued && pass.phase != PassPhase::ended;
    if (pass.metrics.empty()) {
        return "has no metric";
    }
    for (const MetricState& metric : pass.metrics) {
        if (metric.phase == (runs ? MetricPhase::to_do : MetricPhase::running)) {
            return runs ? "runs, and " + metric.key + " does not" : "does not run, and " + metric.key + " does";
        }
        if (!metric.failure.empty() && metric.phase != MetricPhase::failed) {
            return "says why " + metric.key + " failed, which it did not";
        }
    }
    if (runs && pass.left().empty()) {
        return "runs with nothing left to do";
    }
    return {};
}

std::string broken_by_reason(const PassState& pass) {
    if ((pass.restart == Restart::none) != pass.restarting.empty()) {
        return "has a reason to start over for no metric, or metrics without a reason";
    }
    if (pass.restart != Restart::none && (pass.frames > 0 || pass.phase == PassPhase::ended)) {
        return "still says why it starts over";
    }
    const std::vector<std::string> left = pass.left();
    for (const std::string& key : pass.restarting) {
        if (!has(left, key)) {
            return "says why " + key + " starts over, which it does not have to do";
        }
    }
    for (const MetricState& metric : pass.metrics) {
        if (has(pass.to_cpu, metric.key) && (!has(pass.restarting, metric.key) || metric.place != Device::cpu)) {
            return "says that " + metric.key + " goes on on the CPU, where it is not";
        }
    }
    return {};
}

std::string broken_by_count(const PassState& pass) {
    const bool counts = pass.phase == PassPhase::playing || pass.phase == PassPhase::finishing;
    if (pass.phase != PassPhase::ended && counts != (pass.frames > 0)) {
        return "plays without a frame, or has frames and does not play";
    }
    if (pass.phase == PassPhase::finishing && pass.length != pass.frames) {
        return "has its last frame, which is not its length";
    }
    if (pass.check && pass.phase != PassPhase::black_bars) {
        return "says how far a check for black bars is that it does not make";
    }
    if (pass.wait.has_value() != (pass.phase == PassPhase::queued)) {
        return "waits without being queued, or is queued without a wait";
    }
    return {};
}

std::string broken_by_waits(const VideoState& state) {
    for (const PassState& pass : state.passes) {
        for (const int id : pass.wait ? pass.wait->passes : std::vector<int>()) {
            const auto other = std::find_if(state.passes.begin(), state.passes.end(),
                                            [id](const PassState& found) { return found.id == id; });
            if (id == pass.id || other == state.passes.end() || other->phase == PassPhase::ended) {
                return "pass " + std::to_string(pass.id) + " waits for pass " + std::to_string(id) +
                       ", which holds nothing up";
            }
        }
    }
    return {};
}

}  // namespace

std::string broken_rule(const VideoState& state) {
    std::set<int> ids;
    std::set<std::string> keys;
    for (const PassState& pass : state.passes) {
        for (const std::string& broken : {broken_by_metrics(pass), broken_by_reason(pass), broken_by_count(pass)}) {
            if (!broken.empty()) {
                return "pass " + std::to_string(pass.id) + " " + broken;
            }
        }
        if (!ids.insert(pass.id).second) {
            return "two passes are pass " + std::to_string(pass.id);
        }
        for (const MetricState& metric : pass.metrics) {
            if (!keys.insert(metric.key).second) {
                return metric.key + " stands in two passes";
            }
        }
        if (state.end != VideoEnd::none && (pass.phase != PassPhase::ended || !pass.left().empty())) {
            return "the video has ended, and pass " + std::to_string(pass.id) + " has not";
        }
    }
    return broken_by_waits(state);
}

}  // namespace vml
