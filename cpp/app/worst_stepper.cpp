#include "worst_stepper.h"

#include <algorithm>
#include <limits>
#include <utility>

#include "metric_order.h"
#include "vml/results.h"

namespace vml::app {

namespace {

// Finds `stop` in `list` (matching [first, last] for segments, or frame for dips).
std::optional<std::size_t> place_of(const WorstFrameList& list, const WorstFrameList::Stop& stop) {
    const auto found = std::ranges::find_if(list.stops, [&](const WorstFrameList::Stop& each) {
        return list.kind == WorstFrameList::Kind::segments ? each.first == stop.first && each.last == stop.last
                                                           : each.frame == stop.frame;
    });
    return found == list.stops.end() ? std::nullopt
                                     : std::optional(static_cast<std::size_t>(found - list.stops.begin()));
}

}  // namespace

void WorstStepper::hand_over(WorstFrameList list, std::size_t index, Scores scores) {
    handed_stop_ = list.stops[std::min(index, list.stops.size() - 1)];
    follow_handed_ = !list.key.empty();
    segments_ = list.kind == WorstFrameList::Kind::segments;
    handed_from_ = scores;
    handed_ = std::move(list);
    list_.reset();  // force rebuild from `handed_` on next show()
}

void WorstStepper::forget() {
    handed_.reset();
    handed_stop_.reset();
    follow_handed_ = false;
    list_.reset();
}

bool WorstStepper::prefer(const std::string& key) {
    if (key.empty() || (key == metric_key_ && !follow_handed_)) {
        return false;
    }
    metric_key_ = key;
    follow_handed_ = false;
    return true;
}

bool WorstStepper::set_count(std::size_t count) {
    if (count == count_) {
        return false;
    }
    count_ = count;
    forget_list_made_here(WorstFrameList::Kind::worst);
    return true;
}

void WorstStepper::set_rules(SegmentRules rules) {
    rules_ = std::move(rules);
    forget_list_made_here(WorstFrameList::Kind::segments);
}

void WorstStepper::forget_list_made_here(WorstFrameList::Kind kind) {
    if (list_ && list_->kind == kind && !handed_for(list_->identity, kind)) {
        list_.reset();
    }
}

bool WorstStepper::handed_for(const std::string& identity, WorstFrameList::Kind kind) const {
    return handed_ && handed_->identity == identity && handed_->kind == kind;
}

std::string WorstStepper::metric(const std::string& identity, const Scores& scores) const {
    if (!scores) return {};
    const auto has = [&scores](const std::string& key) {
        return !key.empty() && find_metric(key) && score_samples(scores->metric_results, key);
    };
    if (follow_handed_ && handed_ && handed_->identity == identity && has(handed_->key)) {
        return handed_->key;
    }
    if (has(metric_key_)) return metric_key_;
    for (const MetricDefinition* metric : shown_metrics()) {
        if (score_samples(scores->metric_results, metric->key)) return std::string(metric->key);
    }
    return {};
}

bool WorstStepper::show(const std::string& identity, const Scores& scores, long long last) {
    if (handed_ && handed_->identity == identity && handed_from_.lock() != scores) {
        // Scores changed under the same identity; discard stale handed-over list
        // while keeping `list_` long enough to match the current segment below.
        handed_.reset();
        handed_stop_.reset();
        follow_handed_ = false;
    }
    const std::string key = metric(identity, scores);
    if (key.empty()) {
        list_.reset();
        return false;
    }
    const auto kind = segments_ ? WorstFrameList::Kind::segments : WorstFrameList::Kind::worst;
    const bool same_kind = list_ && list_->identity == identity && list_->kind == kind;
    const bool same_scores = same_kind && list_->key == key && made_from_.lock() == scores;
    if (same_scores && last == last_) {
        return false;
    }
    // Preserve current stop (or segment across metric switches) when rebuilding.
    std::optional<WorstFrameList::Stop> on;
    if ((same_scores || (same_kind && segments_)) && place_) {
        on = list_->stops[*place_];
    }
    list_ = find(identity, *scores, key, last);
    all_past_end_ =
        list_->stops.empty() && !find(identity, *scores, key, std::numeric_limits<int>::max()).stops.empty();
    // Restore handed-over cursor position if applicable.
    place_ = handed_for(identity, kind) && handed_->key == key ? place_of(*list_, *handed_stop_) : std::nullopt;
    if (!place_ && on) {
        place_ = place_of(*list_, *on);
    }
    made_from_ = scores;
    last_ = last;
    return true;
}

WorstFrameList WorstStepper::find(const std::string& identity, const ComparisonResult& scores, const std::string& key,
                                  long long last) const {
    const auto past_end = [last](const WorstFrameList::Stop& stop) { return stop.frame > last; };
    const bool handed = handed_for(identity, segments_ ? WorstFrameList::Kind::segments : WorstFrameList::Kind::worst);
    WorstFrameList list;
    if (handed && handed_->key == key && !std::ranges::all_of(handed_->stops, past_end)) {
        list = *handed_;
    } else if (segments_) {
        list = segment_list(identity, scores, handed ? handed_->rules : segment_rules_for(scores, rules_, key), key);
    } else {
        // Intersect [0, last] with any handed-over frame range.
        std::pair<int, int> range{0, static_cast<int>(std::max(0LL, last))};
        if (handed && handed_->range) {
            range = {std::max(range.first, handed_->range->first), std::min(range.second, handed_->range->second)};
        }
        list = worst_frame_list(identity, scores, key, handed ? handed_->count : count_, range);
    }
    std::erase_if(list.stops, past_end);
    return list;
}

std::optional<WorstFrameList::Stop> WorstStepper::step(int direction) {
    const long long next = place_ ? static_cast<long long>(*place_) + direction : (direction > 0 ? 0 : -1);
    if (!list_ || next < 0 || next >= static_cast<long long>(list_->stops.size())) {
        return std::nullopt;
    }
    place_ = static_cast<std::size_t>(next);
    const WorstFrameList::Stop stop = list_->stops[*place_];
    // Update handed_stop_ when stepping within the handed-over list's own stops.
    if (handed_for(list_->identity, list_->kind) && (segments_ || handed_->key == list_->key) &&
        place_of(*handed_, stop)) {
        handed_stop_ = stop;
    }
    return stop;
}

}  // namespace vml::app
