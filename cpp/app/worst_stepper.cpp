#include "worst_stepper.h"

#include <algorithm>
#include <limits>
#include <utility>
#include <vector>

#include "vml/results.h"

namespace vml::app {

namespace {

// Where `stop` is in `list`: a segment by its frames, a worst frame by its frame.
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
    list_.reset();  // made again from the one handed over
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
    const std::vector<std::string> keys = scores ? metric_keys(*scores) : std::vector<std::string>();
    const auto has = [&keys](const std::string& key) { return std::ranges::find(keys, key) != keys.end(); };
    if (follow_handed_ && handed_ && handed_->identity == identity && has(handed_->key)) {
        return handed_->key;
    }
    return has(metric_key_) ? metric_key_ : keys.empty() ? std::string() : keys.front();
}

bool WorstStepper::show(const std::string& identity, const Scores& scores, long long last) {
    if (handed_ && handed_->identity == identity && handed_from_.lock() != scores) {
        // New scores for the pair (a run's next piece, saved scores read):
        // the list handed over was found in the old ones. list_ stays, for
        // the segment it is on.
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
    // Where it is stays: the stop itself, or, by another metric or in new
    // scores, the same segment.
    std::optional<WorstFrameList::Stop> on;
    if ((same_scores || (same_kind && segments_)) && place_) {
        on = list_->stops[*place_];
    }
    list_ = find(identity, *scores, key, last);
    all_past_end_ =
        list_->stops.empty() && !find(identity, *scores, key, std::numeric_limits<int>::max()).stops.empty();
    // The list handed over goes on where it was left.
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
        // Only the frames the tab offers, within the range handed over.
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
    // Where the list handed over was left: its segments' place whatever the
    // metric (the same segments), its worst frames' for its own metric; not
    // by a stop of the list made in its place where all of its are past the end.
    if (handed_for(list_->identity, list_->kind) && (segments_ || handed_->key == list_->key) &&
        place_of(*handed_, stop)) {
        handed_stop_ = stop;
    }
    return stop;
}

}  // namespace vml::app
