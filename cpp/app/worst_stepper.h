// What Video Compare's Previous / Next worst step through (issue #24): a
// metric's worst frames, or the weak segments, of the pair shown, and where
// in them it is. No widget here: the panel shows the list and goes to its
// stops (frame_compare_inspect.cpp).
#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <string>

#include "worst_frame_list.h"

namespace vml::app {

class WorstStepper {
public:
    using Scores = std::shared_ptr<const ComparisonResult>;

    // Worst Frames' list, at its `index`th stop, found in `scores`. Its
    // metric is the one shown for its pair until one is chosen (prefer): the
    // one preferred elsewhere stays as it was. It has stops.
    void hand_over(WorstFrameList list, std::size_t index, Scores scores);
    // The list handed over is stepped through no more.
    void forget();

    // The metric preferred, chosen here or on another tab; whether it was another.
    bool prefer(const std::string& key);
    // How many worst frames a list made here has; whether it was another number.
    bool set_count(std::size_t count);
    std::size_t count() const { return count_; }
    // The rules of the weak segments of a list made here: the profile's in use.
    void set_rules(SegmentRules rules);
    // Weak segments, not worst frames.
    void set_segments(bool segments) { segments_ = segments; }
    bool segments() const { return segments_; }

    // The metric a pair is stepped by: the one handed over or preferred where
    // it has it, else its first; empty where it has none.
    std::string metric(const std::string& identity, const Scores& scores) const;

    // The pair shown, the tab's frames ending at `last`: its list (find).
    // Made again only where one of these changed, as it is asked at
    // each frame shown, and on the same stop where that is still in it;
    // whether it was made again. None where the pair has no scores.
    bool show(const std::string& identity, const Scores& scores, long long last);
    const std::optional<WorstFrameList>& list() const { return list_; }
    // Whether the list has no stops, and would have some but for `last`.
    bool all_past_end() const { return all_past_end_; }
    // Where in it; none: not yet on a stop.
    const std::optional<std::size_t>& place() const { return place_; }
    // The next stop (1) or the one before (-1), which is the place from now
    // on; nothing at the ends. Not yet on one, Next goes to the first. By
    // value: going there shows the pair again, which can make another list.
    std::optional<WorstFrameList::Stop> step(int direction);

private:
    // Whether the list handed over is `identity`'s, of `kind`.
    bool handed_for(const std::string& identity, WorstFrameList::Kind kind) const;
    void forget_list_made_here(WorstFrameList::Kind kind);
    // The pair's list by `key`, without the stops past `last`: the one handed
    // over where that is its pair, metric and kind's and has a stop left,
    // else one made here: worst first (in the range the list handed over for
    // the pair was found in), or the segments in time order.
    WorstFrameList find(const std::string& identity, const ComparisonResult& scores, const std::string& key,
                        long long last) const;

    std::optional<WorstFrameList> list_;
    std::optional<std::size_t> place_;
    long long last_ = 0;  // list_'s stops are up to this frame
    bool all_past_end_ = false;
    // The list handed over, and where it was left: stepped through again when
    // its pair and metric are shown again. The place is the stop itself (its
    // frame; a segment's first and last), not its index, which the stops left
    // out of list_ would shift.
    std::optional<WorstFrameList> handed_;
    std::optional<WorstFrameList::Stop> handed_stop_;
    bool follow_handed_ = false;  // its metric is shown for its pair
    // The scores list_ and handed_ were found in: either is made again, or
    // dropped, where the pair's scores change under the same identity. Weak,
    // not raw: new scores can be allocated where freed ones were, and an
    // address alone would then take them for the old.
    std::weak_ptr<const ComparisonResult> made_from_;
    std::weak_ptr<const ComparisonResult> handed_from_;
    std::string metric_key_;
    std::size_t count_ = 10;
    bool segments_ = false;
    SegmentRules rules_;
};

}  // namespace vml::app
