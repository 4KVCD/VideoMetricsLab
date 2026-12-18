// State machine for Video Compare's Previous / Next worst navigation (#24).
// Tracks the active worst-frames or weak-segments list and cursor position
// without owning any UI widgets (driven by frame_compare_inspect.cpp).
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

    // Adopts a list handed over from Worst Frames starting at `index`.
    // Temporarily prioritizes the handed list's metric until prefer() is called.
    void hand_over(WorstFrameList list, std::size_t index, Scores scores);
    // Clears any handed-over and computed lists.
    void forget();

    // Sets the preferred metric key; returns true if the active preference changed.
    bool prefer(const std::string& key);
    // Sets the dip count for locally computed worst-frame lists; returns true if changed.
    bool set_count(std::size_t count);
    std::size_t count() const { return count_; }
    // Sets the weak-segment rules for locally computed segment lists.
    void set_rules(SegmentRules rules);
    // Switches between weak segments (`true`) and worst-frame dips (`false`).
    void set_segments(bool segments) { segments_ = segments; }
    bool segments() const { return segments_; }

    // Resolves the metric key to step by for `(identity, scores)`: handed metric,
    // else preferred metric, else first scored metric (empty if none).
    std::string metric(const std::string& identity, const Scores& scores) const;

    // Ensures `list_` matches `(identity, scores, last)`, recomputing only on
    // changes and preserving the current stop when still present. Returns true if rebuilt.
    bool show(const std::string& identity, const Scores& scores, long long last);
    const std::optional<WorstFrameList>& list() const { return list_; }
    // True when `list_` is empty solely because all stops lie past `last`.
    bool all_past_end() const { return all_past_end_; }
    // Current stop index in `list_`, or nullopt if not yet positioned on a stop.
    const std::optional<std::size_t>& place() const { return place_; }
    // Advances by `direction` (+1 or -1) and returns the new stop by value
    // (safe if the caller triggers show() and rebuilds `list_`).
    std::optional<WorstFrameList::Stop> step(int direction);

private:
    bool handed_for(const std::string& identity, WorstFrameList::Kind kind) const;
    void forget_list_made_here(WorstFrameList::Kind kind);
    // Reuses `handed_` if it matches `(identity, key, kind)` with stops <= `last`;
    // otherwise computes a fresh list clipped to `[0, last]`.
    WorstFrameList find(const std::string& identity, const ComparisonResult& scores, const std::string& key,
                        long long last) const;

    std::optional<WorstFrameList> list_;
    std::optional<std::size_t> place_;
    long long last_ = 0;  // upper frame bound applied to `list_`
    bool all_past_end_ = false;
    // Handed-over list and its remembered stop (stored by value rather than
    // index so clipped stops do not shift the cursor).
    std::optional<WorstFrameList> handed_;
    std::optional<WorstFrameList::Stop> handed_stop_;
    bool follow_handed_ = false;  // prioritize `handed_->key` for its video
    // Weak pointers to detect when a video's ComparisonResult is replaced under
    // the same identity without risking address-reuse false matches.
    std::weak_ptr<const ComparisonResult> made_from_;
    std::weak_ptr<const ComparisonResult> handed_from_;
    std::string metric_key_;
    std::size_t count_ = 10;
    bool segments_ = false;
    SegmentRules rules_;
};

}  // namespace vml::app
