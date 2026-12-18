// Encoding-loop helpers backing CLI `target` (PCHIP rate/setting interpolation
// to reach a target score) and `diff` (score and weak-segment deltas between
// two runs).
#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "vml/bd_rate_report.h"
#include "vml/results.h"
#include "vml/weak_frames.h"

namespace vml {

inline constexpr const char* target_format = "target-1";
inline constexpr const char* diff_format = "diff-1";

// Query parameters for CLI `target`: solve for `by` ("kbps" or a lowercase CSV
// column such as "crf") where `metric`'s `stat` reaches `value`.
struct TargetQuestion {
    std::vector<std::string> scores;  // Input paths/globs (CSV, results JSON, or run files).
    std::string metric;               // Metric key.
    double value = 0;                 // Target score.
    std::string by = "kbps";
    std::string stat = "score";
    std::optional<std::string> sequence;
};

// Formatted `target` results: JSON document (docs/schemas/target.schema.json),
// text table, and warnings for skipped encodes.
struct TargetAnswers {
    nlohmann::ordered_json document;
    std::string text;
    std::vector<std::string> warnings;
    std::size_t sequences = 0;  // Total sequences evaluated (answered or not).
    bool all_answered = true;
};
TargetAnswers target_answers(const TargetQuestion& question, const RateTable& table);

// Frame-overlap matching between two runs' weak segments:
// - `fixed`: old segment indices with no overlapping new segment.
// - `remaining`: connected components of overlapping old/new segment indices.
// - `appeared`: new segment indices with no overlapping old segment.
struct SegmentMatch {
    struct Remaining {
        std::vector<std::size_t> old_segments;
        std::vector<std::size_t> new_segments;
    };
    std::vector<std::size_t> fixed;
    std::vector<Remaining> remaining;
    std::vector<std::size_t> appeared;
};
SegmentMatch match_segments(const std::vector<WeakSegment>& old_segments, const std::vector<WeakSegment>& new_segments);

// Returns scored metric keys in `result`, ordered by the metric registry.
std::vector<std::string> result_metrics(const ComparisonResult& result);

// Returns true if both runs share the same reference path (using OS path rules).
// When false, `diff` warns that frames are matched by index alone.
bool same_reference(const ComparisonResult& old_result, const ComparisonResult& new_result);

// Builds the `diff-1` JSON document (docs/schemas/diff.schema.json) comparing
// `old_result` and `new_result`, including weak-segment deltas if `rules` has
// conditions.
nlohmann::ordered_json diff_json(const ComparisonResult& old_result, const std::string& old_item,
                                 const ComparisonResult& new_result, const std::string& new_item,
                                 const SegmentRules& rules);

}  // namespace vml
