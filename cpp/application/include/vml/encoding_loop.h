// What an encoding loop asks of its scores: the rate, or a setting such as
// CRF, at which a sequence's encodes reach a score, read from the curve
// bdrate integrates (the command line's target), and how a new run's scores
// and weak segments differ from an old one's (its diff).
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

// The JSON formats of target and diff.
inline constexpr const char* target_format = "target-1";
inline constexpr const char* diff_format = "diff-1";

// Where a sequence's encodes reach a score: of `metric`'s `stat` (a metric
// summary's statistic, summary_statistics), `value`, by the rate ("kbps")
// or a column of the CSV files' (in lower case: "crf"), of one `sequence`
// or all; `scores` the files read, as the JSON names them.
struct TargetQuestion {
    std::vector<std::string> scores;  // files, or patterns: CSV, results JSON or run files
    std::string metric;               // a key
    double value = 0;                 // the score to reach
    std::string by = "kbps";
    std::string stat = "score";
    std::optional<std::string> sequence;
};

// The answers for `table`'s encodes (each file's, as one table): the JSON
// (docs/schemas/target.schema.json), the table, and the warnings of encodes
// left out (without the score, or a number in the `by` column).
struct TargetAnswers {
    nlohmann::ordered_json document;
    std::string text;
    std::vector<std::string> warnings;
    std::size_t sequences = 0;  // those answered or not
    bool all_answered = true;
};
TargetAnswers target_answers(const TargetQuestion& question, const RateTable& table);

// How two runs' weak segments match, by their frames: each group of old and
// new segments that overlap, chained (an old one overlapping two new ones
// joins them), as indexes into the two lists; the old ones nothing new
// overlaps (fixed) and the new ones nothing old overlaps (appeared).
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

// The metrics `result` has scores of, by key, in the app's order.
std::vector<std::string> result_metrics(const ComparisonResult& result);

// Whether two runs compared the same reference (by its path, as names
// compare on this OS): else diff warns that their frames are matched by
// number alone.
bool same_reference(const ComparisonResult& old_result, const ComparisonResult& new_result);

// diff's JSON (docs/schemas/diff.schema.json) of `old_result` against
// `new_result`: their videos, each statistic of each metric both have (old,
// new and the change), the metrics only one has, and with `rules` holding
// conditions, both runs' weak segments and how they match.
nlohmann::ordered_json diff_json(const ComparisonResult& old_result, const std::string& old_item,
                                 const ComparisonResult& new_result, const std::string& new_item,
                                 const SegmentRules& rules);

}  // namespace vml
