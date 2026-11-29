// Quality gates: the bars a test video's scores must reach (the command
// line's --require) and whether it may have weak segments
// (--fail-on-segments), checked after the run; a video below a bar fails.
#pragma once

#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "vml/results.h"
#include "vml/run_record.h"
#include "vml/weak_frames.h"

namespace vml {

// One bar: METRIC[.STATISTIC] OPERATOR VALUE ("vmaf>=95",
// "vmaf.worst_1_percent>=90", "butteraugli<=1.5").
struct GateRule {
    std::string metric;      // a metric's key
    std::string statistic;   // one of summary_statistics(): "score" unless given
    std::string comparison;  // ">=", ">", "<=" or "<"
    double value = 0.0;

    bool met(double score) const;
    std::string text() const;  // as written back: "vmaf.worst_1_percent>=90"
};

// The rules of a --require value, comma-separated, each naming one of
// summary_statistics() (which every metric's summary has; CVVDP's, but for
// its score, of its per-second scores). Throws std::invalid_argument saying
// what is wrong with one.
std::vector<GateRule> read_gate_rules(const std::string& text);

// How a video came out of one check.
struct GateCheck {
    std::string rule;       // GateRule::text, or "no weak segments"
    std::string metric;     // empty for the weak segments' check
    std::string statistic;  // empty for the weak segments' check
    // The video's figure: the statistic, or the number of weak segments;
    // none where there is none (the metric not scored, not applicable).
    std::optional<double> value;
    // Whether it holds; none where it does not apply (HDR VMAF of a video
    // that is not PQ, or in a resolution test), which does not fail the gate.
    std::optional<bool> passed;
    std::string why;  // for a check that failed with no value, or does not apply
};

// What the checks read of a test video, as its run left it.
struct GateVideo {
    const ComparisonResult* result;  // none where it was not compared
    const std::string& error;        // why it was not compared at all
    // The metrics that failed and why; those that do not apply, with why.
    const std::vector<std::pair<std::string, std::string>>& failures;
    const std::vector<std::pair<std::string, MetricOutcome>>& not_applicable;
};

// `video`'s checks: each rule against its summaries (`summary`: the metric's
// summary by key, metric_summary), then, with `segments` (fail on weak
// segments), that it has none by those rules.
std::vector<GateCheck> gate_checks(const GateVideo& video, const std::map<std::string, nlohmann::ordered_json>& summary,
                                   const std::vector<GateRule>& rules, const SegmentRules* segments);

// Whether checks pass: none failed (those that do not apply are left out).
bool gate_passed(const std::vector<GateCheck>& checks);

// A video's "gate" in the JSON: {"passed": ..., "checks": [...]}.
nlohmann::ordered_json gate_json(const std::vector<GateCheck>& checks);

}  // namespace vml
