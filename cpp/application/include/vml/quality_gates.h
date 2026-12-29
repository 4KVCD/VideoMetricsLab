// Post-run quality gates backing CLI `--require` (metric threshold rules) and
// `--fail-on-segments` (weak-segment rejection).
#pragma once

#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "vml/results.h"
#include "vml/run_record.h"
#include "vml/weak_frames.h"

namespace vml {

// Single threshold rule: METRIC[.STATISTIC] OPERATOR VALUE (e.g., "vmaf>=95",
// "vmaf.worst_1_percent>=90", "butteraugli<=1.5").
struct GateRule {
    std::string metric;      // Metric key.
    std::string statistic;   // Entry from summary_statistics() (defaults to "score").
    std::string comparison;  // ">=", ">", "<=", or "<".
    double value = 0.0;

    bool met(double score) const;
    std::string text() const;  // Canonical string form (e.g., "vmaf.worst_1_percent>=90").
};

// Parses comma-separated `--require` rules, validating each statistic against
// summary_statistics() (CVVDP non-score stats use per-second scores). Throws
// std::invalid_argument on syntax or unknown-statistic errors.
std::vector<GateRule> read_gate_rules(const std::string& text);

// Outcome of a single quality-gate check on one video.
struct GateCheck {
    std::string rule;       // GateRule::text() or "no weak segments".
    std::string metric;     // Empty for the weak-segments check.
    std::string statistic;  // Empty for the weak-segments check.
    // Measured metric statistic or weak-segment count; unset if unavailable/N/A.
    std::optional<double> value;
    // Pass/fail result; unset if not applicable (e.g., HDR VMAF on SDR), which
    // does not fail the gate unless --require-evaluated was requested.
    std::optional<bool> passed;
    std::string why;  // Reason for missing-value failure or non-applicability.
    std::string display;  // CVVDP preset when this video has multiple displays.

    std::optional<SegmentCoverage> coverage;

    std::string label() const { return display.empty() ? rule : rule + " (" + display + ")"; }
};

// Inputs describing a completed or failed video for gate evaluation.
struct GateVideo {
    const ComparisonResult* result;  // Null if the video was not compared.
    const std::string& error;        // Video-level error if not compared.
    const std::vector<std::pair<std::string, std::string>>& failures;
    const std::vector<std::pair<std::string, MetricOutcome>>& not_applicable;
};

// Evaluates all `rules` against `summary` (keyed by metric via metric_summary),
// plus the weak-segments check when `segments` is non-null.
std::vector<GateCheck> gate_checks(const GateVideo& video, const std::map<std::string, nlohmann::ordered_json>& summary,
                                   const std::vector<GateRule>& rules, const SegmentEvaluation* segments,
                                   bool require_evaluated = false);

// Returns true if no check failed (not-applicable checks are ignored).
bool gate_passed(const std::vector<GateCheck>& checks);

// How much data the gate could check, independently of the exit policy.
std::string_view gate_evaluation(const std::vector<GateCheck>& checks);

// Serializes the overall policy result, coverage and individual verdicts.
nlohmann::ordered_json gate_json(const std::vector<GateCheck>& checks);

}  // namespace vml
