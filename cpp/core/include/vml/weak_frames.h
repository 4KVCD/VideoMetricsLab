// Worst-frame dip detection, threshold-based weak-segment extraction, and
// JSON/CSV report serialization (frame numbers are 0-based video frame indices,
// preserved even for ranged runs).
#pragma once

#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "vml/metrics.h"
#include "vml/results.h"

namespace vml {

// Inclusive frame range [first, last].
struct FrameInterval {
    int first = 0;
    int last = 0;
};

// Non-owning view of one metric's scored timeline (per-frame or per-second for CVVDP).
struct ScoreSamples {
    std::span<const int> frame;
    std::span<const double> time;
    std::span<const float> values;
    bool per_second = false;
};

// Extracts ScoreSamples for `key` from `results`, or nullopt if absent.
std::optional<ScoreSamples> score_samples(const MetricResultSet& results, std::string_view key);

// Returns `samples`' score at `frame` (or the enclosing second for per-second metrics), or nullopt.
std::optional<double> score_at(const ScoreSamples& samples, int frame);

// Highest compared frame index in `result`.
int last_compared_frame(const ComparisonResult& result);

// Worst sample within a single quality dip.
struct WorstFrame {
    int frame = 0;
    double time = 0.0;
    double score = 0.0;
};

// Finds up to `count` worst dips, sorted worst-first according to `direction`.
// Samples within max(1 s, sample step) of an already-selected dip are merged so
// multi-frame flashes report once. Restricts to `ranges` if non-empty; skips NaN.
std::vector<WorstFrame> worst_frames(const ScoreSamples& samples, MetricDirection direction, std::size_t count,
                                     std::span<const FrameInterval> ranges = {});

// Single threshold predicate (e.g. "vmaf<90" or "butteraugli>2.5").
struct WeakCondition {
    std::string key;
    char comparison = '<';
    double threshold = 0.0;

    bool is_weak(double score) const;
    std::string text() const;  // e.g. "vmaf<90"
};

// Parses "<key><op><number>" without validating `key` against the registry; returns nullopt if malformed.
std::optional<WeakCondition> parse_weak_condition(std::string_view text);

// Default weak condition for `metric`: below its first weak score band (or
// Butteraugli > 2, CVVDP < 9 JOD).
WeakCondition default_weak_condition(const MetricDefinition& metric);

// Picks the default metric for starting_condition_for(): `preferred` if present
// in `keys`, else the first known metric in `keys`, or nullptr.
const MetricDefinition* starting_metric(const std::vector<std::string>& keys, std::string_view preferred);

// Returns a fallback default_weak_condition() when none of `conditions` applies
// to any metric in `keys`, or nullopt if at least one condition applies (or no metric is known).
std::optional<WeakCondition> starting_condition_for(const std::vector<WeakCondition>& conditions,
                                                    const std::vector<std::string>& keys, std::string_view preferred);

// Rule set for weak-segment detection (all trailing fields defaulted for aggregate init).
struct SegmentRules {
    std::vector<WeakCondition> conditions;
    bool all = false;                     // true = AND all conditions; false = OR any condition
    int min_frames = 1;                   // discard segments shorter than this after merging
    int merge_frames = 0;                 // bridge gaps up to this many frames
    std::vector<FrameInterval> ranges{};  // optional frame filter (empty = all)
};

// Per-metric summary statistics within a weak segment.
struct SegmentMetric {
    std::string key;
    std::optional<double> min;
    std::optional<double> max;
    std::optional<double> mean;
};

struct WeakSegment {
    int first_frame = 0;
    int last_frame = 0;
    double start_time = 0.0;  // start timestamp of first_frame
    double end_time = 0.0;    // end timestamp of last_frame
    std::vector<SegmentMetric> metrics;  // in condition order
    // Per-condition count of frames inside this segment where that condition held.
    std::vector<long long> condition_frames;

    int frames() const { return last_frame - first_frame + 1; }
};

// Per-condition frame counts: total frames matching the condition (`holds`) vs
// frames surviving into final merged/filtered segments (`in_segments`).
struct ConditionCount {
    long long holds = 0;
    long long in_segments = 0;
};

// Count the union (any) or intersection (all) of non-NaN observations on
// conditions with data. CVVDP covers its second. A weak bridge is not a sample.
struct SegmentCoverage {
    std::size_t conditions_evaluated = 0;
    long long frames_evaluated = 0;
    std::vector<WeakCondition> left_out;
};

struct SegmentEvaluation {
    SegmentRules used;
    SegmentCoverage coverage;
    std::vector<WeakSegment> segments;
    std::vector<ConditionCount> counts;
};

SegmentEvaluation evaluate_segments(const ComparisonResult& result, const SegmentRules& rules);
void add_segment_coverage(nlohmann::ordered_json& entry, const SegmentCoverage& coverage);

// Parses persisted Settings weak-segment fields, dropping invalid/unknown
// conditions and clamping `min_frames >= 1`, `merge_frames >= 0`.
SegmentRules saved_segment_rules(const std::vector<std::string>& conditions, bool all, int min_frames,
                                 int merge_frames);
// Selects which extreme (lowest vs highest) to show alongside a segment's mean:
// highest if all conditions on `metric` use '>', lowest if all use '<', else the metric's worst end.
enum class SegmentEnd { lowest, highest };
SegmentEnd segment_end(const SegmentRules& rules, const MetricDefinition& metric);
std::optional<double> segment_end_value(const SegmentMetric& metric, SegmentEnd end);
// True if `end` matches `metric`'s worse direction.
bool is_worst_end(SegmentEnd end, const MetricDefinition& metric);

// Formats `conditions` as strings for persistence in Settings.
std::vector<std::string> condition_texts(const std::vector<WeakCondition>& conditions);

// Finds weak segments in `results` matching `rules` (ignoring conditions for
// metrics without observations in the selection). Subsampled runs bridge between
// adjacent weak samples in one selected interval. Merges never cross exclusions.
// Per-second metrics (CVVDP) cover their full second up to `last_frame`.
std::vector<WeakSegment> weak_segments(const MetricResultSet& results, const SegmentRules& rules, double fps,
                                       int last_frame);
std::vector<WeakSegment> weak_segments(const ComparisonResult& result, const SegmentRules& rules);

// Returns the worst non-NaN sample of `samples` inside `segment`, or nullopt if none.
std::optional<WorstFrame> segment_worst(const ScoreSamples& samples, bool highest_is_worst,
                                        const WeakSegment& segment);

// Filters `rules` to conditions whose metrics are present in `results`,
// optionally recording omitted conditions in `left_out`.
SegmentRules scored_rules(const MetricResultSet& results, const SegmentRules& rules,
                          std::vector<WeakCondition>* left_out = nullptr);
// Computes per-condition ConditionCounts matching `segments` (unscored metrics count 0).
std::vector<ConditionCount> condition_counts(const MetricResultSet& results, const SegmentRules& rules,
                                             int last_frame, const std::vector<WeakSegment>& segments);
std::vector<ConditionCount> condition_counts(const ComparisonResult& result, const SegmentRules& rules,
                                             const std::vector<WeakSegment>& segments);

// Serializes weak segments, applied rules, per-segment `weak_by` / `condition_frames`,
// and optional `left_out` conditions to JSON.
nlohmann::ordered_json segments_json(const std::vector<WeakSegment>& segments, const SegmentRules& rules,
                                     const std::vector<WeakCondition>& left_out = {});

// Serializes weak-segment summary totals (segment_count, weak_frames, weak_seconds,
// weak_percent, and per-condition counts) to JSON.
nlohmann::ordered_json segments_summary_json(const ComparisonResult& result, const SegmentRules& rules,
                                             const std::vector<WeakSegment>& segments);
// Combines segments_json() and segments_summary_json() for one video.
nlohmann::ordered_json video_segments_json(const ComparisonResult& result, const std::vector<WeakSegment>& segments,
                                           const SegmentRules& rules,
                                           const std::vector<WeakCondition>& left_out = {});
// Wraps video_segments_json() with document_head() ("segments-1") for standalone files.
nlohmann::ordered_json segments_file_json(const ComparisonResult& result, const std::vector<WeakSegment>& segments,
                                          const SegmentRules& rules,
                                          const std::vector<WeakCondition>& left_out = {});

// Reuse a finalized evaluation, including its condition counts, without rebuilding masks.
nlohmann::ordered_json evaluated_segments_json(const ComparisonResult& result, const SegmentEvaluation& evaluation,
                                               bool include_rows);

// Builds the filename suffix before ".json"/".csv" from unique condition metrics
// (e.g. "vmaf+ssimulacra2.segments").
std::string segments_file_suffix(const SegmentRules& rules);

// Per-video weak-segments export payload (only requested formats populated).
struct VideoSegmentsFile {
    std::string suffix;  // e.g. "vmaf.segments"
    std::string json;    // serialized segments_file_json() with trailing newline
    std::string csv;     // serialized segments_csv()
};
VideoSegmentsFile video_segments_file(const ComparisonResult& result, const SegmentRules& rules, bool json, bool csv,
                                      const SegmentEvaluation* evaluation = nullptr);

// Serializes weak segments as CSV (first_frame, last_frame, start_time, end_time,
// frames, and <metric>_min/_max/_mean columns).
std::string segments_csv(const std::vector<WeakSegment>& segments, const SegmentRules& rules);

// Serializes worst-frame dips for `key` to JSON ("worst-frames-1"), including
// scores of all scored metrics at each frame in registry order.
nlohmann::ordered_json worst_frames_json(const MetricResultSet& results, const std::string& key,
                                         const std::vector<WorstFrame>& worst, std::size_t dips,
                                         const std::vector<FrameInterval>& ranges);

// Serializes worst-frame dips as CSV (rank, frame, time, and all scored metrics).
std::string worst_frames_csv(const MetricResultSet& results, const std::vector<WorstFrame>& worst);

// Requested formats of a worst-frames or weak-segments report.
struct WeakFrameReports {
    nlohmann::ordered_json json;
    std::string csv;
};
// Computes worst-frame reports for all scored metrics in one pass (populating
// only the requested formats).
WeakFrameReports worst_frames_reports(const MetricResultSet& results, std::size_t dips, bool json, bool csv);

// Filename suffix for a single metric's worst-frames export (e.g. "vmaf.worst").
std::string worst_frames_file_suffix(const std::string& key);

// Input entry for multi-video weak-segment reports.
struct SegmentsReportVideo {
    std::string name;
    std::string path;
    std::string reference;
    const ComparisonResult* result = nullptr;
    const SegmentEvaluation* evaluation = nullptr;  // Optional full-range evaluation of the report's rules.
};

// Find segments once per video for JSON ("segments-report-1") and/or CSV.
WeakFrameReports weak_segment_reports(const std::vector<SegmentsReportVideo>& videos, SegmentRules rules,
                                      bool json, bool csv);

}  // namespace vml
