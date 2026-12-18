// Pure data/math layer for Metric Graphs: per-run statistics, per-curve point
// lookups (by frame or time), difference curves, and hover snapping.
#pragma once

#include <QString>

#include <cstddef>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "vml/metrics.h"
#include "vml/results.h"
#include "vml/stats.h"

namespace vml::app {

// One run's curve on a metric page: summary statistics and point arrays
// (backed by either the ComparisonResult or a buffer kept alive by `owner`).
struct MetricCurve {
    ScoreStats stats;
    std::span<const float> values;
    std::span<const int> frames;
    std::span<const double> times;
    std::shared_ptr<const void> owner;
    QString label;
    std::string identity;  // Run identity (GraphPanel::Run::identity).
    bool visible = true;
    // Start timestamp of each second for per-second metrics (CVVDP), whose
    // plotted `times` are midpoints; empty for per-frame metrics.
    std::vector<double> starts;
    // Companion metrics from the same run (in display order) shown in the hover
    // readout after "|". Looked up by index when `same_frames` is true, by
    // binary search on `frames` when subsampled, or by containing second when
    // `by_second` is true (`frames` holds each second's first frame and
    // `seconds_end` is the exclusive end frame of the last second).
    struct Other {
        const MetricDefinition* metric = nullptr;
        std::span<const int> frames;
        std::span<const float> values;
        bool same_frames = false;
        bool by_second = false;
        int seconds_end = std::numeric_limits<int>::max();
    };
    std::vector<Other> others;
};

// ------------------------------------------------------------------ Run statistics

// Counts +inf frames (identical to reference) per metric, omitting metrics with zero.
std::map<std::string, long long> identical_frame_counts(const ComparisonResult& result);

// Whole-run aggregate score per metric (using each metric's aggregation rule,
// or the whole-video score for sequence metrics like CVVDP).
std::map<std::string, std::optional<double>> metric_means(const ComparisonResult& result);

// Aggregate score for frames within `range` [first, last]. Returns nullopt for
// sequence metrics (CVVDP) or when no frame in range is scored.
std::optional<double> range_mean(const ComparisonResult& result, const MetricDefinition& metric,
                                 std::pair<int, int> range);

// Returns {identical_count, total_scored} for `key` within `range` [first, last].
std::pair<long long, long long> identical_in_range(const ComparisonResult& result, const std::string& key,
                                                   std::pair<int, int> range);

// Returns {identical_count, total_scored} for the whole run using precomputed `identical`.
std::pair<long long, long long> identical_in_run(const ComparisonResult& result, const std::string& key,
                                                 const std::map<std::string, long long>& identical);

ScoreStats stats_of(std::span<const float> values, const MetricDefinition& metric);

// Median of `values` (matching NumPy's median).
double median(std::vector<double> values);

bool worst_is_high(const MetricDefinition& metric);

// ------------------------------------------------------------------ Curve queries

// Returns the index of `frame` on a per-frame curve, or nullopt if absent.
std::optional<std::size_t> index_of_frame(const MetricCurve& curve, int frame);

// Average time step between consecutive points in `times` (1.0 if < 2 points).
double step_of(std::span<const double> times);

// Index of the second containing timestamp `x` on a per-second curve (0 if before start).
std::size_t second_at(const MetricCurve& curve, double x);

// Start time of point `index`: frame timestamp, or second start for per-second curves.
double start_time(const MetricCurve& curve, std::size_t index);

// Subspan of `curve.values` covering frames in `range` [first, last].
std::span<const float> scores_in_range(const MetricCurve& curve, std::pair<int, int> range);

// Exclusive end frame after the last second of a per-second metric (CVVDP).
// Reads saved `range_frames[1]` or `cvvdp_frames_reached` if present; otherwise
// estimates from the longest second interval (or INT_MAX for single-second runs).
int seconds_end(const SequenceMetricResult& seconds);

// Pairing key for difference curves (difference.h): frame number for per-frame
// curves, or integer second index for per-second curves (CVVDP).
long long pairing_key(const MetricCurve& curve, std::size_t index);

// Computes `first - second` aligned to `first`'s points (NaN where unpaired).
std::vector<float> difference_of(const MetricCurve& first, const MetricCurve& second);

// Looks up companion metric values for `curve` at (`frame`, `index`).
std::map<std::string, std::optional<double>> other_values(const MetricCurve& curve, int frame, std::size_t index);

// Half-width (in time steps / pixels) of the hover snap search window.
inline constexpr double hover_search_steps = 5;

// Collection of MetricCurves on a single metric page, keyed by series ID
// (ordered to match the statistics table).
class PageLines {
public:
    explicit PageLines(const MetricDefinition& metric);

    const std::map<int, MetricCurve>& curves() const { return curves_; }
    // Returns the curve for `series_id`, or nullptr if absent.
    const MetricCurve* curve(int series_id) const;

    // Inserts/replaces or removes a curve (erase returns true if it existed).
    void set(int series_id, MetricCurve curve) { curves_[series_id] = std::move(curve); }
    bool erase(int series_id) { return curves_.erase(series_id) > 0; }
    // Remaps series IDs according to `renumbered` (old -> new).
    void renumber(const std::map<int, int>& renumbered);
    // Updates visibility or label; returns false if absent (or unchanged for set_label).
    bool set_visible(int series_id, bool visible);
    bool set_label(int series_id, const QString& label);

    // Combined [min, max] frame range across all visible curves.
    std::pair<int, int> frame_range() const;
    // Returns the two visible series IDs (in table order) when exactly two are visible.
    std::optional<std::pair<int, int>> difference_pair() const;
    // Returns the [start, end] time span covering `frames` across visible curves.
    std::optional<std::pair<double, double>> highlight_of(std::pair<int, int> frames) const;

    // Maps chart timestamp `time` to a frame number on the first visible curve
    // (interpolating within a second for per-second curves).
    std::optional<int> frame_at(double time) const;
    // Converts between frame numbers and timestamps on the first visible curve
    // (for FrameControls::Timeline). `frame_at_time` snaps to the first frame at/after
    // or last frame at/before `seconds` (within 0.5 ms).
    std::optional<double> time_of_frame(int frame) const;
    std::optional<int> frame_at_time(double seconds, bool at_or_after) const;

    // A specific sample on a curve.
    struct HoverPoint {
        const MetricCurve* curve = nullptr;
        std::size_t index = 0;
    };
    // Finds the hover target across `shown` near (`x`, `y`), snapping to the
    // worst nearby score so narrow dips are easy to inspect. If `y` is infinite
    // (keyboard cursor), returns the point nearest in time.
    std::optional<HoverPoint> find_hover_point(const std::vector<const MetricCurve*>& shown, double x, double y,
                                                      double x_per_pixel) const;

private:
    const MetricDefinition* metric_;
    // +1 for higher-is-better, -1 for lower-is-better so `sign_ * value` is
    // always minimized at the worst score.
    float sign_;
    std::map<int, MetricCurve> curves_;
};

}  // namespace vml::app
