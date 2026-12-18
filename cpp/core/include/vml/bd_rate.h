// Bjontegaard delta rate (BD-rate) and PCHIP rate-distortion curve helpers.
// Matches VVenC's fasteval.py (scipy PchipInterpolator over ln(rate) vs. score,
// closed-form integration over the overlapping quality range):
//   BD-rate = (exp((test_integral - anchor_integral) / overlap_width) - 1) * 100.
#pragma once

#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace vml {

// One point on a rate-distortion curve (bitrate in kbps and quality score).
struct RatePoint {
    double kbps = 0;
    double score = 0;
};

// Reason a BD-rate or target-setting calculation could not be computed.
enum class BdRateGap {
    none,
    too_few_points,  // fewer than 2 points on a curve
    tied_scores,     // duplicate/non-strictly-increasing scores (exact duplicates deduplicated if `copies_once`)
    no_overlap,      // anchor and test score ranges do not overlap
    bad_number,      // non-positive bitrate or non-finite value
};

struct BdRateResult {
    std::optional<double> percent;  // nullopt when `gap != BdRateGap::none`
    BdRateGap gap = BdRateGap::none;
};

// Computes BD-rate (%) of `test` vs. `anchor` (negating scores when `lower_is_better`).
// When `copies_once` is true, identical (kbps, score) duplicates are collapsed.
BdRateResult bd_rate(std::span<const RatePoint> anchor, std::span<const RatePoint> test, bool lower_is_better = false,
                     bool copies_once = false);

// Samples `samples` evenly spaced points along the PCHIP curve for plotting
// (empty if the curve is invalid).
std::vector<RatePoint> pchip_curve(std::span<const RatePoint> points, bool lower_is_better, int samples,
                                   bool copies_once = false);

// Point mapping an encoder setting (bitrate in kbps, CRF, QP, etc.) to a quality score.
struct SettingPoint {
    double setting = 0;
    double score = 0;
};

// Result of solving for the setting that achieves a target quality score.
struct TargetResult {
    std::optional<double> setting;  // nullopt when `gap != BdRateGap::none`
    // True if target score lies outside the observed range (linearly extrapolated).
    bool extrapolated = false;
    // Indices of the two bracketing/extrapolating points (or `{i, i}` on an exact hit).
    std::optional<std::pair<std::size_t, std::size_t>> bracket;
    BdRateGap gap = BdRateGap::none;
};

// Finds the setting reaching `score` via PCHIP (or linear extrapolation beyond
// endpoints), operating in log(setting) space when `log_setting` is true.
TargetResult setting_for_score(std::span<const SettingPoint> points, double score, bool log_setting);

// Computes scipy-compatible PCHIP nodal slopes for strictly ascending `x` (exposed for tests).
std::vector<double> pchip_slopes(std::span<const double> x, std::span<const double> y);

// English diagnostic phrase for `gap` (translated in the GUI).
std::string bd_rate_gap_text(BdRateGap gap);

// NaN-skipping mean and median over present optionals (nullopt if none present).
std::optional<double> mean_of(const std::vector<std::optional<double>>& values);
std::optional<double> median_of(const std::vector<std::optional<double>>& values);

}  // namespace vml
