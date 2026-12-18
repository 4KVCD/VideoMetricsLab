// Score differencing between two runs (first minus second), shared by Metric
// Graphs' difference band/readout, difference CSV export, and CLI --difference.
//
// Frame metrics pair by frame number; CVVDP pairs by whole second number.
// Missing points or NaN scores yield NaN. Matching infinities (identical-frame
// XPSNR in both runs) yield 0; infinity in only one run yields NaN.
#pragma once

#include <optional>
#include <span>
#include <vector>

namespace vml {

// Returns `a - b` under the NaN/infinity pairing rules above (for single points
// or aggregate scores).
double point_difference(double a, double b);

// Converts a per-second CVVDP window start time to its integer second index.
long long second_number(double start);

// Computes `first - second` aligned at each point in `first` (NaN where
// unpaired). Inputs must be sorted by frame number or start time.
std::vector<double> frame_difference(std::span<const int> first_frames, std::span<const float> first_values,
                                     std::span<const int> second_frames, std::span<const float> second_values);
std::vector<double> second_difference(std::span<const double> first_starts, std::span<const float> first_values,
                                      std::span<const double> second_starts, std::span<const float> second_values);

// Summary statistics over finite entries in a difference series (std::nullopt if none).
struct DifferenceSummary {
    double mean = 0.0;
    double minimum = 0.0;
    double maximum = 0.0;
    long long paired = 0;
};
std::optional<DifferenceSummary> summarize_difference(std::span<const double> differences);

}  // namespace vml
