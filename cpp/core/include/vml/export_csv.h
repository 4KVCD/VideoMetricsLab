// Per-frame score exports in CSV and JSON formats (see output_names.h for file naming).
#pragma once

#include <filesystem>
#include <string>

#include "vml/output_names.h"
#include "vml/results.h"

namespace vml {

// Writes per-frame scores to CSV (one row per scored frame). The first seven
// columns are always frame, time_s, vmaf, vmaf_neg, psnr, ssim, xpsnr (fixed
// for script compatibility), followed by remaining frame metrics in registry
// order; missing scores leave blank cells. Throws std::runtime_error on write failure.
void export_csv(const ComparisonResult& result, const std::filesystem::path& path);

// Serializes the same per-frame table as JSON ("frames-1" document head,
// "reference", "test", "fps", "columns", and one-per-line "rows" with null for
// blank cells and "inf" for infinite XPSNR). export_per_frame_json writes it
// to `path`, throwing std::runtime_error on failure.
std::string per_frame_json(const ComparisonResult& result);
void export_per_frame_json(const ComparisonResult& result, const std::filesystem::path& path);
// Generates CSV and/or JSON text from a single built table (avoids rebuilding
// the table twice when exporting both formats for long videos).
struct PerFrameTexts {
    std::string csv;
    std::string json;
};
PerFrameTexts per_frame_texts(const ComparisonResult& result, bool csv, bool json);

// Writes `first - second` difference scores to CSV (paired via vml/difference.h),
// using `first`'s rows, timestamps, and headers. Unpaired frames or metrics
// present in only one result leave blank cells. Throws std::runtime_error on failure.
void export_difference_csv(const ComparisonResult& first, const ComparisonResult& second,
                           const std::filesystem::path& path);

}  // namespace vml
