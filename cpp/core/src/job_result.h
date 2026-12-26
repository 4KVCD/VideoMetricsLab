// Helpers for merging a job's task results and cached scores (private to vml_core).
#pragma once

#include <optional>

#include "vml/direct_metrics.h"
#include "vml/results.h"
#include "vml/video.h"
#include "vml/vmaf_job.h"

namespace vml::job_parts {

// True if the requested crops match `saved`'s crops (treating full-frame no-op crops as none).
bool cuts_as_saved(const ComparisonResult& saved, const VideoInfo& source, const VideoInfo& distorted,
                   const std::optional<CropBox>& source_crop, const std::optional<CropBox>& distorted_crop);
// Aligns frame metrics in `result` to the subsampling interval requested by `job`.
void conform(ComparisonResult& result, const VmafJob& job);
// Converts a DirectTaskOutput into a uniform ComparisonResult carrying job metadata.
ComparisonResult comparison_from_direct(const VmafJob& job, const VmafOptions& options,
                                            const DirectTaskOutput& output);

}  // namespace vml::job_parts
