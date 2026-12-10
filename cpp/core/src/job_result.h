// A video's result, as its run (job_run.h) makes it of its tasks' and its saved
// scores. Private to vml_core.
#pragma once

#include <optional>

#include "vml/results.h"
#include "vml/video.h"
#include "vml/vmaf_job.h"

namespace vml::job_parts {

// Whether a run cutting these crops scores the picture `saved` was scored on.
bool cuts_as_saved(const ComparisonResult& saved, const VideoInfo& source, const VideoInfo& distorted,
                   const std::optional<CropBox>& source_crop, const std::optional<CropBox>& distorted_crop);
// Puts a task's result on the frames the video's request covers.
void conform(ComparisonResult& result, const VmafJob& job);

}  // namespace vml::job_parts
