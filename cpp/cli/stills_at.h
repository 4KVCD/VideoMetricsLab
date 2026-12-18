// The `stills` subcommand: saves reference/test PNG frame pairs at specified
// timestamps without running metrics (matching Video Compare's still_pairs.h),
// aligning by content when durations differ unless explicit leads are provided.
#pragma once

#include "arguments.h"
#include "common.h"

namespace vml::cli {

// Runs `stills`; returns 0 if all pairs saved, 1 if saving or alignment failed,
// 2 for invalid/out-of-range times or unreadable `--at-file`, or 4 if a video
// cannot be read.
int stills_at(const StillsArguments& arguments, const ChosenSettings& chosen);

}  // namespace vml::cli
