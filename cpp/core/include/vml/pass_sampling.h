#pragma once

#include <algorithm>
#include <string>
#include <vector>

#include "vml/metrics.h"

namespace vml {

// Pass input cadence is distinct from each exported metric's coverage.
// GPU VMAF can select samples independently. An XPSNR CPU lane instead
// needs step 1 and carries the original step separately for SSIM.
struct PassSampling {
    int requested;
    bool xpsnr;
    bool temporal;

    PassSampling(const std::vector<std::string>& keys, int step)
        : requested(step), xpsnr(std::ranges::find(keys, "xpsnr") != keys.end()),
          temporal(std::ranges::any_of(keys, needs_every_frame)) {}

    bool requires_full_input() const { return requested > 1 && temporal; }
    bool changes_lane_step() const { return requested > 1 && xpsnr; }
    int lane_step(bool independent) const { return !independent && xpsnr ? 1 : requested; }
    int output_step(std::string_view metric) const { return needs_every_frame(metric) ? 1 : requested; }
};

}  // namespace vml
