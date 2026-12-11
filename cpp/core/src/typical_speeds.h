// What a pass takes on a typical PC (a mid-range GPU, 8 CPU cores), for the passes this PC has never timed: rough, so that
// the percent of a first run has something to go by. No time said to the user is made of it. Private to vml_core.
#pragma once

#include "vml/video_state.h"

namespace vml {

// The seconds a frame of `pixels` takes `pass`, the one under way or one to come.
double typical_seconds_per_frame(const PassState& pass, long long pixels);

}  // namespace vml
