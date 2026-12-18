// Rough per-pass frame-time estimates for a typical mid-range PC (8 CPU cores, mid-range
// GPU), used only to weight progress percentages before this machine has recorded speeds.
// Never used to display a time-remaining ETA. Private to vml_core.
#pragma once

#include "vml/video_state.h"

namespace vml {

// Estimates seconds per frame for `pass` at `pixels` resolution.
double typical_seconds_per_frame(const PassState& pass, long long pixels);

}  // namespace vml
