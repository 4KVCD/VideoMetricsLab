// The stills command: a reference's and a test video's frame pairs at given
// times saved as PNGs, without calculating any metric, as Video Compare's
// Frame pairs at times... saves them (still_pairs.h): the pair lined up by
// content where the lengths differ (as align), or by the leads given.
#pragma once

#include "arguments.h"
#include "common.h"

namespace vml::cli {

// Exit codes: 0 every pair saved; 1 a pair not saved, or the videos not lined
// up; 2 a time that is not one, past the frames compared, or a file of times
// not read; 4 a video not read.
int stills_at(const StillsArguments& arguments, const ChosenSettings& chosen);

}  // namespace vml::cli
