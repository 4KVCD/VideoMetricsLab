// A test far shorter than the reference looked for in all of it, for check_pair_alignment. Private to vml_application.
#pragma once

#include <functional>
#include <string>

#include "vml/alignment.h"
#include "vml/alignment_reader.h"
#include "vml/pair_alignment.h"
#include "vml/sample_place.h"

namespace vml {

// Where a part of the test may sit in the reference (find_in_reference of it), and the two lined up around an offset
// (align_with). Each is given the progress to tell, 0 to 1.
using FindPlaces = std::function<SamplePlaces(const FrameSpan&, const std::function<void(double)>&)>;
using AlignAt = std::function<Alignment(long long, const std::function<void(double)>&)>;

// The test of `request` looked for in all of the reference by `find`, and each place that names proven frame by frame
// by `align_at`. searched_whole is set: found, or not found with every part of the reference ruled out (no_match) or
// not (uncertain, not_ruled_out). `progress` 0 to 1. Throws as align_pair does.
Alignment align_sample(const PairAlignmentRequest& request, const FindPlaces& find, const AlignAt& align_at,
                       const std::function<void(const std::string&)>& say,
                       const std::function<void(double)>& progress);

}  // namespace vml
