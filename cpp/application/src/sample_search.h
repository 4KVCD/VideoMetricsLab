// Full-reference keyframe search for short test clips (private to vml_application).
#pragma once

#include <functional>
#include <string>

#include "vml/alignment.h"
#include "vml/alignment_reader.h"
#include "vml/pair_alignment.h"
#include "vml/sample_place.h"

namespace vml {

// Callbacks for coarse keyframe search (find_in_reference) and frame-exact
// verification around a candidate offset (align_with); progress is in [0, 1].
using FindPlaces = std::function<SamplePlaces(const FrameSpan&, const std::function<void(double)>&)>;
using AlignAt = std::function<Alignment(long long, const std::function<void(double)>&)>;

// Searches the entire reference for `request.test` via `find`, then verifies
// each candidate offset frame by frame via `align_at`. Sets `searched_whole`
// and reports `no_match` only if every region was ruled out (otherwise
// `uncertain` with `not_ruled_out`). Throws as align_pair does.
Alignment align_sample(const PairAlignmentRequest& request, const FindPlaces& find, const AlignAt& align_at,
                       const std::function<void(const std::string&)>& say,
                       const std::function<void(double)>& progress);

}  // namespace vml
