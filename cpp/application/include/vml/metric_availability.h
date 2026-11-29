#pragma once
// The metrics a comparison cannot calculate, known before it runs: one rule
// for the window (a greyed cell, left out of the run) and the command line
// (a failure, a note or "not applicable"), each saying it in its own words.
#include <functional>
#include <optional>
#include <string>
#include <string_view>

#include "vml/options.h"
#include "vml/video.h"

namespace vml {

struct MetricUnavailable {
    enum class Why {
        needs_every_frame,  // CVVDP with a frame subsample above 1
        no_gpu,             // CVVDP, and no GPU its Vship build can use
        not_pq,             // HDR VMAF of a pair that is not PQ (HDR10)
        resolution_test,    // HDR VMAF in a resolution test
    };
    Why why;
    // not_pq: hdr_colours' refusal; resolution_test: the sentence core's run
    // gives (hdr_vmaf_in_resolution_tests). Core's English text.
    std::string detail;
};

// Why `key` cannot be calculated for a comparison with `options` of `test`
// against `source`, or none. A video not read yet (none) leaves out the
// rules that need it. `vship_usable` says whether a GPU that a Vship build
// can use is there: each program asks it its own way (the window never
// waits for a GPU check, the command line does).
std::optional<MetricUnavailable> metric_unavailable(std::string_view key, const VmafOptions& options,
                                                    const VideoInfo* source, const VideoInfo* test,
                                                    const std::function<bool(VshipBuild)>& vship_usable);

}  // namespace vml
