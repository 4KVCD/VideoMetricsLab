#pragma once
// Shared pre-run metric availability checks for GUI (greyed-out cells) and CLI
// (failures, notes, or "not applicable").
#include <functional>
#include <optional>
#include <string>
#include <string_view>

#include "vml/options.h"
#include "vml/video.h"

namespace vml {

struct MetricUnavailable {
    enum class Why {
        needs_every_frame,  // CVVDP cannot run with frame subsampling > 1.
        no_gpu,             // CVVDP requires a compatible GPU for its Vship backend.
        not_pq,             // HDR VMAF requires PQ (HDR10) input.
        resolution_test,    // HDR VMAF is not supported in resolution tests.
    };
    Why why;
    // English diagnostic detail from core (hdr_colours or hdr_vmaf_in_resolution_tests).
    std::string detail;
};

// Returns why `key` cannot be computed for `source`/`test` under `options`, or
// std::nullopt if available. Rules requiring media metadata are skipped when
// `source` or `test` is null. `vship_usable` reports GPU availability (GUI
// returns cached status without blocking; CLI may probe).
std::optional<MetricUnavailable> metric_unavailable(std::string_view key, const VmafOptions& options,
                                                    const VideoInfo* source, const VideoInfo* test,
                                                    const std::function<bool(VshipBuild)>& vship_usable);

}  // namespace vml
