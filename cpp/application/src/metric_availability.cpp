#include "vml/metric_availability.h"

#include <variant>

#include "vml/ffmpeg_run.h"
#include "vml/vmaf_hdr.h"
#include "vml/vship_run.h"

namespace vml {

std::optional<MetricUnavailable> metric_unavailable(std::string_view key, const VmafOptions& options,
                                                    const VideoInfo* source, const VideoInfo* test,
                                                    const std::function<bool(VshipBuild)>& vship_usable) {
    using Why = MetricUnavailable::Why;
    if (key == "cvvdp" && options.n_subsample > 1) {
        return MetricUnavailable{Why::needs_every_frame, {}};  // CVVDP is temporal and requires every frame.
    }
    if (is_vship_only(key)) {
        if (!vship_usable(options.devices.vship_build(key))) {
            return MetricUnavailable{Why::no_gpu, {}};
        }
    } else if (key == "vmaf_hdr") {
        // Check PQ colour tags before resolution-test rejection so SDR
        // resolution tests report the colour mismatch consistently.
        if (source != nullptr && test != nullptr) {
            const std::variant<HdrColours, std::string> colours = hdr_colours(*source, *test);
            if (const std::string* refusal = std::get_if<std::string>(&colours)) {
                return MetricUnavailable{Why::not_pq, *refusal};
            }
        }
        if (options.resample_test) {
            return MetricUnavailable{Why::resolution_test, hdr_vmaf_in_resolution_tests};
        }
    }
    return std::nullopt;
}

}  // namespace vml
