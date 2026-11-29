#include "vml/metric_availability.h"

#include <variant>

#include "vml/ffmpeg_run.h"
#include "vml/vmaf_hdr.h"

namespace vml {

std::optional<MetricUnavailable> metric_unavailable(std::string_view key, const VmafOptions& options,
                                                    const VideoInfo* source, const VideoInfo* test,
                                                    const std::function<bool(VshipBuild)>& vship_usable) {
    using Why = MetricUnavailable::Why;
    if (key == "cvvdp") {
        // CVVDP judges each frame together with the frames before it, and
        // the app has no CPU version of it.
        if (options.n_subsample > 1) {
            return MetricUnavailable{Why::needs_every_frame, {}};
        }
        if (!vship_usable(options.vship_build)) {
            return MetricUnavailable{Why::no_gpu, {}};
        }
    } else if (key == "vmaf_hdr") {
        // Whether the videos are PQ first: a resolution test of an SDR
        // reference is refused for that, as any SDR pair is.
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
