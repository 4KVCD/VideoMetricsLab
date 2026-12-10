#include "vml/metric_places.h"

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "ffmpeg_run_parts.h"
#include "vml/cancel.h"
#include "vml/chroma_vmaf.h"
#include "vml/decode_facts.h"
#include "vml/decoder_choice.h"
#include "vml/film_grain_scoring.h"
#include "vml/gpu_cpu_metrics.h"
#include "vml/gpu_decoders.h"
#include "vml/gpu_vmaf.h"
#include "vml/hardware_decoding.h"
#include "vml/libvmaf.h"
#include "vml/metrics.h"
#include "vml/options.h"
#include "vml/platform/paths.h"
#include "vml/platform/this_process.h"
#include "vml/python_text.h"
#include "vml/video.h"

namespace vml {

using namespace run_parts;

bool cpu_metrics_in_app() {
    std::error_code ignored;
    return ascii_lower(platform::environment_variable(cpu_metrics_variable).value_or("")) != "ffmpeg" &&
           std::filesystem::is_regular_file(libvmaf_folder() / platform::shared_library_name("libvmaf"), ignored);
}

bool is_cpu_metric(std::string_view key) {
    return key == "psnr" || key == "ssim" || key == "xpsnr" || scored_in_app(key);
}

bool cpu_metrics_need_every_frame(const std::vector<std::string>& keys, int n_subsample) {
    return keys == std::vector<std::string>{"xpsnr"} && n_subsample > 1;
}

namespace run_parts {

// Whether a GPU pass's pictures reach the CPU's scorer as they would in the
// CPU metrics' own run, so that it may score them beside its own. Both videos
// decoded in this process (a video whose size changes is FFmpeg's, in either
// pass): the software decoder's and Intel's pictures, which are never handed
// over (can_hand_over: nvf_download writes them out in both passes), NVIDIA's,
// which always are, and AMD's, which are not with these metrics beside
// (pass_may_hand_over): AMF's download in both. (Beside VMAF YUV's U and V
// or HDR VMAF alone, AMD's are handed over, pass_may_hand_over_beside: those
// take Windows' decoder's pictures on the GPU.) Or FFmpeg decoding them, by a
// decoder with no library of the app's: both passes read the same pipes.
bool pass_feeds_cpu_metrics(const VideoInfo& source, const VideoInfo& distorted, const HardwareDecoding& decoding) {
    const auto ffmpeg_decodes = [](const std::optional<std::string>& hwaccel) {
        const GpuDecoder* decoder = hwaccel ? decoder_of_hwaccel(*hwaccel) : nullptr;
        return decoder && decoder->library.empty();
    };
    if (ffmpeg_decodes(decoding.source) || ffmpeg_decodes(decoding.distorted)) {
        return true;
    }
    return !source.scaled_to && !distorted.scaled_to && !app_decoding_refused(source.path, distorted.path) &&
           decoders_here(decoding).has_value();
}

}  // namespace run_parts

bool shares_decode(const VideoInfo& source, const VideoInfo& test, const VmafOptions& options,
                   const DecodingCapabilities& capabilities) {
    if (!cpu_metrics_in_app()) {
        return false;
    }
    if (!options.gpu_decode) {
        return true;
    }
    for (const VideoInfo* video : {&source, &test}) {
        if (decoded_by_the_app(*video)) {
            return true;
        }
    }
    const HardwareDecoding decoding = plan_hardware_decoding(capabilities, options.gpu_vendor, source, test);
    return !decoding.source || !decoding.distorted || pass_feeds_cpu_metrics(source, test, decoding);
}

bool follows_vulkan_engine(std::string_view key) {
    return engine_takes_cpu_metric(key) || key == "vmaf_yuv" || key == vmaf_u_key || key == vmaf_v_key ||
           key == "vmaf_hdr";
}

EnginePlace engine_place(const CancelToken& cancel) {
    const GpuVmafBackend backend = gpu_vmaf_backend(cancel);
    if (backend.backend != GpuApi::vulkan) {
        return {};
    }
    return {true, backend.device.value_or(-1)};
}

}  // namespace vml
