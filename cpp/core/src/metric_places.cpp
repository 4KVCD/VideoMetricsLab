#include "vml/pass_sampling.h"
#include "vml/metric_places.h"

#include <algorithm>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "ffmpeg_run_parts.h"
#include "structural_native.h"
#include "vship_pass_parts.h"
#include "vml/cancel.h"
#include "vml/chroma_vmaf.h"
#include "vml/decoder_choice.h"
#include "vml/decoding_trust.h"
#include "vml/film_grain_scoring.h"
#include "vml/geometry.h"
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
#include "vml/run_checks.h"
#include "vml/video.h"

namespace vml {

using namespace run_parts;

bool cpu_metrics_in_app() {
    std::error_code ignored;
    return ascii_lower(platform::environment_variable(cpu_metrics_variable).value_or("")) != "ffmpeg" &&
           std::filesystem::is_regular_file(libvmaf_folder() / platform::shared_library_name("libvmaf"), ignored);
}

bool is_cpu_metric(std::string_view key) {
    return scored_in_app(key) || has_own_ffmpeg_filter(key);
}

bool cpu_metrics_need_every_frame(const std::vector<std::string>& keys, int n_subsample) {
    return PassSampling(keys, n_subsample).requires_full_input();
}

namespace run_parts {

// True if the GPU pass can feed decoded frames to co-scheduled CPU metrics via either
// in-app decoders or shared FFmpeg pipes.
bool pass_feeds_cpu_metrics(const VideoInfo& source, const VideoInfo& distorted, const HardwareDecoding& decoding) {
    const auto ffmpeg_decodes = [](const std::optional<std::string>& hwaccel) {
        const GpuDecoder* decoder = hwaccel ? decoder_of_hwaccel(*hwaccel) : nullptr;
        return decoder && decoder->library.empty();
    };
    if (ffmpeg_decodes(decoding.source) || ffmpeg_decodes(decoding.distorted)) {
        return true;
    }
    return app_decoders(source, distorted, decoding).has_value();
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

namespace {

// Whether `video` is scaled to be compared at `size`. With black-bar cropping enabled, exact post-crop sizes are only
// known at runtime (the side scorers check again): here both dimensions must differ from it.
bool counts_as_scaled(const VideoInfo& video, const Size& size, CropMode crop_mode) {
    const auto [width, height] = size;
    const auto [own_width, own_height] = content_size(video, std::nullopt);
    return crop_mode == CropMode::none ? own_width != width || own_height != height
                                       : own_width != width && own_height != height;
}

}  // namespace

bool structural_can_share(const std::vector<std::string>& keys, const VideoInfo& source, const VideoInfo& test,
                          const VmafOptions& options) {
    if (options.resample_test ||
        shared_pass_refusal(keys, source, test, run_range(options, source).start, options.n_subsample)) {
        return false;
    }
    const Size size = analysis_dimensions(source, test, options);
    return (options.crop_mode != CropMode::none || native_structural_size(size)) &&
           !counts_as_scaled(source, size, options.crop_mode) && !counts_as_scaled(test, size, options.crop_mode);
}

bool decodes_on_vvdec_vulkan(const VideoInfo& video, const VmafOptions& options) {
    return ascii_lower(video.codec_name) == "vvc" && vvdec_wanted(options.gpu_decode, options.vvc_on_gpu);
}

bool can_host_side_scorers(const VideoInfo& source, const VideoInfo& test, const VmafOptions& options,
                 const DecodingCapabilities& capabilities) {
    if (options.resample_test) {
        return false;
    }
    const Size size = analysis_dimensions(source, test, options);
    const int depth = bit_depth(analysis_pix_fmt({source.pix_fmt, test.pix_fmt}));
    for (const VideoInfo* video : {&source, &test}) {
        const bool scaled = counts_as_scaled(*video, size, options.crop_mode);
        if (decodes_on_vvdec_vulkan(*video, options) || vship_parts::vmaf_form_refusal(*video, scaled, depth)) {
            return false;
        }
    }
    const HardwareDecoding decoding = options.gpu_decode
                                          ? plan_hardware_decoding(capabilities, options.gpu_vendor, source, test)
                                          : HardwareDecoding{};
    const std::optional<std::pair<std::string, std::string>> decoders = app_decoders(source, test, decoding);
    return decoders && gpu_decoder(decoders->first).feeds_two_libraries &&
           gpu_decoder(decoders->second).feeds_two_libraries;
}

bool follows_vulkan_engine(std::string_view key) {
    return vulkan_engine_supports(key) || scorer_of(key) == MetricScorer::hdr_vmaf || key == "vmaf_yuv" ||
           is_chroma_vmaf(key);
}

EnginePlace engine_place(const CancelToken& cancel) {
    const GpuVmafBackend backend = gpu_vmaf_backend(cancel);
    if (backend.backend != GpuApi::vulkan) {
        return {};
    }
    return {true, backend.device.value_or(-1)};
}

}  // namespace vml
