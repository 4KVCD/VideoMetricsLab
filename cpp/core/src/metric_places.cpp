#include "vml/metric_places.h"

#include <algorithm>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "ffmpeg_run_parts.h"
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
#include "vml/video.h"

namespace vml {

using namespace run_parts;

bool cpu_metrics_in_app() {
    std::error_code ignored;
    return ascii_lower(platform::environment_variable(cpu_metrics_variable).value_or("")) != "ffmpeg" &&
           std::filesystem::is_regular_file(libvmaf_folder() / platform::shared_library_name("libvmaf"), ignored);
}

bool is_cpu_metric(std::string_view key) {
    return scorer_of(key) == MetricScorer::libvmaf_or_ffmpeg || scored_in_app(key);
}

bool cpu_metrics_need_every_frame(const std::vector<std::string>& keys, int n_subsample) {
    return n_subsample > 1 && std::ranges::find(keys, "xpsnr") != keys.end();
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

bool feeds_vship(const VideoInfo& source, const VideoInfo& test, const VmafOptions& options,
                 const DecodingCapabilities& capabilities) {
    if (options.resample_test) {
        return false;
    }
    // With black-bar cropping enabled, exact post-crop sizes are only known at runtime (VshipBeside::open checks again);
    // here treat a stream as scaled if both dimensions differ from the comparison size.
    const auto [width, height] = analysis_dimensions(source, test, options);
    const auto is_scaled = [&, width = width, height = height](const VideoInfo& video) {
        const auto [own_width, own_height] = content_size(video, std::nullopt);
        return options.crop_mode == CropMode::none ? own_width != width || own_height != height
                                                   : own_width != width && own_height != height;
    };
    const int depth = bit_depth(analysis_pix_fmt({source.pix_fmt, test.pix_fmt}));
    for (const VideoInfo* video : {&source, &test}) {
        const bool on_vvdec_vulkan = ascii_lower(video->codec_name) == "vvc" &&
                                     vvdec_wanted(options.gpu_decode, options.vvc_on_gpu);
        if (on_vvdec_vulkan || vship_parts::vmaf_form_refusal(*video, is_scaled(*video), depth)) {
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
    return engine_takes_cpu_metric(key) || scorer_of(key) == MetricScorer::hdr_vmaf || key == "vmaf_yuv" ||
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
