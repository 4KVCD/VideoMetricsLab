#include "vml/metric_places.h"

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
    // Where black bars are cut the run alone knows the sizes (VshipBeside::open then has the last word). They take
    // rows or columns: a video that differs in both from the size compared at is scaled.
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
