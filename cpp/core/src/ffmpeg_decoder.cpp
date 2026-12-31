#include "ffmpeg_decoder.h"

#include "vml/gpu_decoders.h"
#include "vml/hardware_decoding.h"
#include "vml/vmaf_cuda.h"

namespace vml {

FfmpegDecoder ffmpeg_decoder(const std::optional<std::string>& route, bool several_graphs) {
    if (!route) {
        return {};
    }
    const auto* decoder = decoder_for_route(*route);
    if (!decoder) {
        // Preserve explicit FFmpeg methods outside the built-in catalog.
        return {*route, *route};
    }
    const auto& ffmpeg = decoder->ffmpeg;
    if (route->starts_with(vaapi_prefix)) {
        return {"vaapi", several_graphs ? "" : "vaapi", route->substr(vaapi_prefix.size())};
    }
    if (several_graphs && ffmpeg.downloads) {
        return {std::string(ffmpeg.method), {}};
    }
    return {std::string(ffmpeg.method), std::string(ffmpeg.output_format)};
}

namespace {

std::vector<std::string> input_options(const FfmpegDecoder& decoder, const std::string& device) {
    if (decoder.method.empty()) {
        return {};
    }
    std::vector<std::string> args;
    if (decoder.method == "cuda" && decoder.hardware_frames()) {
        // FFmpeg frame threads waste about 260 MB at 4K when NVDEC supplies CUDA surfaces.
        args = {"-threads", "1"};
    }
    args.insert(args.end(), {"-hwaccel", decoder.method});
    if (decoder.hardware_frames()) {
        args.insert(args.end(), {"-hwaccel_output_format", decoder.output_format});
    }
    if (!device.empty()) {
        args.insert(args.end(), {"-hwaccel_device", device});
    }
    return args;
}

}  // namespace

std::vector<std::string> FfmpegDecoder::arguments() const {
    std::string device = device_name;
    if (method == "cuda") {
        if (const auto index = chosen_cuda_device(); index && *index > 0) {
            device = std::to_string(*index);
        }
    } else if (method == "d3d11va") {
        if (const auto index = d3d11va_adapter_used()) {
            device = std::to_string(*index);
        }
    }
    return input_options(*this, device);
}

std::vector<std::string> hwaccel_args(const std::optional<std::string>& route) {
    return ffmpeg_decoder(route).arguments();
}

std::optional<CudaPreview> cuda_preview(std::optional<int> device) {
    if (!device) {
        return std::nullopt;
    }
    std::string context = "cuda=decode";
    if (*device > 0) {
        context += ":" + std::to_string(*device);
    }
    return CudaPreview{{"-init_hw_device", context, "-init_hw_device", "vulkan=preview@decode",
                        "-filter_hw_device", "preview"},
                       input_options(ffmpeg_decoder("cuda"), "decode")};
}

}  // namespace vml
