#include "vml/decoder_choice.h"

#include <algorithm>
#include <array>
#include <filesystem>
#include <future>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

#include "decode_plan_parts.h"
#include "gpu_frames_parts.h"
#include "vml/decode_errors.h"
#include "vml/decode_facts.h"
#include "vml/decoding_trust.h"
#include "vml/film_grain_detect.h"
#include "vml/gpu_decoders.h"
#include "vml/platform/system.h"
#include "vml/vmaf_cuda.h"
#include "vml/vmaf_vulkan.h"

namespace vml {

using namespace frames_parts;

bool decodes_on_gpu(const HardwareDecoding& decoding, const VideoInfo& source, const VideoInfo& distorted,
                    bool want_vvdec) {
    return decoding.uses_gpu() || (want_vvdec && (source.codec_name == "vvc" || distorted.codec_name == "vvc"));
}

// VideoToolbox also supports VP9 and ProRes via libavcodec's videotoolbox hwaccel.
bool decodes_codec(std::string_view codec, std::string_view backend) {
    if (decodes_with_vulkan(backend)) {
        return codec == (backend == vvdec_decoder ? "vvc" : "prores");
    }
    const Codec* found = find_codec(codec);
    return found != nullptr && (backend == software_decoder || found->gpu ||
                                (backend == apple_decoder && (codec == "vp9" || codec == "prores")));
}

bool software_decoder_bundled() {
    std::error_code ignored;
    if (software_decode_off() || !std::filesystem::is_regular_file(library_path(software_decoder), ignored)) {
        return false;
    }
    return std::all_of(ffmpeg_libraries.begin(), ffmpeg_libraries.end(), [&](const char* name) {
        return std::filesystem::is_regular_file(software_folder() / name, ignored);
    });
}

bool decoder_available(std::string_view backend) { return !decoder_unavailable_reason(backend); }

std::optional<std::string> decoder_unavailable_reason(std::string_view backend) {
    try {
        load_decoder(backend);
        return std::nullopt;
    } catch (const GpuDecodeUnavailableError& error) {
        return error.what();
    }
}

// Returns true if `backend` can handle the plan's chroma layout (software takes
// any; GPU backends check takes_other_chroma; Vulkan handles 4:2:2 ProRes).
static bool decodes_chroma(const DecodePlan& plan, std::string_view backend) {
    return plan.chroma == ChromaLayout::yuv420 || backend == software_decoder ||
           gpu_decoder(backend).takes_other_chroma || (plan.codec == "prores" && backend == vulkan_decoder);
}

bool can_hand_over(const DecodePlan& plan, std::string_view backend) {
    const HandOver hand_over = gpu_decoder(backend).hand_over;
    return hand_over == HandOver::always || (hand_over == HandOver::when_unscaled && !plan.scaled() && plan.widen == 0);
}

bool vvdec_takes(const DecodePlan& plan) {
    const unsigned grain_not_h274 = plan.film_grain_kinds & ~unsigned(film_grain_h274 | film_grain_h274_model_1);
    return plan.codec == "vvc" && decodes_chroma(plan, vvdec_decoder) && can_hand_over(plan, vvdec_decoder) &&
           !(plan.film_grain != 0 && grain_not_h274);
}

bool vvdec_chosen(const DecodePlan& plan, bool wanted) {
    return wanted && vvdec_takes(plan) && decoder_available(vvdec_decoder);
}

VvdecUse vvdec_use(bool test_chosen, bool reference_chosen, bool cpu_metrics_beside) {
    return {test_chosen, reference_chosen, test_chosen && !reference_chosen && !cpu_metrics_beside};
}

bool can_lend_planes(const DecodePlan& plan, std::string_view backend) {
    // Matches native/software_frames.cpp's nvf_slot_planes direct-borrow conditions.
    return backend == software_decoder && !plan.scaled() && plan.widen == 0 && (plan.bit_depth <= 8 || plan.shift != 0);
}

bool hands_over_textures(std::string_view backend) {
    if (backend != amd_decoder) {
        return false;
    }
    try {
        return load_decoder(media_foundation_decoder).slot_texture != nullptr;
    } catch (const GpuDecodeUnavailableError&) {
        return false;
    }
}

std::pair<std::vector<std::string>, std::string> software_codecs() { return decoder_codecs(software_decoder); }

std::pair<std::vector<std::string>, std::string> decoder_codecs(std::string_view backend) {
    const DecoderLibrary* library = nullptr;
    try {
        library = &load_decoder(backend);
    } catch (const GpuDecodeUnavailableError& error) {
        return {{}, error.what()};
    }
    std::vector<std::string> decodes;
    std::string why;
    for (const Codec& codec : codecs) {
        if (!decodes_codec(codec.name, backend)) {
            continue;
        }
        std::array<char, 512> error{};
        if (library->supports(0, codec.number, 8, 64, 64, error.data(), static_cast<int>(error.size())) != 0) {
            decodes.emplace_back(codec.name);
        } else if (why.empty()) {
            why = buffer_text(error.data(), error.size());
        }
    }
    return {decodes, decodes.empty() ? why : std::string()};
}

std::filesystem::path dav1d_library_path() {
#ifdef __APPLE__
    return software_folder() / "libdav1d.dylib";  // scripts/build_dav1d_macos.sh
#else
    return software_folder() / "dav1d.dll";
#endif
}

std::filesystem::path splot_library_path() {
#ifdef __APPLE__
    return software_folder() / "libsplot.dylib";  // scripts/build_splot_macos.sh
#else
    static const bool v3 = platform::cpu_runs_x86_64_v3();
    return software_folder() / (v3 ? "splot.dll" : "splot-x86-64-v2.dll");
#endif
}

std::pair<bool, std::string> decoder_supports(int device, const DecodePlan& plan, std::string_view backend) {
    if (!decodes_codec(plan.codec, backend)) {
        return {false, plan.codec + " is not decoded by the " + std::string(backend) + " decoder"};
    }
    if (!decodes_chroma(plan, backend)) {
        return {false, "the " + std::string(backend) + " decoder takes 4:2:0 video"};
    }
    if (plan.software_only && backend != software_decoder && backend != vvdec_decoder) {
        return {false, "only VideoMetricsLab's VVC decoders add the H.274 film grain the video is scored with"};
    }
    if (plan.via_w > 0 && !gpu_decoder(backend).scales_in_two_steps) {
        return {false, "this decoder does not scale in two steps; FFmpeg scales it"};
    }
    const DecoderLibrary* library = nullptr;
    try {
        library = &load_decoder(backend);
    } catch (const GpuDecodeUnavailableError& error) {
        return {false, error.what()};
    }
    if (backend == nvidia_decoder && !chosen_cuda_device()) {
        return {false, "the GPU chosen is not one CUDA lists"};
    }
    // Cache positive support answers for the process lifetime (probing opens
    // a decoder session / MFT / CUDA context, costing ~70-90 ms on first call).
    // Negative answers are not cached in case of transient driver failures.
    using Question = std::tuple<std::string, int, std::string, int, ChromaLayout, int, int>;
    static std::mutex asked_mutex;
    static std::set<Question> answered_yes;
    const int library_device = decoder_device(backend, device);
    const Question question{std::string(backend), library_device, plan.codec, plan.bit_depth,
                            plan.chroma,          plan.width,     plan.height};
    {
        const std::lock_guard lock(asked_mutex);
        if (answered_yes.contains(question)) {
            return {true, {}};
        }
    }
    std::array<char, 512> error{};
    const int codec = find_codec(plan.codec)->number, size = static_cast<int>(error.size());
    bool ok = false;
    if (plan.chroma == ChromaLayout::yuv420 || !gpu_decoder(backend).takes_other_chroma) {
        ok = library->supports(library_device, codec, plan.bit_depth, plan.width, plan.height, error.data(), size) != 0;
    } else if (library->supports_stream == nullptr) {
        return {false, "this build of the " + std::string(backend) + " decoder takes 4:2:0 video"};
    } else {
        ok = library->supports_stream(library_device, codec, plan.bit_depth, native_chroma(plan.chroma), plan.width,
                                      plan.height, error.data(), size) == 1;
    }
    if (ok) {
        const std::lock_guard lock(asked_mutex);
        answered_yes.insert(question);
    }
    return {ok, buffer_text(error.data(), error.size())};
}

int decoder_device(std::string_view backend, int device) {
    if (backend == amd_decoder || backend == media_foundation_decoder) {
        const std::optional<unsigned> adapter = d3d11va_adapter_used();
        return adapter ? static_cast<int>(*adapter) : -1;
    }
    if (backend == nvidia_decoder) {
        return chosen_cuda_device().value_or(-1);  // match the CUDA GPU chosen for libvmaf
    }
    if (backend == vulkan_decoder) {
        const std::optional<VulkanDevice> chosen = chosen_vulkan_device(vulkan_devices());
        return chosen ? chosen->index : -1;  // match the Vulkan GPU running VMAF
    }
    return device;
}

bool nvidia_decodes_10bit_h264() {
    const std::optional<int> device = chosen_cuda_device();
    if (!device) {
        throw GpuDecodeUnavailableError("the GPU chosen is not one CUDA lists");
    }
    const DecoderLibrary& library = load_decoder(nvidia_decoder);
    // Older builds without supports_or_unknown cannot distinguish "unsupported" from a query error.
    const bool tells = library.supports_or_unknown != nullptr;
    const auto supports = tells ? library.supports_or_unknown : library.supports;
    std::array<char, 512> error{};
    const int answer = supports(*device, find_codec("h264")->number, 10, 1920, 1080, error.data(),
                                static_cast<int>(error.size()));
    if (answer < 0 || (answer == 0 && !tells)) {
        throw GpuDecodeUnavailableError(buffer_text(error.data(), error.size()));
    }
    return answer == 1;
}

std::vector<std::string> other_chroma_decoded(std::string_view backend) {
    if (backend == nvidia_decoder && !chosen_cuda_device()) {
        throw GpuDecodeUnavailableError("the GPU chosen is not one CUDA lists");
    }
    const int device = decoder_device(backend, 0);
    const DecoderLibrary& library = load_decoder(backend);
    std::vector<std::string> takes;
    if (library.supports_stream == nullptr) {
        return takes;
    }
    for (const char* codec : {"h264", "hevc"}) {
        for (const ChromaLayout chroma : {ChromaLayout::yuv422, ChromaLayout::yuv444}) {
            for (const int depth : {8, 10}) {
                std::array<char, 512> error{};
                const int answer =
                    library.supports_stream(device, find_codec(codec)->number, depth, native_chroma(chroma), 1920, 1080,
                                            error.data(), static_cast<int>(error.size()));
                if (answer < 0) {
                    throw GpuDecodeUnavailableError(buffer_text(error.data(), error.size()));
                }
                if (answer == 1) {
                    takes.push_back(std::string(codec) + (chroma == ChromaLayout::yuv422 ? " yuv422p" : " yuv444p") +
                                    (depth == 10 ? "10le" : ""));
                }
            }
        }
    }
    return takes;
}

bool vulkan_decodes_prores() {
    const std::string asked = platform::environment_variable("VML_VULKAN_PRORES").value_or("");
    if (asked == "0") {
        return false;
    }
    const std::optional<VulkanDevice> device = chosen_vulkan_device(vulkan_devices());
    constexpr std::uint32_t discrete = 2;  // VulkanDevice::kind
    if (!device || (device->kind != discrete && asked != "1")) {
        return false;
    }
    std::array<char, 512> error{};
    const bool decodes = load_decoder(vulkan_decoder)
                             .supports(device->index, find_codec("prores")->number, 10, 1920, 1080, error.data(),
                                       static_cast<int>(error.size())) == 1;
    if (!decodes) {
        logger.info(device->name + " does not decode ProRes: " + buffer_text(error.data(), error.size()));
    }
    return decodes;
}

std::optional<std::string> decoder_here(const std::optional<std::string>& hwaccel) {
    if (!hwaccel || (*hwaccel == vulkan_prores_hwaccel && vulkan_prores_turned_off())) {
        return software_decoder_bundled() ? std::optional(std::string(software_decoder)) : std::nullopt;
    }
    const GpuDecoder* decoder = decoder_of_hwaccel(*hwaccel);
    return decoder && !decoder->library.empty() ? std::optional(std::string(decoder->name)) : std::nullopt;
}

std::future<void> warm_apple_decoder(std::string_view decoder) {
    if (decoder != apple_decoder) {
        return {};
    }
    return std::async(std::launch::async, [] { warm_video_toolbox(); });
}

std::future<void> warm_apple_decoder(const HardwareDecoding& decoding) {
    const bool apple =
        decoder_here(decoding.source) == apple_decoder || decoder_here(decoding.distorted) == apple_decoder;
    return warm_apple_decoder(apple ? apple_decoder : std::string_view());
}

std::optional<std::pair<std::string, std::string>> decoders_here(const HardwareDecoding& decoding) {
    std::vector<std::string> decoders;
    for (const std::optional<std::string>& accel : {decoding.source, decoding.distorted}) {
        const std::optional<std::string> decoder = decoder_here(accel);
        if (!decoder) {
            return std::nullopt;
        }
        decoders.push_back(*decoder);
    }
    const auto no_makers = [](const std::string& decoder) {
        return decoder == software_decoder || decoder == vulkan_decoder;
    };
    if (decoders[0] != decoders[1] && !no_makers(decoders[0]) && !no_makers(decoders[1])) {
        return std::nullopt;  // cannot mix two different GPU vendors' decoders
    }
    return std::pair(decoders[0], decoders[1]);
}

std::optional<std::pair<std::string, std::string>> app_decoders(const VideoInfo& source, const VideoInfo& distorted,
                                                                const HardwareDecoding& decoding) {
    if (source.scaled_to || distorted.scaled_to || app_decoding_refused(source.path, distorted.path)) {
        return std::nullopt;
    }
    // Keep 12-bit VideoToolbox decoding on FFmpeg's P416 path. Trying
    // the 10-bit in-app decoder first would trigger a software retry.
    if ((decoding.source == "videotoolbox" && bit_depth(source.pix_fmt) > 10) ||
        (decoding.distorted == "videotoolbox" && bit_depth(distorted.pix_fmt) > 10)) {
        return std::nullopt;
    }
    return decoders_here(decoding);
}

bool downloads_at_once(const std::string& source_decoder, const std::string& test_decoder) {
    return gpu_decoder(source_decoder).streams_share_no_memory && gpu_decoder(test_decoder).streams_share_no_memory;
}

}  // namespace vml
