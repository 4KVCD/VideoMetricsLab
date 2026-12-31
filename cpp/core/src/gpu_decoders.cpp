#include "vml/gpu_decoders.h"

#include <algorithm>
#include <array>

namespace vml {

namespace {

// Codecs supported by each FFmpeg -hwaccel (MPEG-2 and MPEG-4 Part 2 stay on
// CPU regardless; see gpu_decodes_exactly).
constexpr std::array<std::string_view, 8> cuda_codecs{"h264", "hevc", "vp8", "vp9", "mpeg2video", "mpeg4", "av1", "vc1"};
constexpr std::array<std::string_view, 6> qsv_codecs{"h264", "hevc", "vp8", "vp9", "mpeg2video", "av1"};
constexpr std::array<std::string_view, 6> d3d11va_codecs{"h264", "hevc", "vp9", "mpeg2video", "vc1", "av1"};

// What the app's own decoders take (the software decoder: every codec of decode_plan_parts.h).
constexpr std::array<std::string_view, 3> makers_app_codecs{"h264", "hevc", "av1"};
constexpr std::array<std::string_view, 5> apples_app_codecs{"h264", "hevc", "av1", "vp9", "prores"};
constexpr std::array<std::string_view, 1> vulkan_app_codecs{"prores"};
constexpr std::array<std::string_view, 1> vvdec_app_codecs{"vvc"};

// Documented reasons for missing per-vendor capabilities (enforced by gpu_frames_test).
constexpr std::string_view two_steps_in_ffmpeg = "a resolution test's two scalings are FFmpeg's, through its pipes";
constexpr std::array<Gap, 2> intel_gaps{{
    {Capability::hands_over, GapKind::decided, "keeping its pictures on the GPU was found to bring nothing"},
    {Capability::scales_in_two_steps, GapKind::todo, two_steps_in_ffmpeg},
}};
constexpr std::array<Gap, 2> amd_gaps{{
    {Capability::scales_in_two_steps, GapKind::todo, two_steps_in_ffmpeg},
    {Capability::takes_other_chroma, GapKind::hardware, "no AMD decoder of other layouts is known"},
}};
constexpr std::array<Gap, 1> apple_gaps{{
    {Capability::hands_over, GapKind::todo, "its pictures are downloaded: no IOSurface into Vulkan (MoltenVK) yet"},
}};
constexpr std::array<Gap, 1> vulkan_gaps{{
    {Capability::takes_other_chroma, GapKind::decided, "it decodes ProRes 422 alone"},
}};

constexpr std::array<GpuDecoder, 7> decoders{{
    {.name = nvidia_decoder,
     .vendor = GpuVendor::nvidia,
     .route = "cuda",
     .ffmpeg = {"cuda", "cuda", cuda_codecs, true},
     .library = "nvdec_frames",
     .app_codecs = makers_app_codecs,
     .hand_over = HandOver::always,
     .cuda_copies = true,
     .scales_in_two_steps = true,
     .feeds_two_libraries = true,
     .takes_other_chroma = true,
     .probe = "nvdec-probe"},
    {.name = intel_decoder,
     .vendor = GpuVendor::intel,
     .route = "qsv",
     .ffmpeg = {"qsv", "qsv", qsv_codecs},
     .library = "vpl_frames",
     .app_codecs = makers_app_codecs,
     .feeds_two_libraries = true,
     .takes_other_chroma = true,
     .probe = "vpl-probe",
     .gaps = intel_gaps},
    {.name = amd_decoder,
     .vendor = GpuVendor::amd,
     .route = "d3d11va",
     .ffmpeg = {"d3d11va", "d3d11", d3d11va_codecs, true},
     .library = "amf_frames",
     .app_codecs = makers_app_codecs,
     .hand_over = HandOver::when_unscaled,
     .feeds_two_libraries = true,
     .shares_when_serial = true,
     .gaps = amd_gaps},
    // VideoToolbox's engine in the software decoder's library (native/videotoolbox_frames.h).
    {.name = apple_decoder,
     .route = "videotoolbox",
     .ffmpeg = {"videotoolbox", "videotoolbox_vld", {}, true},
     .library = "software_frames",
     .app_codecs = apples_app_codecs,
     .scales_in_two_steps = true,
     .feeds_two_libraries = true,
     .takes_other_chroma = true,
     .gaps = apple_gaps},
    // FFmpeg's Vulkan decoder of ProRes 422, in the same library (native/software/vulkan_pictures.h).
    {.name = vulkan_decoder,
     .route = "vulkan",
     // ProRes uses this route only in-app. Preserve explicit Vulkan arguments
     // for command builders without advertising any auto-selectable codecs.
     .ffmpeg = {"vulkan", "vulkan"},
     .library = "software_frames",
     .app_codecs = vulkan_app_codecs,
     .hand_over = HandOver::when_unscaled,
     .scales_in_two_steps = true,
     .feeds_two_libraries = true,
     .gaps = vulkan_gaps},
    {.name = software_decoder,
     .library = "software_frames",
     .scales_in_two_steps = true,
     .feeds_two_libraries = true},
    {.name = vvdec_decoder,
     .library = "vvdecvk_frames",
     .app_codecs = vvdec_app_codecs,
     .hand_over = HandOver::when_unscaled},
}};

constexpr GpuDecoder unknown_decoder{};

template <typename Matches>
const GpuDecoder* find_decoder(Matches matches) {
    const auto found = std::find_if(decoders.begin(), decoders.end(), matches);
    return found == decoders.end() ? nullptr : &*found;
}

}  // namespace

const GpuDecoder& gpu_decoder(std::string_view name) {
    const GpuDecoder* found = find_decoder([name](const GpuDecoder& decoder) { return decoder.name == name; });
    return found ? *found : unknown_decoder;
}

const GpuDecoder* decoder_of_vendor(GpuVendor vendor) {
    // GpuVendor::none matches vendor-neutral backends (software/vulkan/vvdec), not a hardware vendor.
    if (vendor == GpuVendor::none) {
        return nullptr;
    }
    return find_decoder([vendor](const GpuDecoder& decoder) { return decoder.vendor == vendor; });
}

const GpuDecoder* decoder_for_route(std::string_view route) {
    if (route.starts_with(vaapi_prefix)) {
        static constexpr GpuDecoder vaapi{.name = "vaapi", .route = "vaapi", .ffmpeg = {"vaapi", "vaapi", {}, true}};
        return &vaapi;
    }
    if (route.empty()) {
        return nullptr;
    }
    return find_decoder([route](const GpuDecoder& decoder) { return decoder.route == route; });
}

bool FfmpegAcceleration::supports(std::string_view codec) const {
    return std::ranges::find(codecs, codec) != codecs.end();
}

std::string_view GpuDecoder::label() const {
    switch (vendor) {
    case GpuVendor::nvidia: return "NVIDIA GPU";
    case GpuVendor::intel: return "Intel GPU";
    case GpuVendor::amd: return "AMD GPU";
    default:
        if (name == "vaapi") return "GPU (VA-API)";
        if (name == apple_decoder) return "Apple GPU";
        if (name == vulkan_decoder) return "GPU (Vulkan)";
        return route;
    }
}

std::optional<GpuVendor> gpu_vendor_named(std::string_view word) {
    const GpuDecoder& decoder = gpu_decoder(word);
    return decoder.vendor == GpuVendor::none ? std::nullopt : std::optional(decoder.vendor);
}

std::vector<std::string> gpu_maker_words() {
    std::vector<std::string> words;
    for (const GpuDecoder& decoder : decoders) {
        if (decoder.vendor != GpuVendor::none) {
            words.emplace_back(decoder.name);
        }
    }
    return words;
}

bool has_capability(const GpuDecoder& decoder, Capability capability) {
    switch (capability) {  // omit default so -Wswitch catches unhandled Capability values
    case Capability::decodes_in_app: return !decoder.library.empty();
    case Capability::hands_over: return decoder.hand_over != HandOver::never;
    case Capability::scales_in_two_steps: return decoder.scales_in_two_steps;
    case Capability::takes_other_chroma: return decoder.takes_other_chroma;
    case Capability::feeds_two_libraries: return decoder.feeds_two_libraries;
    }
    return false;
}

std::span<const GpuDecoder> gpu_decoders() { return decoders; }

bool libvmaf_cuda_takes(std::string_view decoder) {
    return gpu_decoder(decoder).cuda_copies || decoder == software_decoder || decoder == vulkan_decoder;
}

bool copies_into_known_memory(std::string_view decoder) {
    return gpu_decoder(decoder).cuda_copies || decoder == vulkan_decoder;
}

}  // namespace vml
