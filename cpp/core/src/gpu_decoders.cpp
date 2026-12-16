#include "vml/gpu_decoders.h"

#include <algorithm>
#include <array>

namespace vml {

namespace {

// The codecs each -hwaccel reliably decodes through FFmpeg's generic hardware
// decoding. MPEG-2 and MPEG-4 Part 2 are decoded in software all the same,
// VideoToolbox's too (gpu_decodes_exactly).
constexpr std::array<std::string_view, 8> cuda_codecs{"h264", "hevc", "vp8", "vp9", "mpeg2video", "mpeg4", "av1", "vc1"};
constexpr std::array<std::string_view, 6> qsv_codecs{"h264", "hevc", "vp8", "vp9", "mpeg2video", "av1"};
constexpr std::array<std::string_view, 6> d3d11va_codecs{"h264", "hevc", "vp9", "mpeg2video", "vc1", "av1"};

// Why each maker's decoder lacks what it lacks (Capability; gpu_frames_test
// checks that every lack has its reason).
constexpr std::string_view two_steps_in_ffmpeg = "a resolution test's two scalings are FFmpeg's, through its pipes";
constexpr std::string_view downloads_unchecked = "not checked that two of its streams can download at the same time";
constexpr std::string_view one_pass_not_run =
    "the two-library test passed (Radeon 780M, M1 Pro), the app's pass with both has not run there yet";
constexpr std::array<Gap, 3> intel_gaps{{
    {Capability::hands_over, GapKind::decided, "keeping its pictures on the GPU was found to bring nothing"},
    {Capability::downloads_at_once, GapKind::todo, downloads_unchecked},
    {Capability::scales_in_two_steps, GapKind::todo, two_steps_in_ffmpeg},
}};
constexpr std::array<Gap, 4> amd_gaps{{
    {Capability::downloads_at_once, GapKind::todo, downloads_unchecked},
    {Capability::scales_in_two_steps, GapKind::todo, two_steps_in_ffmpeg},
    {Capability::feeds_two_libraries, GapKind::todo, one_pass_not_run},
    {Capability::takes_other_chroma, GapKind::hardware, "no AMD decoder of other layouts is known"},
}};
constexpr std::array<Gap, 2> apple_gaps{{
    {Capability::hands_over, GapKind::todo, "its pictures are downloaded: no IOSurface into Vulkan (MoltenVK) yet"},
    {Capability::feeds_two_libraries, GapKind::todo, one_pass_not_run},
}};
constexpr std::array<Gap, 1> vulkan_gaps{{
    {Capability::takes_other_chroma, GapKind::decided, "it decodes ProRes 422 alone"},
}};

constexpr std::array<GpuDecoder, 7> decoders{{
    {.name = nvidia_decoder,
     .vendor = GpuVendor::nvidia,
     .hwaccel = "cuda",
     .output_format = "cuda",
     .hwaccel_codecs = cuda_codecs,
     .ffmpeg_downloads = true,
     .library = "nvdec_frames",
     .hand_over = HandOver::always,
     .cuda_copies = true,
     .streams_share_no_memory = true,
     .scales_in_two_steps = true,
     .feeds_two_libraries = true,
     .takes_other_chroma = true,
     .probe = "nvdec-probe"},
    {.name = intel_decoder,
     .vendor = GpuVendor::intel,
     .hwaccel = "qsv",
     .output_format = "qsv",
     .hwaccel_codecs = qsv_codecs,
     .library = "vpl_frames",
     .feeds_two_libraries = true,
     .takes_other_chroma = true,
     .probe = "vpl-probe",
     .gaps = intel_gaps},
    {.name = amd_decoder,
     .vendor = GpuVendor::amd,
     .hwaccel = "d3d11va",
     .output_format = "d3d11",
     .hwaccel_codecs = d3d11va_codecs,
     .ffmpeg_downloads = true,
     .library = "amf_frames",
     .hand_over = HandOver::when_unscaled,
     .gaps = amd_gaps},
    // VideoToolbox's engine in the software decoder's library (native/videotoolbox_frames.h).
    {.name = apple_decoder,
     .hwaccel = "videotoolbox",
     .output_format = "videotoolbox_vld",
     .ffmpeg_downloads = true,
     .library = "software_frames",
     .streams_share_no_memory = true,
     .scales_in_two_steps = true,
     .takes_other_chroma = true,
     .gaps = apple_gaps},
    // FFmpeg's Vulkan decoder of ProRes 422, in the same library (native/software/vulkan_pictures.h).
    {.name = vulkan_decoder,
     .hwaccel = "vulkan",
     .output_format = "vulkan",
     .library = "software_frames",
     .hand_over = HandOver::when_unscaled,
     .streams_share_no_memory = true,
     .scales_in_two_steps = true,
     .feeds_two_libraries = true,
     .gaps = vulkan_gaps},
    {.name = software_decoder,
     .library = "software_frames",
     .streams_share_no_memory = true,
     .scales_in_two_steps = true,
     .feeds_two_libraries = true},
    {.name = vvdec_decoder,
     .library = "vvdecvk_frames",
     .hand_over = HandOver::when_unscaled,
     .streams_share_no_memory = true},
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
    // Every row without a maker of its own says none: never the answer to it.
    if (vendor == GpuVendor::none) {
        return nullptr;
    }
    return find_decoder([vendor](const GpuDecoder& decoder) { return decoder.vendor == vendor; });
}

const GpuDecoder* decoder_of_hwaccel(std::string_view hwaccel) {
    if (hwaccel.empty()) {
        return nullptr;
    }
    return find_decoder([hwaccel](const GpuDecoder& decoder) { return decoder.hwaccel == hwaccel; });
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
    switch (capability) {  // no default: a Capability without its case fails the macOS build (-Wswitch)
    case Capability::decodes_in_app: return !decoder.library.empty();
    case Capability::hands_over: return decoder.hand_over != HandOver::never;
    case Capability::downloads_at_once: return decoder.streams_share_no_memory;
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
