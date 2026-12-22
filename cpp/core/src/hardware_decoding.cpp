#include "vml/hardware_decoding.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <map>
#include <mutex>
#include <regex>
#include <system_error>
#include <utility>

#include "decode_plan_parts.h"
#include "vml/app_log.h"
#include "vml/film_grain_detect.h"
#include "vml/film_grain_scoring.h"
#include "vml/geometry.h"
#include "vml/gpu_checks.h"
#include "vml/gpu_decoders.h"
#include "vml/isolated.h"
#include "vml/platform/process.h"
#include "vml/append.h"
#include "vml/decoding_trust.h"
#include "vml/gpu_choice.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"
#include "vml/size_changes.h"
#include "vml/vmaf_cuda.h"

#ifdef __APPLE__
#include <VideoToolbox/VideoToolbox.h>
#endif

namespace vml {

namespace {

std::optional<std::string> preferred_hwaccel(GpuVendor vendor) {
    const GpuDecoder* decoder = decoder_of_vendor(vendor);
    return decoder ? std::optional(std::string(decoder->hwaccel)) : std::nullopt;
}

// Record the codecs and ProRes profiles supported by VideoToolbox on this Mac.
// Registers supplemental VP9/AV1 decoders first (matching libavcodec and NativeDevice::gpu_decoders).
void probe_video_toolbox([[maybe_unused]] DecodingCapabilities& capabilities) {
#ifdef __APPLE__
    auto& codecs = capabilities.videotoolbox_codecs;
    VTRegisterSupplementalVideoDecoderIfAvailable(kCMVideoCodecType_VP9);
    VTRegisterSupplementalVideoDecoderIfAvailable(kCMVideoCodecType_AV1);
    const std::array<std::pair<CMVideoCodecType, const char*>, 5> known{{
        {kCMVideoCodecType_H264, "h264"},
        {kCMVideoCodecType_HEVC, "hevc"},
        {kCMVideoCodecType_VP9, "vp9"},
        {kCMVideoCodecType_AV1, "av1"},
        {kCMVideoCodecType_MPEG2Video, "mpeg2video"},
    }};
    for (const auto& [type, name] : known) {
        if (VTIsHardwareDecodeSupported(type)) {
            codecs.insert(name);
        }
    }
    const std::array<CMVideoCodecType, 4> prores{
        kCMVideoCodecType_AppleProRes422Proxy, kCMVideoCodecType_AppleProRes422LT, kCMVideoCodecType_AppleProRes422,
        kCMVideoCodecType_AppleProRes422HQ};
    if (std::all_of(prores.begin(), prores.end(), VTIsHardwareDecodeSupported)) {
        codecs.insert("prores");
    }
    capabilities.videotoolbox_prores_4444 = VTIsHardwareDecodeSupported(kCMVideoCodecType_AppleProRes4444);
    capabilities.videotoolbox_prores_xq = VTIsHardwareDecodeSupported(kCMVideoCodecType_AppleProRes4444XQ);
#endif
}

// True if FFmpeg supports `hwaccel` for `codec` (also checking queried D3D11VA profiles when available).
bool decodes(const DecodingCapabilities& capabilities, const std::optional<std::string>& hwaccel,
             const std::string& codec) {
    if (!hwaccel || !capabilities.hwaccels.contains(*hwaccel)) {
        return false;
    }
    if (*hwaccel == "d3d11va" && capabilities.d3d11va_codecs && !capabilities.d3d11va_codecs->contains(codec)) {
        return false;
    }
    const GpuDecoder* decoder = decoder_of_hwaccel(*hwaccel);
    return decoder && std::find(decoder->hwaccel_codecs.begin(), decoder->hwaccel_codecs.end(), codec) !=
                          decoder->hwaccel_codecs.end();
}

// Selects an FFmpeg -hwaccel for `codec_name` on `vendor` (or nullopt for software decoding).
std::optional<std::string> pick_hwaccel(const DecodingCapabilities& capabilities, GpuVendor vendor,
                                        const std::string& codec_name, MacGpuDecoding mac) {
    const std::string codec = ascii_lower(codec_name);
    if (vendor == GpuVendor::none) {
        return std::nullopt;
    }
    if (mac == MacGpuDecoding::on && capabilities.hwaccels.contains("videotoolbox") &&
        capabilities.videotoolbox_codecs.contains(codec)) {
        return "videotoolbox";
    }
    if (vendor == GpuVendor::automatic) {
        for (const GpuVendor found : capabilities.vendors) {
            if (const std::optional<std::string> candidate = preferred_hwaccel(found);
                decodes(capabilities, candidate, codec)) {
                return candidate;
            }
        }
        return std::nullopt;
    }
    const std::optional<std::string> candidate = preferred_hwaccel(vendor);
    return decodes(capabilities, candidate, codec) ? candidate : std::nullopt;
}

// Both the in-app decoder and the FFmpeg fallback read a 16-bit VideoToolbox surface.
bool prores_4444_format(const std::string& format) {
    return format == "yuv444p12le" || format == "yuva444p12le";
}

bool is_prores_4444(const VideoInfo& video) {
    return ascii_lower(video.codec_name) == "prores" && prores_4444_format(ascii_lower(video.pix_fmt)) &&
           !is_odd_size(video.width, video.height) && !video.marked_interlaced() &&
           (video.profile == "4444" || video.profile == "XQ");
}

// Even-sized 10-bit 4:2:2 with a known profile tag (VideoToolbox or FFmpeg Vulkan).
bool is_prores_422(const VideoInfo& video) {
    return ascii_lower(video.codec_name) == "prores" && ascii_lower(video.pix_fmt) == "yuv422p10le" &&
           !is_odd_size(video.width, video.height) && frames_parts::prores_tag(video.profile) != 0;
}

}  // namespace

int bit_depth(const std::string& pix_fmt) {
    const std::string name = ascii_lower(pix_fmt);
    if (name.empty()) {
        return 8;
    }
    // Semi-planar and packed high-bit-depth formats (e.g. "p010" = 10 significant bits in 16-bit containers).
    constexpr std::array<std::pair<const char*, int>, 14> surfaces{
        {{"p016", 16}, {"p012", 12}, {"p010", 10}, {"p210", 10}, {"p212", 12}, {"p216", 16}, {"p410", 10},
         {"p412", 12}, {"p416", 16}, {"y210", 10}, {"y212", 12}, {"y216", 16}, {"rgb48", 16}, {"bgr48", 16}}};
    for (const auto& [prefix, depth] : surfaces) {
        if (name.starts_with(prefix)) {
            return depth;
        }
    }
    if (name.starts_with("rgba64") || name.starts_with("bgra64")) {
        return 16;
    }
    // Match bit depth digits after planar 'p' (yuv420p10le) or gray/ya prefix; avoids misreading nv12/rgb24.
    static const std::regex planar(R"(p(\d{1,2})(?:le|be)?$)");
    static const std::regex gray(R"(^(?:gray|ya)(\d{1,2})(?:le|be)?$)");
    std::smatch match;
    if (std::regex_search(name, match, planar) || std::regex_search(name, match, gray)) {
        return std::stoi(match[1].str());
    }
    return 8;
}

std::string analysis_pix_fmt(const std::vector<std::string>& pix_fmts) {
    int depth = 8;
    for (const std::string& format : pix_fmts) {
        depth = std::max(depth, bit_depth(format));
    }
    if (depth <= 8) {
        return "yuv420p";
    }
    // libvmaf supports up to 12 bits; clamp deeper formats to 12.
    return depth <= 10 ? "yuv420p10le" : "yuv420p12le";
}

std::string hw_native_format(const std::string& pix_fmt) {
    if (prores_4444_format(ascii_lower(pix_fmt))) {
        return ascii_lower(pix_fmt) == "yuva444p12le" ? "ayuv64le" : "p416le";
    }
    return bit_depth(pix_fmt) > 8 ? "p010le" : "nv12";
}

namespace {

// Human-readable label for a video's decoder ("NVIDIA GPU", "CPU", etc.).
std::string decoder_label(const std::optional<std::string>& hwaccel) {
    if (!hwaccel) {
        return "CPU";
    }
    const GpuDecoder* decoder = decoder_of_hwaccel(*hwaccel);
    if (decoder == nullptr) {
        return *hwaccel;
    }
    switch (decoder->vendor) {
    case GpuVendor::nvidia:
        return "NVIDIA GPU";
    case GpuVendor::intel:
        return "Intel GPU";
    case GpuVendor::amd:
        return "AMD GPU";
    default:  // Apple and Vulkan entries have no PCI GpuVendor (gpu_decoders.h).
        return decoder->name == apple_decoder    ? "Apple GPU"
               : decoder->name == vulkan_decoder ? "GPU (Vulkan)"
                                                 : *hwaccel;
    }
}

}  // namespace

std::string HardwareDecoding::describe() const {
    if (!uses_gpu()) {
        return "off";
    }
    return "source " + decoder_label(source) + ", test " + decoder_label(distorted);
}

namespace {

const app_log::Logger logger("vml.hardware_decoding");

// Per-vendor decoder probe result: supported non-4:2:0 formats and NVIDIA 10-bit H.264 support.
struct DecoderAnswer {
    std::set<std::string> other_chroma;
    std::optional<bool> h264_10bit;
};

void log_answer(const std::string& decoder, const DecoderAnswer& answer) {
    if (answer.h264_10bit) {
        logger.info(decoder + (*answer.h264_10bit
                                   ? " decodes H.264 at 10 bits (the RTX 50 series): it takes H.264 deeper than 8 bits "
                                     "and in a lossless 4:4:4 profile too"
                                   : " does not decode H.264 at 10 bits (an RTX 50 series' does): any H.264 deeper than "
                                     "8 bits or in a lossless 4:4:4 profile is decoded in software, other H.264 on it"));
    }
    logger.info(decoder + (answer.other_chroma.empty()
                               ? " takes 4:2:0 video alone: the CPU decodes 4:2:2 and 4:4:4"
                               : " takes 4:2:2 or 4:4:4 video too: " + join(answer.other_chroma, ", ")));
}

// Runs a decoder's capability probe once per process in an isolated child; cancellations are not cached.
DecoderAnswer ask_decoder(const GpuDecoder& decoder) {
    struct Asked {
        std::mutex mutex;  // Serializes concurrent callers waiting for the first probe.
        bool done = false;
        DecoderAnswer answer;
    };
    static std::mutex finding;
    static std::map<std::string_view, Asked> by_name;
    Asked& asked = [&]() -> Asked& {
        const std::lock_guard lock(finding);
        return by_name[decoder.name];
    }();
    const std::lock_guard lock(asked.mutex);
    if (asked.done || !isolation_program()) {
        return asked.answer;
    }
    const std::string name = "The " + decoder_label(std::string(decoder.hwaccel)) + "'s decoder";
    try {
        // Cached on disk alongside other GPU checks until the GPU or driver changes.
        const nlohmann::json said =
            run_gpu_check(decoder.probe, name + " probe", nlohmann::json::object(), gpu_probes_token());
        DecoderAnswer answer{said.at("other_chroma").get<std::set<std::string>>(), std::nullopt};
        if (said.contains("h264_10bit")) {
            answer.h264_10bit = said["h264_10bit"].get<bool>();
        }
        log_answer(name, answer);
        asked.answer = std::move(answer);
    } catch (const Cancelled&) {
        return {};
    } catch (const std::exception& error) {
        logger.info(name + " could not be asked what it takes (" + error.what() +
                    "): the CPU decodes 4:2:2 and 4:4:4, and any other video only some of this maker's GPUs take");
    }
    asked.done = true;
    return asked.answer;
}

// Probes whether FFmpeg's Vulkan ProRes decoder is available on this GPU (cached once per process).
bool ask_vulkan_decodes_prores() {
    static std::mutex mutex;
    static bool asked = false;
    static bool answer = false;
    const std::lock_guard lock(mutex);
    if (asked || !isolation_program()) {
        return answer;
    }
    try {
        answer = run_gpu_check("vulkan-prores-probe", "the GPU's ProRes decoder probe", nlohmann::json::object(),
                               gpu_probes_token())
                     .at("decodes")
                     .get<bool>();
        logger.info(answer ? "ProRes 422 is decoded on the GPU (FFmpeg's Vulkan decoder)"
                           : "ProRes is decoded on the CPU: its GPU decoder is used on graphics cards whose Vulkan runs it");
    } catch (const Cancelled&) {
        return false;
    } catch (const std::exception& error) {
        logger.info(std::string("ProRes is decoded on the CPU: the GPU could not be asked whether it decodes it (") +
                    error.what() + ")");
    }
    asked = true;
    return answer;
}

}  // namespace

namespace {

// Adapter override set by use_d3d11va_adapter() before worker threads start.
std::optional<unsigned> d3d11va_device;

bool is_amd(unsigned vendor_id) {
    return std::find(std::begin(platform::amd_pci_vendors), std::end(platform::amd_pci_vendors), vendor_id) !=
           std::end(platform::amd_pci_vendors);
}

// Returns the DirectX adapter matching the user's chosen GPU, if any.
std::optional<platform::GpuAdapter> chosen_adapter(const std::vector<platform::GpuAdapter>& adapters) {
    const std::optional<std::string> chosen = chosen_gpu();
    if (!chosen) {
        return std::nullopt;
    }
    std::vector<std::string> names;
    for (const platform::GpuAdapter& adapter : adapters) {
        names.push_back(adapter.name);
    }
    const std::optional<std::size_t> found = chosen_among(names, *chosen);
    return found ? std::optional(adapters[*found]) : std::nullopt;
}

}  // namespace

DecodingCapabilities DecodingCapabilities::detect(const std::string& ffmpeg) {
    DecodingCapabilities capabilities;
    capabilities.vendors = detected_gpu_vendors();
    // Run decoder probes concurrently while FFmpeg enumerates -hwaccels.
    std::map<std::string, std::future<DecoderAnswer>> asked;  // Keyed by -hwaccel name.
    for (const GpuDecoder& decoder : gpu_decoders()) {
        if (decoder.probe.empty() ||
            std::ranges::find(capabilities.vendors, decoder.vendor) == capabilities.vendors.end()) {
            continue;
        }
        try {
            asked.emplace(decoder.hwaccel, std::async(std::launch::async, ask_decoder, std::cref(decoder)));
        } catch (const std::system_error&) {
            // Thread creation failed; leave capabilities unknown.
        }
    }
    // Also probe Vulkan ProRes decoding when any GPU is present.
    std::future<bool> vulkan_prores;
    if (std::ranges::any_of(capabilities.vendors, [](GpuVendor vendor) { return vendor != GpuVendor::none; })) {
        try {
            vulkan_prores = std::async(std::launch::async, ask_vulkan_decodes_prores);
        } catch (const std::system_error&) {
            // Thread creation failed; leave ProRes on CPU.
        }
    }
    // Query D3D11VA codec profiles concurrently when an AMD GPU is present (overlaps with slower FFmpeg -hwaccels).
    std::future<std::optional<std::set<std::string>>> d3d11va;
    if (std::find(capabilities.vendors.begin(), capabilities.vendors.end(), GpuVendor::amd) !=
        capabilities.vendors.end()) {
        try {
            d3d11va = std::async(std::launch::async, [] { return platform::d3d11va_codecs(d3d11va_device); });
        } catch (const std::system_error&) {
            // Thread creation failed; leave D3D11VA profiles unknown.
        }
    }
    try {
        const platform::ProcessOutput output =
            platform::run_program({ffmpeg, "-hide_banner", "-hwaccels"}, std::chrono::seconds(30));
        if (output.timed_out) {
            logger.warning("FFmpeg took too long to name its hardware decoders: this run decodes on the CPU");
            capabilities.hwaccels_said = false;
        }
        // Parse method names listed one per line after "Hardware acceleration methods:".
        bool listing = false;
        for (const std::string_view listed : python_splitlines(output.standard_output)) {
            const std::string line(python_strip(listed));
            if (ascii_lower(line).starts_with("hardware acceleration methods")) {
                listing = true;
            } else if (listing && !line.empty()) {
                capabilities.hwaccels.insert(line);
            }
        }
    } catch (const platform::ProcessError&) {
        // FFmpeg could not run; assume no hardware decoding.
    }
    if (d3d11va.valid()) {
        std::optional<std::set<std::string>> codecs;
        try {
            codecs = d3d11va.get();
        } catch (const std::exception&) {
            // Query failed; leave profiles unknown.
        }
        if (capabilities.hwaccels.contains("d3d11va")) {
            capabilities.d3d11va_codecs = std::move(codecs);
        }
    }
    for (auto& [hwaccel, answer] : asked) {
        DecoderAnswer says = answer.get();
        if (says.h264_10bit) {
            capabilities.nvidia_decodes_10bit_h264 = says.h264_10bit;
        }
        if (!says.other_chroma.empty()) {
            capabilities.other_chroma[hwaccel] = std::move(says.other_chroma);
        }
    }
    if (vulkan_prores.valid()) {
        capabilities.vulkan_prores = vulkan_prores.get();
    }
    probe_video_toolbox(capabilities);
    if (capabilities.videotoolbox_codecs.contains("hevc")) {
        // All Apple Silicon GPUs (M1+) support 8/10-bit 4:2:2 and 4:4:4 HEVC; VideoToolbox falls back to CPU if not.
        capabilities.other_chroma["videotoolbox"] = {"hevc yuv422p", "hevc yuv422p10le", "hevc yuv444p",
                                                     "hevc yuv444p10le"};
    }
    return capabilities;
}

namespace {

// Cache for DecodingCapabilities::remembered(). Uses two mutexes so forget_remembered() on the UI thread
// never blocks on FFmpeg; `forgotten` prevents a stale in-flight detect() from repopulating the cache.
std::mutex asking;
std::mutex kept_mutex;
std::map<std::string, DecodingCapabilities> kept;
std::uint64_t forgotten = 0;

}  // namespace

DecodingCapabilities DecodingCapabilities::remembered(const std::string& ffmpeg) {
    // Serialize detection so concurrent callers share one probe instead of spawning duplicate FFmpeg processes.
    const std::lock_guard ask(asking);
    std::uint64_t asked_after = 0;
    {
        const std::lock_guard lock(kept_mutex);
        if (const auto found = kept.find(ffmpeg); found != kept.end()) {
            return found->second;
        }
        asked_after = forgotten;
    }
    DecodingCapabilities capabilities = detect(ffmpeg);
    if (capabilities.hwaccels_said) {  // Do not cache if FFmpeg timed out.
        const std::lock_guard lock(kept_mutex);
        if (forgotten == asked_after) {
            kept.try_emplace(ffmpeg, capabilities);
        }
    }
    return capabilities;
}

void DecodingCapabilities::forget_remembered() {
    const std::lock_guard lock(kept_mutex);
    kept.clear();
    ++forgotten;
}

std::vector<GpuVendor> detected_gpu_vendors() {
    std::vector<GpuVendor> present;
    for (const unsigned id : platform::gpu_vendor_ids()) {
        present.push_back(vendor_of_pci_id(id));
    }
    std::vector<GpuVendor> vendors;
    for (const GpuVendor vendor : {GpuVendor::nvidia, GpuVendor::intel, GpuVendor::amd}) {
        if (std::find(present.begin(), present.end(), vendor) != present.end()) {
            vendors.push_back(vendor);
        }
    }
    if (const std::optional<platform::GpuAdapter> chosen = chosen_adapter(platform::gpu_adapters())) {
        const auto found = std::find(vendors.begin(), vendors.end(), vendor_of_pci_id(chosen->vendor_id));
        if (found != vendors.end()) {
            std::rotate(vendors.begin(), found, found + 1);
        }
    }
    return vendors;
}

std::optional<unsigned> d3d11va_adapter() {
    const std::vector<platform::GpuAdapter> adapters = platform::gpu_adapters();
    // Also honor an explicitly chosen Intel GPU so seek_safe_decoder() does not land on another vendor's adapter.
    if (const std::optional<platform::GpuAdapter> chosen = chosen_adapter(adapters);
        chosen && (is_amd(chosen->vendor_id) || vendor_of_pci_id(chosen->vendor_id) == GpuVendor::intel)) {
        return chosen->index;
    }
    for (const platform::GpuAdapter& adapter : adapters) {
        if (is_amd(adapter.vendor_id)) {
            return adapter.index;
        }
    }
    return std::nullopt;
}

bool downloads_from_gpu(const std::string& pix_fmt, int width, int height) {
    // NVIDIA hardware decoders pad odd-sized videos and misalign chroma by a row; keep odd sizes on CPU.
    if (is_odd_size(width, height)) {
        return false;
    }
    const std::string name = ascii_lower(pix_fmt);
    if (name.empty()) {
        return true;  // Unknown format: allow trying GPU decode.
    }
    // Only 8-bit and 10-bit 4:2:0 (NV12/P010) download cleanly from GPU surfaces.
    return name == "nv12" || name == "p010le" || name == "p010be" ||
           ((name.starts_with("yuv420p") || name.starts_with("yuvj420p")) && bit_depth(name) <= 10);
}

bool gpu_decodes_exactly(const std::string& codec) {
    // MPEG-2 and MPEG-4 Part 2 IDCTs are not bit-exact across hardware decoders (observed 37-64 dB PSNR vs FFmpeg).
    // Newer codecs use exact integer transforms.
    const std::string name = ascii_lower(codec);
    return name != "mpeg2video" && name != "mpeg4";
}

void warm_video_toolbox() {
#ifdef __APPLE__
    static std::once_flag once;
    std::call_once(once, [] {
        // Minimal 64x64 constrained-baseline H.264 SPS/PPS to trigger hardware VideoToolbox initialization.
        static constexpr std::array<std::uint8_t, 7> sps{0x67, 0x42, 0x40, 0x1e, 0xda, 0x10, 0x99};
        static constexpr std::array<std::uint8_t, 4> pps{0x68, 0xce, 0x3c, 0x80};
        const std::array<const std::uint8_t*, 2> sets{sps.data(), pps.data()};
        const std::array<std::size_t, 2> sizes{sps.size(), pps.size()};
        CMVideoFormatDescriptionRef format = nullptr;
        if (CMVideoFormatDescriptionCreateFromH264ParameterSets(kCFAllocatorDefault, sets.size(), sets.data(),
                                                                sizes.data(), 4, &format) != noErr) {
            return;
        }
        CFMutableDictionaryRef specification = CFDictionaryCreateMutable(
            kCFAllocatorDefault, 1, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
        if (specification != nullptr) {
            // Require the hardware decoder so we warm up the actual hardware path.
            CFDictionarySetValue(specification, kVTVideoDecoderSpecification_RequireHardwareAcceleratedVideoDecoder,
                                 kCFBooleanTrue);
            VTDecompressionSessionRef session = nullptr;
            if (VTDecompressionSessionCreate(kCFAllocatorDefault, format, specification, nullptr, nullptr,
                                             &session) == noErr) {
                VTDecompressionSessionInvalidate(session);
                CFRelease(session);
            }
            CFRelease(specification);
        }
        CFRelease(format);
    });
#endif
}

std::optional<std::string> pick_decode(const DecodingCapabilities& capabilities, GpuVendor vendor,
                                       const std::string& codec, const std::string& pix_fmt, int width, int height,
                                       MacGpuDecoding mac) {
    if (!downloads_from_gpu(pix_fmt, width, height) || !gpu_decodes_exactly(codec)) {
        return std::nullopt;
    }
    std::optional<std::string> hwaccel = pick_hwaccel(capabilities, vendor, codec, mac);
    // Only NVIDIA RTX 50-series GPUs decode >8-bit H.264 in hardware; others fail or fall back to CPU.
    if (ascii_lower(codec) == "h264" && !pix_fmt.empty() && bit_depth(pix_fmt) > 8 &&
        !(hwaccel == "cuda" && capabilities.nvidia_decodes_10bit_h264 == true)) {
        return std::nullopt;
    }
    return hwaccel;
}

bool h264_444_profile(const VideoInfo& video) {
    return ascii_lower(video.codec_name) == "h264" && video.profile.find("4:4:4") != std::string::npos;
}

bool h264_profile_unknown(const VideoInfo& video) {
    return ascii_lower(video.codec_name) == "h264" && video.profile.empty();
}

bool take_read_details(VideoInfo& saved, const VideoInfo& read) {
    // Different path or codec means the file changed; do not merge stale metadata.
    if (saved.path != read.path || saved.codec_name != read.codec_name) {
        return false;
    }
    const bool changed = (saved.profile.empty() && !read.profile.empty()) ||
                         saved.file_start_seconds != read.file_start_seconds ||
                         saved.start_offset != read.start_offset || saved.lead_in != read.lead_in ||
                         saved.format_name != read.format_name || (read.monochrome_h264 && !saved.monochrome_h264) ||
                         (read.vvc_palette && !saved.vvc_palette);
    if (saved.profile.empty()) {
        saved.profile = read.profile;
    }
    saved.start_offset = read.start_offset;
    saved.file_start_seconds = read.file_start_seconds;
    saved.lead_in = read.lead_in;
    saved.format_name = read.format_name;
    // Latch true once detected: subsequent probes that skip stream scanning report false.
    saved.monochrome_h264 = saved.monochrome_h264 || read.monochrome_h264;
    saved.vvc_palette = saved.vvc_palette || read.vvc_palette;
    return changed;
}

namespace {

// True when H.274 or AFGS1 grain synthesis is requested (no GPU decoder synthesizes these).
bool no_gpu_decoder_adds(const FilmGrainScoring& grain) {
    return grain.scoring == GrainScoring::with &&
           (grain.kinds & (film_grain_h274 | film_grain_h274_model_1 | film_grain_afgs1)) != 0;
}

// True for AV1 scored without grain on AMD D3D11VA: the in-app AMD decoders always synthesize AV1 grain.
bool apps_amd_decoders_add_av1_grain(const VideoInfo& video, const std::string& hwaccel) {
    const FilmGrainScoring grain = effective_film_grain(video);
    return hwaccel == "d3d11va" && grain.scoring == GrainScoring::without && (grain.kinds & film_grain_av1) != 0;
}

}  // namespace

bool grain_needs_software_decoding(const VideoInfo& video, const std::string& hwaccel) {
    const FilmGrainScoring grain = effective_film_grain(video);
    if (no_gpu_decoder_adds(grain)) {
        return true;
    }
    // Unknown AV1 grain status on macOS: decode with dav1d rather than risking VideoToolbox grain differences.
    if (hwaccel == "videotoolbox" && ascii_lower(video.codec_name) == "av1" && !video.film_grain) {
        return true;
    }
    if ((grain.kinds & film_grain_av1) == 0 || grain.scoring == GrainScoring::none) {
        return false;
    }
    return hwaccel == "videotoolbox";
}

namespace {

// Normalizes 8/10-bit 4:2:2 and 4:4:4 pixel formats for DecodingCapabilities::other_chroma lookup.
std::optional<std::string> other_chroma_format(const VideoInfo& video) {
    std::string format = ascii_lower(video.pix_fmt);
    if (format.starts_with("yuvj")) {
        format.erase(3, 1);
    }
    static const std::set<std::string, std::less<>> formats{"yuv422p", "yuv422p10le", "yuv444p", "yuv444p10le"};
    return formats.contains(format) ? std::optional(format) : std::nullopt;
}

// VideoToolbox on Apple Silicon rejects interlaced H.264.
bool interlaced_h264(const VideoInfo& video) {
    return ascii_lower(video.codec_name) == "h264" && video.marked_interlaced();
}

// pick_decode() for 4:2:2 / 4:4:4 formats (decoded in-app only; excludes H.264 4:4:4/unknown profiles).
std::optional<std::string> pick_other_chroma(const DecodingCapabilities& capabilities, GpuVendor vendor,
                                             const VideoInfo& video, const std::string& format, MacGpuDecoding mac) {
    if (mac == MacGpuDecoding::off || is_odd_size(video.width, video.height) || video.marked_interlaced() ||
        h264_444_profile(video) || h264_profile_unknown(video)) {
        return std::nullopt;
    }
    const std::optional<std::string> hwaccel =
        pick_hwaccel(capabilities, vendor, video.codec_name, MacGpuDecoding::on);
    const auto takes = hwaccel ? capabilities.other_chroma.find(*hwaccel) : capabilities.other_chroma.end();
    const bool taken = takes != capabilities.other_chroma.end() &&
                       takes->second.contains(ascii_lower(video.codec_name) + " " + format);
    return taken && !grain_needs_software_decoding(video, *hwaccel) ? hwaccel : std::nullopt;
}

}  // namespace

std::optional<std::string> pick_decode(const DecodingCapabilities& capabilities, GpuVendor vendor,
                                       const VideoInfo& video, MacGpuDecoding mac) {
    if (is_prores_4444(video)) {
        const bool supported = video.profile == "4444" ? capabilities.videotoolbox_prores_4444
                                                        : capabilities.videotoolbox_prores_xq;
        if (supported && mac == MacGpuDecoding::on && vendor != GpuVendor::none &&
            capabilities.hwaccels.contains("videotoolbox")) {
            return "videotoolbox";
        }
        return std::nullopt;
    }
    if (is_prores_422(video)) {
        if (mac == MacGpuDecoding::off || vendor == GpuVendor::none) {  // MacGpuDecoding::off means FFmpeg decodes it.
            return std::nullopt;
        }
        if (capabilities.vulkan_prores) {
            return std::string(vulkan_prores_hwaccel);
        }
        // Otherwise VideoToolbox only.
        return pick_hwaccel(capabilities, vendor, video.codec_name, MacGpuDecoding::on);
    }
    if (const std::optional<std::string> format = other_chroma_format(video)) {
        return pick_other_chroma(capabilities, vendor, video, *format, mac);
    }
    std::optional<std::string> hwaccel =
        pick_decode(capabilities, vendor, video.codec_name, video.pix_fmt, video.width, video.height, mac);
    if (hwaccel &&
        (grain_needs_software_decoding(video, *hwaccel) || apps_amd_decoders_add_av1_grain(video, *hwaccel))) {
        return std::nullopt;
    }
    // Only Apple and NVIDIA RTX 50-series decode H.264 High 4:4:4 lossless profiles accurately;
    // unknown profiles (e.g. pre-v2.3 saved runs) are treated conservatively as potentially lossless.
    if (hwaccel && (h264_444_profile(video) || h264_profile_unknown(video)) && hwaccel != "videotoolbox" &&
        !(hwaccel == "cuda" && capabilities.nvidia_decodes_10bit_h264 == true)) {
        return std::nullopt;
    }
    if (video.monochrome_h264 || (hwaccel == "videotoolbox" && interlaced_h264(video))) {
        return std::nullopt;
    }
    return hwaccel;
}

// Fallback explanation when no specific software-decoding rule applies.
static std::string no_decoder_here(const VideoInfo& info) {
    return "no GPU decoder here for " + info.codec_name + (other_chroma_format(info) ? " in " + info.pix_fmt : "");
}

// macOS-specific software-decoding reasons for software_decoding_rule().
static std::optional<std::string> macs_rule([[maybe_unused]] const VideoInfo& info) {
#ifdef __APPLE__
    if (ascii_lower(info.codec_name) == "av1" && !info.film_grain) {
        return "its film grain is not known, and Apple's decoder may leave it out";
    }
    if (interlaced_h264(info)) {
        return "it is interlaced H.264, which the Mac's GPU decoder does not take";
    }
#endif
    return std::nullopt;
}

std::optional<std::string> software_decoding_rule(const VideoInfo& info, bool gpu_decode) {
    if (!gpu_decode) {
        return "GPU decoding is off";
    }
    if (info.scaled_to) {
        return what_changes(info);
    }
    if (is_prores_422(info) || is_prores_4444(info)) {
        return std::nullopt;
    }
    if (other_chroma_format(info) && !is_odd_size(info.width, info.height)) {
        // Supported 4:2:2 / 4:4:4 codecs are checked against the GPU's probed list (no_decoder_here).
        if (info.marked_interlaced()) {
            return "it is interlaced " + info.pix_fmt;
        }
        return std::nullopt;
    }
    if (!downloads_from_gpu(info.pix_fmt, info.width, info.height)) {
        return "GPU decoding takes 8 or 10 bits and an even size, not " + info.pix_fmt + " at " +
               std::to_string(info.width) + "x" + std::to_string(info.height);
    }
    if (!gpu_decodes_exactly(info.codec_name)) {
        return "the GPUs decode " + info.codec_name + " to other pictures than FFmpeg's";
    }
    // General rules matching pick_decode() (kept hardware-agnostic so they hold even without a GPU).
    if (ascii_lower(info.codec_name) == "h264" && bit_depth(info.pix_fmt) > 8) {
#ifdef __APPLE__
        return "the Mac's GPU decoder (VideoToolbox) does not decode H.264 deeper than 8 bits";
#else
        return "only NVIDIA's GPUs (the RTX 50 series) decode H.264 deeper than 8 bits";
#endif
    }
    if (info.monochrome_h264) {
        // Rejected on all GPU vendors (only NVIDIA was measured, leaving chroma unset).
        return "it is monochrome H.264: GPU decoders are not known to give its gray chroma (an RTX 5090's leaves it "
               "unset)";
    }
    if (h264_444_profile(info)) {
        return "only Apple's GPUs and NVIDIA's of the RTX 50 series decode H.264's " + info.profile +
               " profile exactly";
    }
    if (h264_profile_unknown(info)) {
        return "its H.264 profile is not known (a run saved before 2.3) and may be a lossless 4:4:4 one, which only "
               "Apple's GPUs and NVIDIA's of the RTX 50 series decode exactly";
    }
    const FilmGrainScoring grain = effective_film_grain(info);
    if (no_gpu_decoder_adds(grain)) {
        return "it is scored with its film grain, which GPU decoders do not add";
    }
    if (grain.scoring != GrainScoring::none && (grain.kinds & film_grain_av1) != 0) {
        // Keep phrasing hardware-agnostic since no GPU decoder may be present at all.
        return grain.scoring == GrainScoring::without
                   ? "no GPU decoder here for av1 that leaves its film grain out (AMD's and Apple's cannot)"
                   : "no GPU decoder here for av1 known to add its film grain (Apple's is not)";
    }
    return macs_rule(info);
}

std::string software_decoding_reason(const VideoInfo& info, bool gpu_decode) {
    return software_decoding_rule(info, gpu_decode).value_or(no_decoder_here(info));
}

SoftwareDecodingWhy software_decoding_why(const std::optional<HardwareDecoding>& plan, const VideoInfo& source,
                                          const VideoInfo& distorted, bool gpu_decode,
                                          const std::optional<std::string>& gpu_decoding_failure) {
    const auto why = [&](const std::optional<std::string>& decoder, const VideoInfo& video) -> std::string {
        if (decoder) {
            return {};
        }
        // VVC is never in HardwareDecoding; vvdec-vulkan is tracked separately, otherwise CPU VVdeC is used.
        if (ascii_lower(video.codec_name) == "vvc") {
            return "VVdeC decodes it on the CPU";
        }
        if (std::optional<std::string> rule = software_decoding_rule(video, gpu_decode)) {
            return *rule;
        }
        if (is_prores_422(video) && vulkan_prores_turned_off()) {
            return "the GPU's ProRes decoder failed in this run";
        }
        if (gpu_decoding_failure) {
            return "the GPU's video decoding failed in this run (" + *gpu_decoding_failure + ")";
        }
        return no_decoder_here(video);
    };
    if (!plan) {
        return {};
    }
    return {why(plan->source, source), why(plan->distorted, distorted)};
}

HardwareDecoding plan_hardware_decoding(const DecodingCapabilities& capabilities, GpuVendor vendor,
                                        const VideoInfo& source, const VideoInfo& distorted, MacGpuDecoding mac) {
    // Mid-stream size changes (VideoInfo::scaled_to) stay on CPU: FFmpeg reinitializes filters on GPU surface changes
    // even with -reinit_filter 0.
    const auto pick = [&](const VideoInfo& video) {
        return video.scaled_to ? std::nullopt : pick_decode(capabilities, vendor, video, mac);
    };
    return HardwareDecoding{pick(source), pick(distorted)};
}

std::optional<std::string> ffmpeg_hwaccel(const std::optional<std::string>& hwaccel, const VideoInfo& video) {
    if (hwaccel == "videotoolbox" && is_prores_4444(video)) {
        return hwaccel;
    }
    return downloads_from_gpu(video.pix_fmt, video.width, video.height) ? hwaccel : std::nullopt;
}

std::optional<std::string> seek_safe_decoder(const std::optional<std::string>& gpu_decoder, const VideoInfo& video) {
    if (gpu_decoder != "qsv" || !downloads_from_gpu(video.pix_fmt, video.width, video.height)) {
        return ffmpeg_hwaccel(gpu_decoder, video);
    }
    const GpuDecoder* d3d11va = decoder_of_hwaccel("d3d11va");
    const std::string codec = ascii_lower(video.codec_name);
    const bool decodes =
        d3d11va != nullptr && std::ranges::find(d3d11va->hwaccel_codecs, codec) != d3d11va->hwaccel_codecs.end();
    return decodes ? std::optional<std::string>("d3d11va") : std::nullopt;
}

std::vector<std::string> hwaccel_args(const std::optional<std::string>& hwaccel) {
    if (!hwaccel) {
        return {};
    }
    std::vector<std::string> args;
    if (*hwaccel == "cuda") {
        // CUDA decode does not benefit from FFmpeg frame threads, which waste ~260 MB at 4K.
        args = {"-threads", "1"};
    }
    // Keep frames in GPU memory so the filter graph can download them.
    const GpuDecoder* decoder = decoder_of_hwaccel(*hwaccel);
    const std::string output_format = decoder ? std::string(decoder->output_format) : *hwaccel;
    args.insert(args.end(), {"-hwaccel", *hwaccel, "-hwaccel_output_format", output_format});
    append(args, hwaccel_device_args(*hwaccel));
    return args;
}

void use_d3d11va_adapter(std::optional<unsigned> adapter) { d3d11va_device = adapter; }

std::optional<unsigned> d3d11va_adapter_used() { return d3d11va_device; }

std::vector<std::string> hwaccel_device_args(const std::string& hwaccel) {
    if (hwaccel == "cuda") {
        // Match the user's chosen CUDA device (chosen_cuda_device).
        const std::optional<int> device = chosen_cuda_device();
        return device && *device > 0 ? std::vector<std::string>{"-hwaccel_device", std::to_string(*device)}
                                     : std::vector<std::string>{};
    }
    if (hwaccel != "d3d11va" || !d3d11va_device) {
        return {};
    }
    return {"-hwaccel_device", std::to_string(*d3d11va_device)};
}

}  // namespace vml
