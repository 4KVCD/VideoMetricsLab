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

// The codecs this Mac's GPU decodes through VideoToolbox, as FFmpeg names
// them; none elsewhere. VP9's and AV1's decoders are supplemental ones, there
// only once registered, as libavcodec registers them before it decodes
// (the same check as Video Compare's, NativeDevice::gpu_decoders). ProRes's
// 4:2:2 where it decodes all four profiles.
std::set<std::string> codecs_this_mac_decodes() {
    std::set<std::string> codecs;
#ifdef __APPLE__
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
#endif
    return codecs;
}

// Whether FFmpeg on this PC has `hwaccel` and it decodes `codec`; D3D11VA's
// only where the GPU offers the codec's decoder profile, when that is known.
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

// The -hwaccel to try for a codec on this GPU maker (or the first one
// found, for "auto"), or nothing for software decoding. On a Mac, for a
// caller that allows it, VideoToolbox's where the GPU decodes the codec.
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

// Whether `video` is ProRes 422 as VideoToolbox and FFmpeg's Vulkan decoder
// decode it for the app: 10-bit 4:2:2, of an even size, its profile known (the
// decoder is told it by its codec tag). Its 4:4:4 has 12 bits, which FFmpeg decodes.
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
    // The semi-planar hardware-surface formats: "p010" means 10 significant
    // bits stored in 16.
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
    // The depth digits come right after the planar "p", at the end of the
    // name (yuv420p10le, gbrp12be), which keeps nv12 and rgb24 from being
    // read as deep; single-plane formats put them after the plane's name.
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
    // libvmaf takes up to 12 bits, so deeper video is compared at 12.
    return depth <= 10 ? "yuv420p10le" : "yuv420p12le";
}

std::string hw_native_format(const std::string& pix_fmt) { return bit_depth(pix_fmt) > 8 ? "p010le" : "nv12"; }

namespace {

// What decodes one video, as a person reads it: the maker of the GPU whose
// -hwaccel it is, "CPU" for software decoding, and a -hwaccel the decoder
// table does not know (one a helper process was handed) as it is.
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
    default:  // Apple's and Vulkan's rows have no GpuVendor (gpu_decoders.h)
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

// What a maker's decoder says of itself: its part of DecodingCapabilities::other_chroma, and NVIDIA's of
// nvidia_decodes_10bit_h264.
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

// The answer of `decoder`, a row with a probe, asked in a process of its own (it loads the GPU's driver), once in this
// process: it does not change while the process runs. Nothing where there is no program to ask in, or the probe failed;
// a cancelled probe is asked again.
DecoderAnswer ask_decoder(const GpuDecoder& decoder) {
    struct Asked {
        std::mutex mutex;  // a second caller waits for the first one's answer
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
        // Its answer is saved with the GPU checks (gpu_check_lasts), as it
        // holds until the GPU or driver changes; a failure to ask is not.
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

// DecodingCapabilities::vulkan_prores, asked as ask_decoder asks.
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

// use_d3d11va_adapter's, written before any thread reads it.
std::optional<unsigned> d3d11va_device;

bool is_amd(unsigned vendor_id) {
    return std::find(std::begin(platform::amd_pci_vendors), std::end(platform::amd_pci_vendors), vendor_id) !=
           std::end(platform::amd_pci_vendors);
}

// The DirectX GPU the chosen GPU (gpu_choice.h) names, if any.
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
    // The decoders are asked while FFmpeg lists its -hwaccel methods.
    std::map<std::string, std::future<DecoderAnswer>> asked;  // by -hwaccel
    for (const GpuDecoder& decoder : gpu_decoders()) {
        if (decoder.probe.empty() ||
            std::ranges::find(capabilities.vendors, decoder.vendor) == capabilities.vendors.end()) {
            continue;
        }
        try {
            asked.emplace(decoder.hwaccel, std::async(std::launch::async, ask_decoder, std::cref(decoder)));
        } catch (const std::system_error&) {
            // No thread for it: not known.
        }
    }
    // FFmpeg's Vulkan decoder of ProRes is too, where there may be a graphics card.
    std::future<bool> vulkan_prores;
    if (std::ranges::any_of(capabilities.vendors, [](GpuVendor vendor) { return vendor != GpuVendor::none; })) {
        try {
            vulkan_prores = std::async(std::launch::async, ask_vulkan_decodes_prores);
        } catch (const std::system_error&) {
            // No thread for it: the CPU decodes ProRes.
        }
    }
    // D3D11VA's codecs are asked only where an AMD GPU is present (AMD's
    // scoring route; Intel's reads from a seek use a fixed list,
    // seek_safe_decoder). Its GPU's decoder profiles are asked while
    // FFmpeg lists its -hwaccel methods, which takes longer: on a Ryzen AI
    // Max+ 395, FFmpeg's list 0.21-0.24 s, the profiles 0.09-0.13 s. A check
    // that cannot start or fails leaves them unknown, as on other systems.
    std::future<std::optional<std::set<std::string>>> d3d11va;
    if (std::find(capabilities.vendors.begin(), capabilities.vendors.end(), GpuVendor::amd) !=
        capabilities.vendors.end()) {
        try {
            d3d11va = std::async(std::launch::async, [] { return platform::d3d11va_codecs(d3d11va_device); });
        } catch (const std::system_error&) {
            // No thread for it: the profiles stay unknown.
        }
    }
    try {
        const platform::ProcessOutput output =
            platform::run_program({ffmpeg, "-hide_banner", "-hwaccels"}, std::chrono::seconds(30));
        if (output.timed_out) {
            logger.warning("FFmpeg took too long to name its hardware decoders: this run decodes on the CPU");
            capabilities.hwaccels_said = false;
        }
        // The names are listed one per line after "Hardware acceleration
        // methods:".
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
        // No FFmpeg to ask: no hardware decoding.
    }
    if (d3d11va.valid()) {
        std::optional<std::set<std::string>> codecs;
        try {
            codecs = d3d11va.get();
        } catch (const std::exception&) {
            // The profiles stay unknown.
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
    capabilities.videotoolbox_codecs = codecs_this_mac_decodes();
    if (capabilities.videotoolbox_codecs.contains("hevc")) {
        // Not asked: an M1 Pro's hardware, of the first Apple silicon, decodes all four. Where another Mac's did not,
        // VideoToolbox would decode it on the CPU.
        capabilities.other_chroma["videotoolbox"] = {"hevc yuv422p", "hevc yuv422p10le", "hevc yuv444p",
                                                     "hevc yuv444p10le"};
    }
    return capabilities;
}

namespace {

// remembered's answers. Two locks, so that forget_remembered, called on the
// window's thread, never waits for FFmpeg: `asking` is held while FFmpeg and
// the system are asked, `kept_mutex` only while `kept` is read or changed.
// `forgotten` counts the forgets, so that an answer asked across one is not
// kept.
std::mutex asking;
std::mutex kept_mutex;
std::map<std::string, DecodingCapabilities> kept;
std::uint64_t forgotten = 0;

}  // namespace

DecodingCapabilities DecodingCapabilities::remembered(const std::string& ffmpeg) {
    // Asked under the lock: a thread that asks while another does waits for
    // its answer rather than starting the same processes again (the command
    // line asks ahead, start_gpu_checks, while its videos are read).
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
    if (capabilities.hwaccels_said) {  // else asked again next time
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
    // A chosen Intel GPU too: without it, its reads from a seek (seek_safe_decoder) would decode on D3D11's
    // default adapter, another maker's GPU on a PC with two.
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
    // An odd-sized video decodes on NVIDIA's GPUs to the decoder's own,
    // larger picture with its chroma a row out; the software decode is the
    // video's own picture.
    if (is_odd_size(width, height)) {
        return false;
    }
    const std::string name = ascii_lower(pix_fmt);
    if (name.empty()) {
        return true;  // unknown: left to try
    }
    // 4:2:0 at 8 or 10 bits (the NV12 and P010 surfaces); anything else
    // decodes to a surface the download fails on.
    return name == "nv12" || name == "p010le" || name == "p010be" ||
           ((name.starts_with("yuv420p") || name.starts_with("yuvj420p")) && bit_depth(name) <= 10);
}

bool gpu_decodes_exactly(const std::string& codec) {
    // Against FFmpeg's decode of a 3 Mb/s 1080p MPEG-2 encode with one
    // keyframe in 243 frames, NVIDIA's decoder (RTX 5090) gave 63.8 dB PSNR
    // at the keyframe and 37.2 dB at the last frame, Intel's (Core Ultra 9
    // 285K) 64.4 dB at worst; NVIDIA's decode of an MPEG-4 Part 2 encode of
    // the same video, 56.3 dB at worst. The other codecs' transforms are
    // exact integer ones.
    const std::string name = ascii_lower(codec);
    return name != "mpeg2video" && name != "mpeg4";
}

void warm_video_toolbox() {
#ifdef __APPLE__
    static std::once_flag once;
    std::call_once(once, [] {
        // A constrained-baseline H.264 video of 64x64 at level 3, made for
        // this: its parameter sets, without a picture.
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
            // The hardware's decoder, whose set-up it is; not a software one in its place.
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
    if (mac == MacGpuDecoding::deep) {
        mac = bit_depth(pix_fmt) > 8 ? MacGpuDecoding::on : MacGpuDecoding::off;
    }
    std::optional<std::string> hwaccel = pick_hwaccel(capabilities, vendor, codec, mac);
    // Intel's, AMD's and Apple's GPUs do not decode H.264 deeper than 8 bits
    // (FFmpeg then decodes it in software and the download fails), nor
    // NVIDIA's before the RTX 50 series (FFmpeg's decoding fails to start).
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
    // Another codec is another file by now: nothing of it is taken.
    if (saved.path != read.path || saved.codec_name != read.codec_name) {
        return false;
    }
    const bool changed = (saved.profile.empty() && !read.profile.empty()) ||
                         saved.start_offset != read.start_offset || saved.lead_in != read.lead_in ||
                         saved.format_name != read.format_name || (read.monochrome_h264 && !saved.monochrome_h264) ||
                         (read.vvc_palette && !saved.vvc_palette);
    if (saved.profile.empty()) {
        saved.profile = read.profile;
    }
    saved.start_offset = read.start_offset;
    saved.lead_in = read.lead_in;
    saved.format_name = read.format_name;
    // Never cleared: a reading that did not scan the stream says false.
    saved.monochrome_h264 = saved.monochrome_h264 || read.monochrome_h264;
    saved.vvc_palette = saved.vvc_palette || read.vvc_palette;
    return changed;
}

namespace {

// Whether `grain` is H.274's or AFGS1, added: GPU decoders add neither
// (FFmpeg adds them only decoding in software, the app's decoder as the app
// does).
bool no_gpu_decoder_adds(const FilmGrainScoring& grain) {
    return grain.scoring == GrainScoring::with &&
           (grain.kinds & (film_grain_h274 | film_grain_h274_model_1 | film_grain_afgs1)) != 0;
}

// Whether `video` is AV1 scored without its grain and `hwaccel` is D3D11VA,
// which a run decodes with AMD's decoders in the app too (decoder_choice.cpp:
// Windows' and AMF's). Neither can leave the grain out: on a Radeon 8060S
// they add it whatever they are told, though FFmpeg's D3D11VA leaves it out.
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
    // AV1 whose grain is not known (a scan that failed) may have some: decoded
    // as dav1d decodes it, as on every other route, never VideoToolbox's way.
    if (hwaccel == "videotoolbox" && ascii_lower(video.codec_name) == "av1" && !video.film_grain) {
        return true;
    }
    if ((grain.kinds & film_grain_av1) == 0 || grain.scoring == GrainScoring::none) {
        return false;
    }
    return hwaccel == "videotoolbox";
}

namespace {

// The pixel format DecodingCapabilities::other_chroma names an 8- or 10-bit 4:2:2 or 4:4:4 video by; nothing for any
// other video.
std::optional<std::string> other_chroma_format(const VideoInfo& video) {
    std::string format = ascii_lower(video.pix_fmt);
    if (format.starts_with("yuvj")) {
        format.erase(3, 1);
    }
    static const std::set<std::string, std::less<>> formats{"yuv422p", "yuv422p10le", "yuv444p", "yuv444p10le"};
    return formats.contains(format) ? std::optional(format) : std::nullopt;
}

// Whether its file says it is interlaced, as much broadcast and camera 4:2:2 is: the app's GPU decoders take
// progressive video alone.
bool said_interlaced(const VideoInfo& video) {
    return !video.field_order.empty() && video.field_order != "progressive" && video.field_order != "unknown";
}

// Whether a Mac's GPU decodes a 4:2:2 or 4:4:4 video without making the metrics wait (MacGpuDecoding). It decodes about
// 200 pictures a second of them at 1080p, the CPU more. SSIMULACRA2 on an M1 Pro, both videos in the layout: at 4K as fast
// as with the CPU's decoder, for a fifth of the CPU time; at 1080p 8-15 % slower. No size between them was timed.
bool macs_gpu_keeps_up(const VideoInfo& video, MacGpuDecoding mac) {
    constexpr long long too_small = 2560LL * 1440;
    return mac == MacGpuDecoding::on && static_cast<long long>(video.width) * video.height > too_small;
}

// pick_decode for a video of other_chroma_format's `format`, which only the app decodes on a GPU. H.264's 4:4:4
// profiles, or one not known, may hold lossless pictures, which no decoder was found to take in these layouts.
std::optional<std::string> pick_other_chroma(const DecodingCapabilities& capabilities, GpuVendor vendor,
                                             const VideoInfo& video, const std::string& format, MacGpuDecoding mac) {
    if (mac == MacGpuDecoding::off || is_odd_size(video.width, video.height) || said_interlaced(video) ||
        h264_444_profile(video) || h264_profile_unknown(video)) {
        return std::nullopt;
    }
    const std::optional<std::string> hwaccel =
        pick_hwaccel(capabilities, vendor, video.codec_name, MacGpuDecoding::on);
    const auto takes = hwaccel ? capabilities.other_chroma.find(*hwaccel) : capabilities.other_chroma.end();
    const bool taken = takes != capabilities.other_chroma.end() &&
                       takes->second.contains(ascii_lower(video.codec_name) + " " + format);
    if (hwaccel == "videotoolbox" && !macs_gpu_keeps_up(video, mac)) {
        return std::nullopt;
    }
    return taken && !grain_needs_software_decoding(video, *hwaccel) ? hwaccel : std::nullopt;
}

}  // namespace

std::optional<std::string> pick_decode(const DecodingCapabilities& capabilities, GpuVendor vendor,
                                       const VideoInfo& video, MacGpuDecoding mac) {
    if (is_prores_422(video)) {
        if (mac == MacGpuDecoding::off || vendor == GpuVendor::none) {  // (off: FFmpeg is to decode it)
            return std::nullopt;
        }
        if (capabilities.vulkan_prores) {
            return std::string(vulkan_prores_hwaccel);
        }
        // Else Apple's alone, where the caller has it decode any video: 10 bits are deep (MacGpuDecoding)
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
    // Only Apple's decoder and NVIDIA's of the RTX 50 series decode H.264's
    // lossless 4:4:4 profiles exactly (nvidia_decodes_10bit_h264). A video of
    // no known profile may be lossless too (until the window has read the file
    // of a run saved before 2.3).
    if (hwaccel && (h264_444_profile(video) || h264_profile_unknown(video)) && hwaccel != "videotoolbox" &&
        !(hwaccel == "cuda" && capabilities.nvidia_decodes_10bit_h264 == true)) {
        return std::nullopt;
    }
    if (video.monochrome_h264) {
        return std::nullopt;
    }
    return hwaccel;
}

// Why a video no rule keeps from a GPU's decoder has none.
static std::string no_decoder_here(const VideoInfo& info) {
    return "no GPU decoder here for " + info.codec_name + (other_chroma_format(info) ? " in " + info.pix_fmt : "");
}

// software_decoding_rule's reasons that are a Mac's alone.
static std::optional<std::string> macs_rule([[maybe_unused]] const VideoInfo& info,
                                            [[maybe_unused]] MacGpuDecoding mac) {
#ifdef __APPLE__
    const std::string codec = ascii_lower(info.codec_name);
    if (other_chroma_format(info)) {  // the GPU decodes H.265's alone
        return codec == "hevc" && !macs_gpu_keeps_up(info, mac)
                   ? std::optional(info.pix_fmt + " video decodes faster on the CPU than through the Mac's GPU decoder")
                   : std::nullopt;
    }
    if (codec == "av1" && !info.film_grain) {
        return "its film grain is not known, and Apple's decoder may leave it out";
    }
    if (mac == MacGpuDecoding::deep && bit_depth(info.pix_fmt) <= 8) {
        return "8-bit video decodes faster on the CPU than through the Mac's GPU decoder";
    }
#endif
    return std::nullopt;
}

std::optional<std::string> software_decoding_rule(const VideoInfo& info, bool gpu_decode, MacGpuDecoding mac) {
    if (!gpu_decode) {
        return "GPU decoding is off";
    }
    if (info.scaled_to) {
        return what_changes(info);
    }
    if (is_prores_422(info)) {
        return std::nullopt;
    }
    if (other_chroma_format(info) && !is_odd_size(info.width, info.height)) {
        // Which of the others a GPU's decoder takes is its own answer (no_decoder_here)
        if (said_interlaced(info)) {
            return "it is interlaced " + info.pix_fmt;
        }
        return macs_rule(info, mac);
    }
    if (!downloads_from_gpu(info.pix_fmt, info.width, info.height)) {
        return "GPU decoding takes 8 or 10 bits and an even size, not " + info.pix_fmt + " at " +
               std::to_string(info.width) + "x" + std::to_string(info.height);
    }
    if (!gpu_decodes_exactly(info.codec_name)) {
        return "the GPUs decode " + info.codec_name + " to other pictures than FFmpeg's";
    }
    // The rules pick_decode applies, not "this GPU": the reason holds as well
    // where there is no GPU decoder at all.
    if (ascii_lower(info.codec_name) == "h264" && bit_depth(info.pix_fmt) > 8) {
#ifdef __APPLE__
        return "the Mac's GPU decoder (VideoToolbox) does not decode H.264 deeper than 8 bits";
#else
        return "only NVIDIA's GPUs (the RTX 50 series) decode H.264 deeper than 8 bits";
#endif
    }
    if (info.monochrome_h264) {
        // pick_decode refuses it on every maker's decoder: only NVIDIA's was measured.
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
        // Not "this GPU" either: the video may have no GPU decoder here at all.
        return grain.scoring == GrainScoring::without
                   ? "no GPU decoder here for av1 that leaves its film grain out (AMD's and Apple's cannot)"
                   : "no GPU decoder here for av1 known to add its film grain (Apple's is not)";
    }
    return macs_rule(info, mac);
}

std::string software_decoding_reason(const VideoInfo& info, bool gpu_decode, MacGpuDecoding mac) {
    return software_decoding_rule(info, gpu_decode, mac).value_or(no_decoder_here(info));
}

SoftwareDecodingWhy software_decoding_why(const std::optional<HardwareDecoding>& plan, const VideoInfo& source,
                                          const VideoInfo& distorted, bool gpu_decode,
                                          const std::optional<std::string>& gpu_decoding_failure,
                                          MacGpuDecoding mac) {
    const auto why = [&](const std::optional<std::string>& decoder, const VideoInfo& video) -> std::string {
        if (decoder) {
            return {};
        }
        // A plan never takes VVC: vvdec-vulkan's videos are marked in the shown plan, the rest are VVdeC's.
        if (ascii_lower(video.codec_name) == "vvc") {
            return "VVdeC decodes it on the CPU";
        }
        if (std::optional<std::string> rule = software_decoding_rule(video, gpu_decode, mac)) {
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
    // A video whose size changes (VideoInfo::scaled_to) is decoded in
    // software: FFmpeg rebuilds its filters for a GPU decoder's surfaces of a
    // new size whatever it is told (-reinit_filter 0).
    const auto pick = [&](const VideoInfo& video) {
        return video.scaled_to ? std::nullopt : pick_decode(capabilities, vendor, video, mac);
    };
    return HardwareDecoding{pick(source), pick(distorted)};
}

std::optional<std::string> ffmpeg_hwaccel(const std::optional<std::string>& hwaccel, const VideoInfo& video) {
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
        // NVIDIA's decoding gains nothing from FFmpeg's frame threads, which
        // each hold pictures of their own: 260 MB less memory for 4K.
        args = {"-threads", "1"};
    }
    // The frames stay on the GPU for a graph that downloads them.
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
        // The GPU chosen, as NVIDIA's own decoder takes (chosen_cuda_device).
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
