// Collect and cache facts about available decoders. Stream policy lives in hardware_decoding.cpp.
#include "vml/hardware_decoding.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <future>
#include <map>
#include <mutex>
#include <system_error>
#include <utility>

#include "decoder_cache.h"
#include "vml/app_log.h"
#include "vml/gpu_checks.h"
#include "vml/gpu_choice.h"
#include "vml/gpu_decoders.h"
#include "vml/isolated.h"
#include "vml/platform/process.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"

#ifdef __APPLE__
#include <VideoToolbox/VideoToolbox.h>
#endif

namespace vml {

namespace {

// Record the codecs and ProRes profiles supported by VideoToolbox on this Mac.
// Registers supplemental VP9/AV1 decoders first (matching libavcodec and NativeDevice::gpu_decoders).
void probe_video_toolbox([[maybe_unused]] DecodingCapabilities& capabilities) {
#ifdef __APPLE__
    auto& profile = capabilities.profiles["videotoolbox"];
    auto& codecs = profile.codecs.emplace();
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
    if (codecs.contains("hevc")) {
        // VideoToolbox can fall back to software on Macs without these HEVC profiles.
        profile.other_chroma = {"hevc yuv422p", "hevc yuv422p10le", "hevc yuv444p", "hevc yuv444p10le"};
    }
    capabilities.videotoolbox_prores_4444 = VTIsHardwareDecodeSupported(kCMVideoCodecType_AppleProRes4444);
    capabilities.videotoolbox_prores_xq = VTIsHardwareDecodeSupported(kCMVideoCodecType_AppleProRes4444XQ);
#endif
}

const app_log::Logger logger("vml.hardware_decoding");

void log_answer(const std::string& decoder, const DecoderProfile& answer) {
    if (answer.codecs && answer.codecs->empty()) {
        logger.info(decoder + " is unavailable because CUDA cannot see the selected GPU");
        return;
    }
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
DecoderProfile ask_decoder(const GpuDecoder& decoder) {
    struct Asked {
        std::mutex mutex;  // Serializes concurrent callers waiting for the first probe.
        bool done = false;
        DecoderProfile answer;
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
    const std::string name = "The " + std::string(decoder.label()) + "'s decoder";
    try {
        // Cached on disk alongside other GPU checks until the GPU or driver changes.
        const nlohmann::json said =
            run_gpu_check(decoder.probe, name + " probe", nlohmann::json::object(), gpu_probes_token());
        DecoderProfile answer = read_decoder_profile(said);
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
    const auto names = adapter_names(adapters);
    const std::optional<std::size_t> found = chosen_among(names, *chosen);
    return found ? std::optional(adapters[*found]) : std::nullopt;
}

DecodingCapabilities detect(const std::string& ffmpeg) {
    DecodingCapabilities capabilities;
    capabilities.vendors = detected_gpu_vendors();
    // Run decoder probes concurrently while FFmpeg enumerates -hwaccels.
    std::map<std::string, std::future<DecoderProfile>> asked;  // Keyed by route, even when two vendors share an FFmpeg method.
    for (const GpuDecoder& decoder : gpu_decoders()) {
#ifdef __linux__
        if (decoder.name != nvidia_decoder) continue;
#endif
        if (decoder.probe.empty() ||
            std::ranges::find(capabilities.vendors, decoder.vendor) == capabilities.vendors.end()) {
            continue;
        }
        try {
            asked.emplace(decoder.route, std::async(std::launch::async, ask_decoder, std::cref(decoder)));
        } catch (const std::system_error&) {
            // Thread creation failed; leave capabilities unknown.
        }
    }
    // These routes require the Win32 interop extensions.
#ifdef __linux__
    constexpr bool windows_routes = false;
    const bool prores_route = !std::getenv("WSL_DISTRO_NAME");
#else
    constexpr bool windows_routes = true;
    constexpr bool prores_route = true;
#endif
    std::future<bool> vulkan_prores;
    if (prores_route &&
        std::ranges::any_of(capabilities.vendors, [](GpuVendor vendor) { return vendor != GpuVendor::none; })) {
        try {
            vulkan_prores = std::async(std::launch::async, ask_vulkan_decodes_prores);
        } catch (const std::system_error&) {
            // Thread creation failed; leave ProRes on CPU.
        }
    }
    // Query D3D11VA codec profiles concurrently when an AMD GPU is present (overlaps with slower FFmpeg -hwaccels).
    std::future<std::optional<std::set<std::string>>> d3d11va;
    if (windows_routes && std::find(capabilities.vendors.begin(), capabilities.vendors.end(), GpuVendor::amd) !=
        capabilities.vendors.end()) {
        try {
            d3d11va = std::async(std::launch::async, [adapter = d3d11va_device] {
                return platform::d3d11va_codecs(adapter);
            });
        } catch (const std::system_error&) {
            // Thread creation failed; leave D3D11VA profiles unknown.
        }
    }
    try {
        const platform::ProcessOutput output =
            platform::run_program({ffmpeg, "-hide_banner", "-hwaccels"}, std::chrono::seconds(30));
        read_hwaccels(capabilities, output);
    } catch (const platform::ProcessError&) {
        capabilities.hwaccels_said = false;  // A failed start says nothing about the installed decoders.
    }
    if (d3d11va.valid()) {
        std::optional<std::set<std::string>> codecs;
        try {
            codecs = d3d11va.get();
        } catch (const std::exception&) {
            // Query failed; leave profiles unknown.
        }
        if (capabilities.hwaccels.contains("d3d11va")) {
            capabilities.profiles["d3d11va"].codecs = std::move(codecs);
        }
    }
    for (auto& [route, answer] : asked) {
        DecoderProfile says = answer.get();
        // OS codec availability and the decoder's exact format checks are independent.
        auto& profile = capabilities.profiles[route];
        if (says.codecs) profile.codecs = std::move(says.codecs);
        profile.h264_10bit = says.h264_10bit;
        profile.other_chroma = std::move(says.other_chroma);
    }
    if (vulkan_prores.valid()) {
        capabilities.vulkan_prores = vulkan_prores.get();
    }
#ifdef VML_HAVE_VAAPI
    probe_vaapi(capabilities);
#endif
    probe_video_toolbox(capabilities);
    return capabilities;
}

DecoderCache& decoder_cache() {
    static DecoderCache cache;
    return cache;
}

}  // namespace

DecoderProfile read_decoder_profile(const nlohmann::json& reply) {
    DecoderProfile profile;
    // A missing adapter rules out every codec. A failed format probe
    // instead leaves ordinary 4:2:0 decoding eligible.
    if (reply.value("device_missing", false)) {
        profile.codecs.emplace();
        return profile;
    }
    profile.other_chroma = reply.at("other_chroma").get<std::set<std::string>>();
    if (reply.contains("h264_10bit")) profile.h264_10bit = reply.at("h264_10bit").get<bool>();
    return profile;
}

void read_hwaccels(DecodingCapabilities& capabilities, const platform::ProcessOutput& output) {
    capabilities.hwaccels.clear();
    capabilities.hwaccels_said = false;
    if (output.timed_out) {
        logger.warning("FFmpeg took too long to name its hardware decoders: this run decodes on the CPU");
        return;
    }
    if (output.stopped || output.exit_code != 0) return;

    // A build without hardware support still prints the heading. Only a
    // successful listing, including an empty one, can answer future calls.
    for (const std::string_view listed : python_splitlines(output.standard_output)) {
        const std::string line(python_strip(listed));
        if (!capabilities.hwaccels_said) {
            capabilities.hwaccels_said = ascii_lower(line) == "hardware acceleration methods:";
        } else if (line.empty()) {
            break;
        } else {
            capabilities.hwaccels.insert(line);
        }
    }
}

DecoderSnapshot::DecoderSnapshot(DecodingCapabilities facts)
    : facts_(std::make_shared<const DecodingCapabilities>(std::move(facts))) {}

const DecodingCapabilities& DecoderSnapshot::get() const {
    static const DecodingCapabilities empty;
    return facts_ ? *facts_ : empty;
}

DecoderSnapshot DecoderSnapshot::for_ffmpeg(const std::string& ffmpeg) {
    return decoder_cache().lookup(ffmpeg, detect);
}

void DecoderSnapshot::forget_all() { decoder_cache().clear(); }

DecoderSnapshot DecoderCache::lookup(const std::string& ffmpeg, const Probe& probe) {
    std::shared_ptr<Entry> entry;
    {
        const std::lock_guard lock(mutex_);
        auto& slot = entries_[ffmpeg];
        if (!slot) slot = std::make_shared<Entry>();
        entry = slot;
    }
    // Waiters share even a failed attempt. A later request may try again.
    std::call_once(entry->probe, [&] {
        entry->result = DecoderSnapshot(probe(ffmpeg));
        if (entry->result.get().hwaccels_said) return;

        const std::lock_guard lock(mutex_);
        const auto found = entries_.find(ffmpeg);
        // A tool change may already have installed a newer entry for this path.
        if (found != entries_.end() && found->second == entry) entries_.erase(found);
    });
    return entry->result;
}

void DecoderCache::clear() {
    const std::lock_guard lock(mutex_);
    entries_.clear();
}

std::vector<GpuVendor> detected_gpu_vendors() {
    const auto adapters = scoring_adapters();
    std::vector<GpuVendor> vendors;
    for (const GpuVendor vendor : {GpuVendor::nvidia, GpuVendor::intel, GpuVendor::amd}) {
        if (std::ranges::any_of(adapters, [vendor](const auto& gpu) { return vendor_of_pci_id(gpu.vendor_id) == vendor; }))
            vendors.push_back(vendor);
    }
    if (const auto chosen = chosen_adapter(adapters)) {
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

void use_d3d11va_adapter(std::optional<unsigned> adapter) { d3d11va_device = adapter; }

std::optional<unsigned> d3d11va_adapter_used() { return d3d11va_device; }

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

}  // namespace vml
