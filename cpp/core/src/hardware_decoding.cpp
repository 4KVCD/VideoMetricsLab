// Decide which decoder can produce the required pictures from already-probed facts.
#include "vml/hardware_decoding.h"

#include <algorithm>
#include <array>
#include <regex>
#include <utility>

#include "vml/decoder_capabilities.h"
#include "vml/decoding_trust.h"
#include "vml/film_grain_detect.h"
#include "vml/film_grain_scoring.h"
#include "vml/geometry.h"
#include "vml/gpu_decoders.h"
#include "vml/pixel_layout.h"
#include "vml/python_text.h"
#include "vml/size_changes.h"

namespace vml {

const DecoderProfile& DecodingCapabilities::profile(std::string_view route) const {
    static const DecoderProfile unknown;
    const auto found = profiles.find(route);
    return found == profiles.end() ? unknown : found->second;
}

namespace {

// Resolve the vendor before consulting FFmpeg. Two adapters can expose the
// same method but still have different codec profiles and in-app decoders.
std::optional<std::string> vendor_route(const DecodingCapabilities& capabilities, GpuVendor vendor,
                                        const std::string& codec, int depth) {
    if (!capabilities.vaapi.empty() && capabilities.hwaccels.contains("vaapi")) {
        for (const auto& device : capabilities.vaapi) {
            if (vendor == device.vendor && !device.node.empty() && device.formats.contains({codec, depth})) {
                return std::string(vaapi_prefix) + device.node;
            }
        }
    }
    const GpuDecoder* decoder = decoder_of_vendor(vendor);
    if (!decoder || !decoder->ffmpeg.supports(codec)) {
        return std::nullopt;
    }
    const auto method = decoder->ffmpeg.method;
    if (!capabilities.hwaccels.contains(std::string(method))) {
        return std::nullopt;
    }
    const auto& codecs = capabilities.profile(decoder->route).codecs;
    if (codecs && !codecs->contains(codec)) {
        return std::nullopt;
    }
    return std::string(decoder->route);
}

std::optional<std::string> pick_hwaccel(const DecodingCapabilities& capabilities, GpuVendor vendor,
                                        const VideoInfo& video, MacGpuDecoding mac) {
    const std::string codec = ascii_lower(video.codec_name);
    const int depth = bit_depth(video.pix_fmt);
    if (vendor == GpuVendor::none) {
        return std::nullopt;
    }
    if (mac == MacGpuDecoding::on && capabilities.hwaccels.contains("videotoolbox")) {
        const auto& codecs = capabilities.profile("videotoolbox").codecs;
        if (codecs && codecs->contains(codec)) return "videotoolbox";
    }
    if (vendor == GpuVendor::automatic) {
        for (const GpuVendor found : capabilities.vendors) {
            if (auto candidate = vendor_route(capabilities, found, codec, depth)) {
                return candidate;
            }
        }
        return std::nullopt;
    }
    return vendor_route(capabilities, vendor, codec, depth);
}

// Both backends require an even-sized tagged stream. Only 4444 needs progressive pictures.
std::optional<ChromaLayout> prores_chroma(const VideoInfo& video) {
    if (ascii_lower(video.codec_name) != "prores" || is_odd_size(video.width, video.height)) return {};
    const auto* format = planar_layout(ascii_lower(video.pix_fmt));
    if (!format || !matches_prores_profile(*format, video.profile, video.marked_interlaced())) return {};
    return format->chroma;
}

}  // namespace

int bit_depth(const std::string& pix_fmt) {
    const std::string name = ascii_lower(pix_fmt);
    if (name.empty()) {
        return 8;
    }
    if (const auto* format = planar_layout(name)) return format->depth;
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
    const auto* format = planar_layout(ascii_lower(pix_fmt));
    if (format && format->prores_surface() && format->chroma == ChromaLayout::yuv444)
        return format->alpha ? "ayuv64le" : "p416le";
    const int depth = format ? format->depth : bit_depth(pix_fmt);
    return depth > 8 ? "p010le" : "nv12";
}

namespace {

// Human-readable label for a video's decoder ("NVIDIA GPU", "CPU", etc.).
std::string decoder_label(const std::optional<std::string>& hwaccel) {
    if (!hwaccel) {
        return "CPU";
    }
    const GpuDecoder* decoder = decoder_for_route(*hwaccel);
    return decoder ? std::string(decoder->label()) : *hwaccel;
}

}  // namespace

std::string HardwareDecoding::describe() const {
    if (!uses_gpu()) {
        return "off";
    }
    return "source " + decoder_label(source) + ", test " + decoder_label(distorted);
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
    // CUDA also returned incorrect alternate pictures in a VC-1 ASF
    // stream on RTX 5090. Keep scoring on the internal software decoder.
    const std::string name = ascii_lower(codec);
    return name != "mpeg2video" && name != "mpeg4" && name != "vc1";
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
                         (read.vvc_palette && !saved.vvc_palette) || (read.lcevc && !saved.lcevc);
    if (saved.profile.empty()) {
        saved.profile = read.profile;
    }
    saved.start_offset = read.start_offset;
    saved.file_start_seconds = read.file_start_seconds;
    saved.lead_in = read.lead_in;
    saved.format_name = read.format_name;
    // Latch true once detected: subsequent probes that skip stream scanning report false.
    saved.monochrome_h264 = saved.monochrome_h264 || read.monochrome_h264;
    saved.lcevc = saved.lcevc || read.lcevc;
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

// Some of the reasons and rules are a Mac's own.
#ifdef __APPLE__
constexpr bool on_a_mac = true;
#else
constexpr bool on_a_mac = false;
#endif

// Why `hwaccel`'s decoder does not give `video`'s pictures with the film grain they are scored with, or without it
// (nullopt: it does). Without a decoder: why some GPU decoder does not.
std::optional<std::string> grain_refusal(const VideoInfo& video, const std::optional<std::string>& hwaccel) {
    const FilmGrainScoring grain = effective_film_grain(video);
    if (no_gpu_decoder_adds(grain)) {
        return "it is scored with its film grain, which GPU decoders do not add";
    }
    if (hwaccel && hwaccel->starts_with(vaapi_prefix) && ascii_lower(video.codec_name) == "av1" &&
        (!video.film_grain || (grain.kinds & film_grain_av1) != 0)) {
        return "its AV1 film grain cannot be verified with VA-API";
    }
    const bool apples = hwaccel == "videotoolbox";
    if ((apples || !hwaccel) && grain.scoring != GrainScoring::none && (grain.kinds & film_grain_av1) != 0) {
        return grain.scoring == GrainScoring::without
                   ? "no GPU decoder here for av1 that leaves its film grain out (AMD's and Apple's cannot)"
                   : "no GPU decoder here for av1 known to add its film grain (Apple's is not)";
    }
    // dav1d decodes it rather than VideoToolbox, whose pictures may differ in their grain.
    if ((hwaccel ? apples : on_a_mac) && ascii_lower(video.codec_name) == "av1" && !video.film_grain) {
        return "its film grain is not known, and Apple's decoder may leave it out";
    }
    return std::nullopt;
}

}  // namespace

bool grain_needs_software_decoding(const VideoInfo& video, const std::string& hwaccel) {
    return grain_refusal(video, hwaccel).has_value();
}

namespace {

// Normalizes 8/10-bit 4:2:2 and 4:4:4 pixel formats for DecoderProfile::other_chroma lookup.
std::optional<std::string> other_chroma_format(const VideoInfo& video) {
    std::string format = ascii_lower(video.pix_fmt);
    if (format.starts_with("yuvj")) {
        format.erase(3, 1);
    }
    const auto* layout = planar_layout(format);
    if (!layout || layout->depth > 10 || layout->chroma == ChromaLayout::yuv420) return std::nullopt;
    return format;
}

// The GPU decoder chosen for a video.
struct ChosenDecoder {
    std::string hwaccel;
    bool decodes_10bit_h264 = false;  // NVIDIA's RTX 50 series
};

// Why `chosen` does not decode `video` to the pictures FFmpeg's software decoders give (nullopt: it does).
// Without a decoder: the first rule that keeps the video from some GPU decoder, for saying why the CPU decoded it.
// A new rule goes here alone: pick_decode() and software_decoding_rule() both ask this.
//
// ProRes, 4:2:2 and 4:4:4 go by what the GPU's decoder was asked (DecodingCapabilities), in pick_decode().
std::optional<std::string> video_refusal(const VideoInfo& video, const std::optional<std::string>& other_chroma,
                                         const std::optional<ChosenDecoder>& chosen = std::nullopt) {
    if (video.lcevc) return "LCEVC needs base pictures with enhancement data";
    if (other_chroma && !is_odd_size(video.width, video.height)) {
        return video.marked_interlaced() ? std::optional("it is interlaced " + video.pix_fmt) : std::nullopt;
    }
    if (!downloads_from_gpu(video.pix_fmt, video.width, video.height)) {
        return "GPU decoding takes 8 or 10 bits and an even size, not " + video.pix_fmt + " at " +
               std::to_string(video.width) + "x" + std::to_string(video.height);
    }
    if (!gpu_decodes_exactly(video.codec_name)) {
        return "the GPUs decode " + video.codec_name + " to other pictures than FFmpeg's";
    }
    const bool apples = chosen && chosen->hwaccel == "videotoolbox";
    const bool rtx_50 = chosen && chosen->hwaccel == "cuda" && chosen->decodes_10bit_h264;
    const bool h264 = ascii_lower(video.codec_name) == "h264";
    if (h264 && bit_depth(video.pix_fmt) > 8 && !rtx_50) {
        return on_a_mac ? "the Mac's GPU decoder (VideoToolbox) does not decode H.264 deeper than 8 bits"
                        : "only NVIDIA's GPUs (the RTX 50 series) decode H.264 deeper than 8 bits";
    }
    if (video.monochrome_h264) {
        // Rejected on all GPU vendors (only NVIDIA was measured, leaving chroma unset).
        return "it is monochrome H.264: GPU decoders are not known to give its gray chroma (an RTX 5090's leaves it "
               "unset)";
    }
    if (h264_444_profile(video) && !apples && !rtx_50) {
        return "only Apple's GPUs and NVIDIA's of the RTX 50 series decode H.264's " + video.profile +
               " profile exactly";
    }
    if (h264_profile_unknown(video) && !apples && !rtx_50) {
        return "its H.264 profile is not known (a run saved before 2.3) and may be a lossless 4:4:4 one, which only "
               "Apple's GPUs and NVIDIA's of the RTX 50 series decode exactly";
    }
    const std::optional<std::string> hwaccel = chosen ? std::optional(chosen->hwaccel) : std::nullopt;
    if (std::optional<std::string> grain = grain_refusal(video, hwaccel)) {
        return grain;
    }
    if ((chosen ? apples : on_a_mac) && h264 && video.marked_interlaced()) {
        return "it is interlaced H.264, which the Mac's GPU decoder does not take";
    }
    return std::nullopt;
}

// The decoder of a 4:2:2 or 4:4:4 video (decoded in the app only), where it was found to take `format`. H.264's
// 4:4:4 profiles stay on the CPU whatever the GPU.
std::optional<std::string> pick_other_chroma(const DecodingCapabilities& capabilities, GpuVendor vendor,
                                             const VideoInfo& video, const std::string& format, MacGpuDecoding mac) {
    if (mac == MacGpuDecoding::off || h264_444_profile(video) || h264_profile_unknown(video)) {
        return std::nullopt;
    }
    const std::optional<std::string> hwaccel =
        pick_hwaccel(capabilities, vendor, video, MacGpuDecoding::on);
    if (!hwaccel) return std::nullopt;
    const auto& formats = capabilities.profile(*hwaccel).other_chroma;
    const bool taken = formats.contains(ascii_lower(video.codec_name) + " " + format);
    return taken && !grain_needs_software_decoding(video, *hwaccel) ? hwaccel : std::nullopt;
}

}  // namespace

std::optional<std::string> pick_decode(const DecodingCapabilities& capabilities, GpuVendor vendor,
                                       const VideoInfo& video, MacGpuDecoding mac) {
    const auto prores = prores_chroma(video);
    if (prores == ChromaLayout::yuv444) {
        const bool supported = video.profile == "4444" ? capabilities.videotoolbox_prores_4444
                                                        : capabilities.videotoolbox_prores_xq;
        if (supported && mac == MacGpuDecoding::on && vendor != GpuVendor::none &&
            capabilities.hwaccels.contains("videotoolbox")) {
            return "videotoolbox";
        }
        return std::nullopt;
    }
    if (prores == ChromaLayout::yuv422) {
        if (mac == MacGpuDecoding::off || vendor == GpuVendor::none) {  // MacGpuDecoding::off means FFmpeg decodes it.
            return std::nullopt;
        }
        if (capabilities.vulkan_prores) {
            return std::string(vulkan_prores_hwaccel);
        }
        // Otherwise VideoToolbox only.
        return pick_hwaccel(capabilities, vendor, video, MacGpuDecoding::on);
    }
    const std::optional<std::string> format = other_chroma_format(video);
    const std::optional<std::string> hwaccel =
        format ? pick_other_chroma(capabilities, vendor, video, *format, mac)
               : pick_hwaccel(capabilities, vendor, video, mac);
    if (!hwaccel) return std::nullopt;
    const ChosenDecoder chosen{*hwaccel, capabilities.profile(*hwaccel).h264_10bit == true};
    if (video_refusal(video, format, chosen) || apps_amd_decoders_add_av1_grain(video, *hwaccel)) {
        return std::nullopt;
    }
    return hwaccel;
}

// Fallback explanation when no specific software-decoding rule applies.
static std::string no_decoder_here(const VideoInfo& info) {
    return "no GPU decoder here for " + info.codec_name + (other_chroma_format(info) ? " in " + info.pix_fmt : "");
}

std::optional<std::string> software_decoding_rule(const VideoInfo& info, bool gpu_decode) {
    if (!gpu_decode) {
        return "GPU decoding is off";
    }
    if (info.scaled_to) {
        return what_changes(info);
    }
    if (prores_chroma(info)) return std::nullopt;
    return video_refusal(info, other_chroma_format(info));
}

std::string software_decoding_reason(const VideoInfo& info, bool gpu_decode) {
    if (auto reason = software_decoding_rule(info, gpu_decode)) return std::move(*reason);
    return no_decoder_here(info);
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
        if (prores_chroma(video) == ChromaLayout::yuv422 && vulkan_prores_turned_off()) {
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
    if (hwaccel == "videotoolbox" && prores_chroma(video) == ChromaLayout::yuv444) {
        return hwaccel;
    }
    return downloads_from_gpu(video.pix_fmt, video.width, video.height) ? hwaccel : std::nullopt;
}

std::optional<std::string> seek_safe_decoder(const std::optional<std::string>& gpu_decoder, const VideoInfo& video) {
    if (gpu_decoder != "qsv" || !downloads_from_gpu(video.pix_fmt, video.width, video.height)) {
        return ffmpeg_hwaccel(gpu_decoder, video);
    }
    const GpuDecoder* d3d11va = decoder_for_route("d3d11va");
    if (d3d11va && d3d11va->ffmpeg.supports(ascii_lower(video.codec_name))) {
        return std::string(d3d11va->route);
    }
    return std::nullopt;
}

}  // namespace vml
