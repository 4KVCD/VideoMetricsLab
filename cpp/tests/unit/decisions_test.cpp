// The run's pure decisions, held to decisions.json: pixel formats and GPU decoding, frame-rate fractions and frame
// counts, the filters that pair frames, why two videos cannot be compared, the shapes they are compared at, and the
// VMAF model.
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <string>
#include <tuple>
#include <utility>

#include "reference.h"
#include "test_data.h"
#include "test_scopes.h"
#include "../device_groups.h"
#include "vml/crop_detect.h"
#include "vml/decode_fallback.h"
#include "vml/decoder_choice.h"
#include "vml/ffmpeg_run.h"
#include "vml/film_grain_detect.h"
#include "vml/frame_sync.h"
#include "vml/colour.h"
#include "vml/geometry.h"
#include "vml/number_format.h"
#include "vml/option_values.h"
#include "vml/gpu_frames.h"
#include "vml/gpu_decoders.h"
#include "vml/hardware_decoding.h"
#include "vml/model_select.h"
#include "vml/direct_metrics.h"
#include "vml/direct_builtin.h"
#include "vml/platform/system.h"
#include "vml/vship.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#undef near  // a 16-bit pointer word, which a test below uses as a name
#endif

namespace vml {
namespace {

using test::video;

using Json = nlohmann::json;

const Json& decisions() {
    static const Json reference = test::load_reference("decisions.json");
    return reference;
}

GpuVendor vendor_named(const std::string& name) {
    if (name == "nvidia") {
        return GpuVendor::nvidia;
    }
    if (name == "intel") {
        return GpuVendor::intel;
    }
    if (name == "amd") {
        return GpuVendor::amd;
    }
    return name == "none" ? GpuVendor::none : GpuVendor::automatic;
}

// A progressive video no rule but those of its codec, pixel format and size is about.
VideoInfo plain_video(const std::string& codec, const std::string& pix_fmt, int width = 1920, int height = 1080) {
    VideoInfo video;
    video.codec_name = codec;
    video.pix_fmt = pix_fmt;
    video.width = width;
    video.height = height;
    video.profile = codec == "h264" ? "High" : "";
    video.film_grain = 0;
    return video;
}

TEST(Decisions, PixelFormatsAreReadAsThePythonAppReadsThem) {
    for (const Json& item : decisions()["pixel_formats"]) {
        const std::string format = item["format"].get<std::string>();
        EXPECT_EQ(bit_depth(format), item["bit_depth"].get<int>()) << format;
        EXPECT_EQ(hw_native_format(format), item["hw_native"].get<std::string>()) << format;
        EXPECT_EQ(downloads_from_gpu(format, 1920, 1080), item["downloads"][0].get<bool>()) << format;
        EXPECT_EQ(downloads_from_gpu(format, 853, 480), item["downloads"][1].get<bool>()) << format;
        EXPECT_EQ(downloads_from_gpu(format, 0, 0), item["downloads"][2].get<bool>()) << format;
    }
    for (const Json& item : decisions()["analysis"]) {
        EXPECT_EQ(analysis_pix_fmt(item["formats"].get<std::vector<std::string>>()), item["format"].get<std::string>());
    }
}

// MPEG-2 is decoded in software (gpu_decodes_exactly). The cases' NVIDIA GPUs take 10-bit H.264, as the RTX 50 series'
// decoder does (H264In444ProfilesIsGpuDecodedOnlyWhereItIsExact has the earlier ones).
TEST(Decisions, GpuDecodingIsChosenAsThePythonAppChoosesIt) {
    ASSERT_FALSE(decisions()["decode"].empty());
    for (const Json& item : decisions()["decode"]) {
        DecodingCapabilities capabilities;
        capabilities.nvidia_decodes_10bit_h264 = true;
        for (const Json& hwaccel : item["hwaccels"]) {
            capabilities.hwaccels.insert(hwaccel.get<std::string>());
        }
        for (const Json& vendor : item["vendors"]) {
            capabilities.vendors.push_back(vendor_named(vendor.get<std::string>()));
        }
        const std::optional<std::string> chosen =
            pick_decode(capabilities, vendor_named(item["vendor"].get<std::string>()),
                        plain_video(item["codec"].get<std::string>(), item["pix_fmt"].get<std::string>(),
                                    item["size"][0].get<int>(), item["size"][1].get<int>()));
        const std::optional<std::string> expected =
            item["hwaccel"].is_null() ? std::nullopt : std::optional<std::string>(item["hwaccel"].get<std::string>());
        EXPECT_EQ(chosen, expected) << item.dump();
    }
    for (const Json& item : decisions()["hwaccel_args"]) {
        const std::optional<std::string> hwaccel =
            item["hwaccel"].is_null() ? std::nullopt : std::optional<std::string>(item["hwaccel"].get<std::string>());
        EXPECT_EQ(hwaccel_args(hwaccel), item["args"].get<std::vector<std::string>>()) << item.dump();
    }
}

// A Mac's GPU decodes a video for a caller that allows it (all but
// playback's FFmpeg fallback) where FFmpeg has VideoToolbox and
// the GPU decodes the codec, in the 4:2:0 8- or 10-bit pictures at an even
// size the download takes; not otherwise.
// A resolution test's size from a width or a height typed: even, the picture's
// shape, within the widths the reference has, and none on a reference too small
// or too flat. A listed width keeps its name, and so its saved scores.
TEST(Decisions, AResolutionTestsSizeFollowsAWidthOrHeightTyped) {
    const Size film(3840, 2160);
    EXPECT_EQ(resample_size_for_height(720, film), Size(1280, 720));
    EXPECT_EQ(resample_size_for_width(1921, film), Size(1920, 1080));
    EXPECT_EQ(resample_size_for_width(99999, film), Size(3838, 2158));

    const Size portrait(1080, 1920);
    EXPECT_EQ(resample_size_for_height(1280, portrait), Size(720, 1280));
    EXPECT_EQ(resample_size_for_width(1, portrait), Size(16, 28));

    const Size scope(4096, 1712);
    EXPECT_EQ(resample_smallest_width(scope), 38);
    EXPECT_EQ(resample_size_for_width(1, scope), Size(38, 16));
    EXPECT_EQ(resample_size_for_height(418, scope), Size(1000, 418));

    EXPECT_GT(resample_smallest_width({17, 10}), resample_largest_width({17, 10}));
    EXPECT_GT(resample_smallest_width({300, 10}), resample_largest_width({300, 10}));

    EXPECT_EQ(resample_target_of_width(1920).label, "1080p");
    EXPECT_EQ(resample_target_of_width(1002).label, "1002w");
}

// Python's round() from the number's exact binary value: 2.5 is a true half, to
// even; 2.675 is just under its half.
TEST(Decisions, ABundledModelIsShownByItsVersion) {
    // VMAF v1's model is a file of the install's: shown as the version it
    // is, as libvmaf's own models are, whatever the path or its separators.
    EXPECT_EQ(model_shown("path=C:/Apps/VideoMetricsLab/resources/models/vmaf_v1.0.16/vmaf_v1.0.16_3d0h.json"),
              "version=vmaf_v1.0.16_3d0h");
    EXPECT_EQ(model_shown("path=C:\\Apps\\models\\vmaf_v1.0.16_hfr\\vmaf_v1.0.16_hfr_3d0h_2160.json"),
              "version=vmaf_v1.0.16_hfr_3d0h_2160");
    EXPECT_EQ(model_shown("version=vmaf_v0.6.1neg"), "version=vmaf_v0.6.1neg");
    // A model file of one's own keeps its path: it is what names it.
    EXPECT_EQ(model_shown("path=Y:/models/mine.json"), "path=Y:/models/mine.json");
    EXPECT_EQ(model_shown(""), "");
}

TEST(Decisions, RoundingIsPythons) {
    EXPECT_EQ(python_round(2.5, 0), 2.0);
    EXPECT_EQ(python_round(3.5, 0), 4.0);
    EXPECT_EQ(python_round(2.675, 2), 2.67);
}

// The names of full range are one test; an untagged video's rule differs by where
// it is read: for a video's own picture "unknown" counts as untagged.
TEST(Decisions, FullRangeByNameAndUntagged) {
    EXPECT_TRUE(is_full_range_name("jpeg"));
    EXPECT_FALSE(is_full_range_name("unknown"));
    VideoInfo video;
    video.pix_fmt = "yuvj420p";
    video.color_range = "unknown";
    EXPECT_TRUE(video.full_range());
    video.pix_fmt = "yuv420p";
    EXPECT_FALSE(video.full_range());
    video.color_range = "pc";
    EXPECT_TRUE(video.full_range());
}

TEST(Decisions, AMacsGpuDecodesWhereTheCallerAllowsIt) {
    DecodingCapabilities mac;
    mac.hwaccels = {"videotoolbox"};
    mac.videotoolbox_codecs = {"h264", "hevc", "mpeg2video"};
    const auto pick = [&mac](const std::string& codec, const std::string& pix_fmt, int width, MacGpuDecoding allowed,
                             GpuVendor vendor = GpuVendor::automatic) {
        return pick_decode(mac, vendor, plain_video(codec, pix_fmt, width), allowed);
    };
    EXPECT_EQ(pick("hevc", "yuv420p10le", 1920, MacGpuDecoding::on), "videotoolbox");
    EXPECT_EQ(pick("h264", "yuv420p", 1920, MacGpuDecoding::on), "videotoolbox");
    EXPECT_EQ(pick_decode(mac, GpuVendor::automatic, plain_video("hevc", "yuv420p10le")), "videotoolbox");
    EXPECT_EQ(pick_decode(mac, GpuVendor::automatic, plain_video("hevc", "yuv420p", 640, 360)), "videotoolbox");
    EXPECT_EQ(pick("hevc", "yuv420p", 1920, MacGpuDecoding::off), std::nullopt);
    EXPECT_EQ(pick("hevc", "yuv420p", 1920, MacGpuDecoding::on, GpuVendor::none), std::nullopt);
    EXPECT_EQ(pick("vp9", "yuv420p", 1920, MacGpuDecoding::on), std::nullopt);   // not this GPU's
    EXPECT_EQ(pick("ffv1", "yuv420p", 1920, MacGpuDecoding::on), std::nullopt);
    EXPECT_EQ(pick("mpeg2video", "yuv420p", 1920, MacGpuDecoding::on), std::nullopt);  // gpu_decodes_exactly
    EXPECT_EQ(pick("h264", "yuv420p10le", 1920, MacGpuDecoding::on), std::nullopt);  // 10-bit H.264
    EXPECT_EQ(pick("hevc", "yuv444p", 1920, MacGpuDecoding::on), std::nullopt);
    EXPECT_EQ(pick("hevc", "yuv420p", 1919, MacGpuDecoding::on), std::nullopt);
    mac.hwaccels.clear();  // an FFmpeg without VideoToolbox
    EXPECT_EQ(pick("hevc", "yuv420p", 1920, MacGpuDecoding::on), std::nullopt);
    EXPECT_EQ(hwaccel_args("videotoolbox"),
              (std::vector<std::string>{"-hwaccel", "videotoolbox", "-hwaccel_output_format", "videotoolbox_vld"}));
}

// ProRes 422 uses the in-app decoder. Support for 422 alone does not imply 4444 support.
TEST(Decisions, AMacsGpuDecodesProRes422) {
    DecodingCapabilities mac;
    mac.hwaccels = {"videotoolbox"};
    mac.videotoolbox_codecs = {"h264", "hevc", "prores"};
    VideoInfo video;
    video.codec_name = "prores";
    video.pix_fmt = "yuv422p10le";
    video.width = 1920;
    video.height = 1080;
    for (const char* profile : {"Proxy", "LT", "Standard", "HQ"}) {
        video.profile = profile;
        EXPECT_EQ(pick_decode(mac, GpuVendor::automatic, video), "videotoolbox") << profile;
    }
    EXPECT_EQ(pick_decode(mac, GpuVendor::automatic, video, MacGpuDecoding::on), "videotoolbox");
    EXPECT_EQ(pick_decode(mac, GpuVendor::automatic, video, MacGpuDecoding::off), std::nullopt);
    EXPECT_EQ(pick_decode(mac, GpuVendor::none, video), std::nullopt);
    EXPECT_EQ(ffmpeg_hwaccel("videotoolbox", video), std::nullopt);
    EXPECT_EQ(seek_safe_decoder("videotoolbox", video), std::nullopt);
    VideoInfo other = video;
    other.profile.clear();
    EXPECT_EQ(pick_decode(mac, GpuVendor::automatic, other), std::nullopt);
    other = video;
    other.profile = "4444";
    other.pix_fmt = "yuv444p12le";
    EXPECT_EQ(pick_decode(mac, GpuVendor::automatic, other), std::nullopt);
    other = video;
    other.codec_name = "hevc";
    EXPECT_EQ(pick_decode(mac, GpuVendor::automatic, other), std::nullopt);
    other.pix_fmt = "yuv420p10le";
    EXPECT_EQ(ffmpeg_hwaccel("videotoolbox", other), "videotoolbox");
    mac.videotoolbox_codecs.erase("prores");  // a plain M1
    EXPECT_EQ(pick_decode(mac, GpuVendor::automatic, video), std::nullopt);
    DecodingCapabilities pc;
    pc.hwaccels = {"cuda"};
    pc.vendors = {GpuVendor::nvidia};
    EXPECT_EQ(pick_decode(pc, GpuVendor::automatic, video), std::nullopt);
    pc.vulkan_prores = true;  // a graphics card FFmpeg's Vulkan decoder runs on
    EXPECT_EQ(pick_decode(pc, GpuVendor::automatic, video), "vulkan");
    EXPECT_EQ(pick_decode(pc, GpuVendor::automatic, video, MacGpuDecoding::off), std::nullopt);
    EXPECT_EQ(pick_decode(pc, GpuVendor::none, video), std::nullopt);
    EXPECT_EQ(ffmpeg_hwaccel("vulkan", video), std::nullopt);
    other.pix_fmt = "yuv422p10le";  // HEVC
    EXPECT_EQ(pick_decode(pc, GpuVendor::automatic, other), std::nullopt);
}

TEST(Decisions, ProRes4444UsesOnlyTheMatchingVideoToolboxProfileAndKeepsTwelveBits) {
    DecodingCapabilities mac;
    mac.hwaccels = {"videotoolbox"};
    mac.videotoolbox_prores_4444 = true;
    VideoInfo video;
    video.width = 1920;
    video.height = 1080;
    video.codec_name = "prores";
    video.profile = "4444";
    video.pix_fmt = "yuv444p12le";
    const auto decoder = pick_decode(mac, GpuVendor::automatic, video);
    EXPECT_EQ(decoder, "videotoolbox");
    EXPECT_EQ(ffmpeg_hwaccel(decoder, video), decoder);
    // Beside VideoToolbox the software decoder takes the other 12-bit video.
    const std::string apple(apple_decoder), software(software_decoder);
    EXPECT_EQ(app_decoders(video, video, {decoder, std::nullopt}), (std::pair{apple, software}));
    EXPECT_EQ(app_decoders(video, video, {std::nullopt, decoder}), (std::pair{software, apple}));
    EXPECT_EQ(hw_native_format(video.pix_fmt), "p416le");
    EXPECT_EQ(hw_native_format("yuva444p12le"), "ayuv64le");
    EXPECT_EQ(analysis_pix_fmt({video.pix_fmt, "yuv420p"}), "yuv420p12le");
    EXPECT_FALSE(ffmpeg_hwaccel("vulkan", video));
    EXPECT_FALSE(pick_decode(mac, GpuVendor::none, video));
    EXPECT_FALSE(pick_decode(mac, GpuVendor::automatic, video, MacGpuDecoding::off));
    video.profile = "XQ";
    EXPECT_FALSE(pick_decode(mac, GpuVendor::automatic, video));
    mac.videotoolbox_prores_xq = true;
    video.pix_fmt = "yuva444p12le";
    EXPECT_EQ(pick_decode(mac, GpuVendor::automatic, video), decoder);
    video.width = 1919;
    EXPECT_FALSE(pick_decode(mac, GpuVendor::automatic, video));
}

// D3D11VA, AMD's route, decodes a video only where the GPU offers a decoder
// profile for its codec, as a Radeon 8060S offers none for VC-1: FFmpeg's
// D3D11VA decoding would fail to start, and the run would retry it in
// software. Where the profiles are not known, every codec D3D11VA decodes.
TEST(Decisions, D3d11vaDecodesOnlyTheCodecsTheGpuHasADecoderFor) {
    DecodingCapabilities pc;
    pc.hwaccels = {"d3d11va"};
    pc.vendors = {GpuVendor::amd};
    EXPECT_EQ(pick_decode(pc, GpuVendor::amd, plain_video("vc1", "yuv420p")), "d3d11va");  // not known
    pc.d3d11va_codecs = std::set<std::string>{"h264", "hevc", "vp9", "av1"};
    EXPECT_EQ(pick_decode(pc, GpuVendor::amd, plain_video("vc1", "yuv420p")), std::nullopt);
    EXPECT_EQ(pick_decode(pc, GpuVendor::automatic, plain_video("vc1", "yuv420p")), std::nullopt);
    EXPECT_EQ(pick_decode(pc, GpuVendor::amd, plain_video("h264", "yuv420p")), "d3d11va");
    EXPECT_EQ(pick_decode(pc, GpuVendor::automatic, plain_video("hevc", "yuv420p10le")), "d3d11va");
}

// H.264 in a 4:4:4 profile (x264's lossless -qp 0 writes "High 4:4:4
// Predictive", in 4:2:0 too) is decoded on the GPU only by Apple's decoder and
// NVIDIA's of the RTX 50 series (the one that decodes 10-bit H.264), both
// checked bit-exact; Intel's and an RTX 3070's gave other pictures, and
// FFmpeg's D3D11VA refuses the profile. Other H.264 as before, and 10-bit
// lossless on the RTX 50 series' alone.
TEST(Decisions, H264In444ProfilesIsGpuDecodedOnlyWhereItIsExact) {
    DecodingCapabilities pc;
    pc.hwaccels = {"cuda", "qsv", "d3d11va"};
    pc.nvidia_decodes_10bit_h264 = true;
    VideoInfo video;
    video.codec_name = "h264";
    video.pix_fmt = "yuv420p";
    video.width = 1920;
    video.height = 1080;
    video.profile = "High 4:4:4 Predictive";
    EXPECT_EQ(pick_decode(pc, GpuVendor::nvidia, video), "cuda");
    for (const char* profile : {"High 4:4:4 Predictive", "High 4:4:4", "High 4:4:4 Intra", "CAVLC 4:4:4"}) {
        video.profile = profile;
        EXPECT_EQ(pick_decode(pc, GpuVendor::intel, video), std::nullopt) << profile;
        EXPECT_EQ(pick_decode(pc, GpuVendor::amd, video), std::nullopt) << profile;
    }
    EXPECT_EQ(software_decoding_reason(video, true),
              "only Apple's GPUs and NVIDIA's of the RTX 50 series decode H.264's CAVLC 4:4:4 profile exactly");
    video.profile = "High";
    EXPECT_EQ(pick_decode(pc, GpuVendor::intel, video), "qsv");
    EXPECT_EQ(pick_decode(pc, GpuVendor::amd, video), "d3d11va");
    video.profile.clear();  // not probed: taken as 4:4:4
    EXPECT_EQ(pick_decode(pc, GpuVendor::intel, video), std::nullopt);
    EXPECT_EQ(pick_decode(pc, GpuVendor::nvidia, video), "cuda");
    EXPECT_EQ(software_decoding_reason(video, true),
              "its H.264 profile is not known (a run saved before 2.3) and may be a lossless 4:4:4 one, which only "
              "Apple's GPUs and NVIDIA's of the RTX 50 series decode exactly");
    video.profile = "High 4:4:4 Predictive";
    video.pix_fmt = "yuv420p10le";
    EXPECT_EQ(pick_decode(pc, GpuVendor::nvidia, video), "cuda");
#ifdef __APPLE__
    EXPECT_EQ(software_decoding_reason(video, true),
              "the Mac's GPU decoder (VideoToolbox) does not decode H.264 deeper than 8 bits");
#else
    EXPECT_EQ(software_decoding_reason(video, true),
              "only NVIDIA's GPUs (the RTX 50 series) decode H.264 deeper than 8 bits");
#endif
    // An NVIDIA decoder before the RTX 50 series (8-bit H.264 only), or one not
    // asked: lossless and 10-bit H.264 in software, other H.264 on it still.
    for (const std::optional<bool> known : {std::optional<bool>(false), std::optional<bool>()}) {
        pc.nvidia_decodes_10bit_h264 = known;
        video.pix_fmt = "yuv420p10le";
        EXPECT_EQ(pick_decode(pc, GpuVendor::nvidia, video), std::nullopt);
        video.pix_fmt = "yuv420p";
        EXPECT_EQ(pick_decode(pc, GpuVendor::nvidia, video), std::nullopt);
        video.profile.clear();
        EXPECT_EQ(pick_decode(pc, GpuVendor::nvidia, video), std::nullopt);
        video.profile = "High";
        EXPECT_EQ(pick_decode(pc, GpuVendor::nvidia, video), "cuda");
        video.profile = "High 4:4:4 Predictive";
    }
    DecodingCapabilities mac;
    mac.hwaccels = {"videotoolbox"};
    mac.videotoolbox_codecs = {"h264"};
    video.pix_fmt = "yuv420p";
    EXPECT_EQ(pick_decode(mac, GpuVendor::automatic, video, MacGpuDecoding::on), "videotoolbox");
}

// Monochrome H.264, reported as 4:2:0, is decoded in software on every
// maker's GPU: an RTX 5090 leaves its chroma unset.
TEST(Decisions, MonochromeH264IsDecodedInSoftware) {
    DecodingCapabilities pc;
    pc.hwaccels = {"cuda", "qsv", "d3d11va"};
    pc.nvidia_decodes_10bit_h264 = true;
    DecodingCapabilities mac;
    mac.hwaccels = {"videotoolbox"};
    mac.videotoolbox_codecs = {"h264"};
    VideoInfo video;
    video.codec_name = "h264";
    video.pix_fmt = "yuv420p";
    video.width = 1920;
    video.height = 1080;
    video.profile = "High";
    video.monochrome_h264 = true;
    for (const GpuVendor vendor : {GpuVendor::nvidia, GpuVendor::intel, GpuVendor::amd}) {
        EXPECT_EQ(pick_decode(pc, vendor, video), std::nullopt);
    }
    EXPECT_EQ(pick_decode(mac, GpuVendor::automatic, video, MacGpuDecoding::on), std::nullopt);
    EXPECT_EQ(software_decoding_reason(video, true),
              "it is monochrome H.264: GPU decoders are not known to give its gray chroma (an RTX 5090's leaves it "
              "unset)");
}

// 4:2:2 and 4:4:4 go to the chosen maker's decoder where it says it takes them, never to another maker's nor where
// FFmpeg is to decode, and not from H.264's 4:4:4 profiles. Where that decoder then refuses or fails, the pass is
// made again with those videos on the CPU, and the other where it was unless the GPU was found wrong.
TEST(Decisions, OtherChromaGoesToADecoderThatTakesIt) {
    DecodingCapabilities pc;
    pc.hwaccels = {"cuda", "qsv"};
    pc.vendors = {GpuVendor::nvidia, GpuVendor::intel};
    pc.other_chroma = {{"cuda", {"h264 yuv422p", "hevc yuv422p10le"}}, {"qsv", {"hevc yuv444p"}}};
    const auto picked = [&](const char* codec, const char* pix_fmt, GpuVendor vendor = GpuVendor::automatic,
                            const char* profile = "High 4:2:2", MacGpuDecoding mac = MacGpuDecoding::on,
                            const char* field_order = "progressive", int width = 1920, int height = 1080) {
        VideoInfo video;
        video.codec_name = codec;
        video.pix_fmt = pix_fmt;
        video.profile = profile;
        video.field_order = field_order;
        video.width = width;
        video.height = height;
        return pick_decode(pc, vendor, video, mac);
    };
    EXPECT_EQ(picked("h264", "yuvj422p"), "cuda");
    EXPECT_EQ(picked("hevc", "yuv422p10le"), "cuda");
    EXPECT_EQ(picked("hevc", "yuv422p10le", GpuVendor::intel), std::nullopt);
    EXPECT_EQ(picked("hevc", "yuv444p"), std::nullopt);  // Intel's takes it, but NVIDIA's is chosen
    EXPECT_EQ(picked("hevc", "yuv444p", GpuVendor::intel), "qsv");
    EXPECT_EQ(picked("hevc", "yuv422p10le", GpuVendor::nvidia, "Rext", MacGpuDecoding::off), std::nullopt);
    pc.nvidia_decodes_10bit_h264 = true;  // an RTX 50 series, which takes the 4:4:4 profile in 4:2:0
    EXPECT_EQ(picked("h264", "yuv422p", GpuVendor::nvidia, "High 4:4:4 Predictive"), std::nullopt);
    EXPECT_EQ(picked("h264", "yuv422p", GpuVendor::nvidia, ""), std::nullopt);
    EXPECT_EQ(picked("h264", "yuv422p", GpuVendor::nvidia, "High 4:2:2", MacGpuDecoding::on, "tt"), std::nullopt);

    // A Mac's decodes H.265's, at any size
    pc.hwaccels = {"videotoolbox"};
    pc.vendors = {};
    pc.videotoolbox_codecs = {"hevc", "h264"};
    pc.other_chroma = {{"videotoolbox", {"hevc yuv444p10le"}}};
    const auto mac_picks = [&](const char* codec, const char* pix_fmt, MacGpuDecoding mac, int width, int height) {
        return picked(codec, pix_fmt, GpuVendor::automatic, "Rext", mac, "progressive", width, height);
    };
    EXPECT_EQ(mac_picks("hevc", "yuv444p10le", MacGpuDecoding::on, 3840, 1600), "videotoolbox");
    EXPECT_EQ(mac_picks("hevc", "yuv444p10le", MacGpuDecoding::on, 1920, 1080), "videotoolbox");
    EXPECT_EQ(mac_picks("hevc", "yuv444p10le", MacGpuDecoding::off, 3840, 1600), std::nullopt);
    EXPECT_EQ(mac_picks("h264", "yuv422p", MacGpuDecoding::on, 3840, 1600), std::nullopt);
    // Nor interlaced H.264
    EXPECT_EQ(picked("h264", "yuv420p", GpuVendor::automatic, "High"), "videotoolbox");
    EXPECT_EQ(picked("h264", "yuv420p", GpuVendor::automatic, "High", MacGpuDecoding::on, "tt"), std::nullopt);

    VideoInfo reference, test;
    reference.pix_fmt = "yuv422p10le";
    test.pix_fmt = "yuv420p10le";
    const HardwareDecoding both{"cuda", "cuda"};
    EXPECT_EQ(other_chroma_on_the_cpu(both, reference, test, false), (HardwareDecoding{std::nullopt, "cuda"}));
    EXPECT_EQ(other_chroma_on_the_cpu(both, reference, test, true), HardwareDecoding{});
    EXPECT_EQ(other_chroma_on_the_cpu({std::nullopt, "cuda"}, reference, test, false), std::nullopt);
    EXPECT_EQ(other_chroma_on_the_cpu(both, test, test, false), std::nullopt);
    EXPECT_EQ(seek_safe_decoder("qsv", reference), std::nullopt);  // FFmpeg's decoding takes 4:2:0 alone
}

// A pass says why each video it decoded in software was: VVdeC's for VVC, a
// rule, the GPU's video decoding having failed in the run, or no decoder
// here; nothing for a video on the GPU, or for a pass without a plan.
TEST(Decisions, APassSaysWhyEachVideoItDecodedInSoftwareWas) {
    VideoInfo h264;
    h264.codec_name = "h264";
    h264.pix_fmt = "yuv420p";
    h264.width = 1920;
    h264.height = 1080;
    h264.profile = "High";
    VideoInfo vvc = h264;
    vvc.codec_name = "vvc";
    VideoInfo monochrome = h264;
    monochrome.monochrome_h264 = true;
    const HardwareDecoding software{};
    EXPECT_EQ(software_decoding_why(std::nullopt, h264, monochrome, true, std::nullopt), SoftwareDecodingWhy{});
    // A rule comes before the run's failure.
    EXPECT_EQ(software_decoding_why(HardwareDecoding{"cuda", std::nullopt}, h264, monochrome, true, "it hung"),
              (SoftwareDecodingWhy{"", software_decoding_reason(monochrome, true)}));
    EXPECT_EQ(software_decoding_why(software, vvc, h264, true, "it hung"),
              (SoftwareDecodingWhy{"VVdeC decodes it on the CPU",
                                   "the GPU's video decoding failed in this run (it hung)"}));
    EXPECT_EQ(software_decoding_why(software, h264, h264, true, std::nullopt).distorted,
              "no GPU decoder here for h264");
    EXPECT_EQ(software_decoding_why(software, h264, h264, false, "it hung"),
              (SoftwareDecodingWhy{"GPU decoding is off", "GPU decoding is off"}));
}

// A saved run's video without a profile takes the one its file is read with
// again, and nothing else; one with a profile, or another file or codec,
// keeps what it had.
TEST(Decisions, ASavedVideoTakesOnlyTheProfileReadFromItsFile) {
    VideoInfo saved;
    saved.path = "E:/videos/source.mkv";
    saved.codec_name = "h264";
    saved.width = 1920;
    VideoInfo read = saved;
    read.profile = "High";
    read.width = 3840;  // the file's details now: not taken
    read.start_offset = 0.5;
    EXPECT_TRUE(take_read_details(saved, read));
    EXPECT_EQ(saved.profile, "High");
    EXPECT_EQ(saved.start_offset, 0.5);
    EXPECT_EQ(saved.width, 1920);
    read.profile = "High 4:4:4 Predictive";
    EXPECT_FALSE(take_read_details(saved, read));  // it has one
    EXPECT_EQ(saved.profile, "High");

    read.file_start_seconds = -0.25;
    EXPECT_TRUE(take_read_details(saved, read));
    EXPECT_EQ(saved.file_start_seconds, -0.25);
    read.file_start_seconds.reset();
    EXPECT_TRUE(take_read_details(saved, read));
    EXPECT_FALSE(saved.file_start_seconds);

    saved.profile.clear();
    VideoInfo other = read;
    other.path = "E:/videos/test.mkv";
    EXPECT_FALSE(take_read_details(saved, other));
    other = read;
    other.codec_name = "hevc";
    EXPECT_FALSE(take_read_details(saved, other));
    EXPECT_EQ(saved.profile, "");

    // Monochrome, which a run saved before 2.5 does not say, is taken; a
    // reading that did not look (false) never clears it.
    read.profile.clear();
    read.monochrome_h264 = true;
    EXPECT_TRUE(take_read_details(saved, read));
    EXPECT_TRUE(saved.monochrome_h264);
    read.monochrome_h264 = false;
    EXPECT_FALSE(take_read_details(saved, read));
    EXPECT_TRUE(saved.monochrome_h264);
    read.vvc_palette = true;  // likewise
    EXPECT_TRUE(take_read_details(saved, read));
    EXPECT_TRUE(saved.vvc_palette);
}

// A saved result's video, its file just read again (its scores were saved for
// this very file), is the file as read now: the reading knows what saved
// scores do not keep (the lead-in, the container) and the bitrate and film
// grain as read now. Only the size the run scaled its frames to stays.
TEST(Decisions, ASavedResultsVideoIsItsFileAsReadNow) {
    VideoInfo saved;
    saved.path = "E:/videos/moved from here/test.mkv";
    saved.duration = 10.302;
    saved.scaled_to = std::pair(1920, 1080);
    VideoInfo read;
    read.path = "E:/videos/test.mkv";
    read.duration = 10.302;
    read.lead_in = 0.167;
    read.format_name = "matroska,webm";
    read.bit_rate = 1'500'000;
    read.film_grain = 1u;
    saved.take_current_reading(read);
    EXPECT_EQ(saved.path, read.path);
    EXPECT_EQ(saved.lead_in, 0.167);
    EXPECT_EQ(saved.format_name, "matroska,webm");
    EXPECT_EQ(saved.bit_rate, 1'500'000);
    EXPECT_EQ(saved.film_grain, 1u);
    EXPECT_EQ(saved.scaled_to, std::pair(1920, 1080));
}

TEST(Decisions, FrameRatesBecomeThePythonAppsFractions) {
    for (const Json& item : decisions()["fractions"]) {
        const double rate = *test::reference_number(item["value"]);
        const Rational fraction = limit_denominator(rate);
        EXPECT_EQ(fraction.numerator, item["fraction"][0].get<long long>()) << item["value"];
        EXPECT_EQ(fraction.denominator, item["fraction"][1].get<long long>()) << item["value"];
    }
}

TEST(Decisions, AFrameLimitKeepsThePythonAppsFrames) {
    for (const Json& item : decisions()["within"]) {
        const std::optional<std::string> limit =
            item["limit"].is_null() ? std::nullopt : std::optional<std::string>(item["limit"].get<std::string>());
        const Rational rate{item["rate"][0].get<long long>(), item["rate"][1].get<long long>()};
        const std::optional<long long> frames = frames_within(limit, rate);
        EXPECT_EQ(frames.has_value(), !item["frames"].is_null()) << item.dump();
        if (frames) {
            EXPECT_EQ(*frames, item["frames"].get<long long>()) << item.dump();
        }
    }
}

TEST(Decisions, FramesArePairedAsThePythonAppPairsThem) {
    const Json& expected = decisions()["frame_filters"];
    const Rational rate{24000, 1001};
    EXPECT_EQ(framesync_opts(), expected["framesync"].get<std::vector<std::string>>());
    EXPECT_EQ(numbering_filters(rate), expected["numbering"].get<std::vector<std::string>>());
}

VideoInfo video_from(const Json& item) {
    VideoInfo info;
    info.path = platform::path_from_text(item["path"].get<std::string>());
    info.width = 1920;
    info.height = 1080;
    info.fps = *test::reference_number(item["fps"]);
    info.duration = *test::reference_number(item["duration"]);
    info.nominal_fps = *test::reference_number(item["nominal_fps"]);
    info.format_name = item["format_name"].get<std::string>();
    info.codec_name = item["codec_name"].get<std::string>();
    return info;
}

// Why pair_problem refuses a pair, as the user reads it; empty where it does not.
template <typename... Range>
std::string refusal(const VideoInfo& source, const VideoInfo& test, const Range&... range) {
    const std::optional<PairProblem> problem = pair_problem(source, test, range...);
    return problem ? problem->text : "";
}

TEST(Decisions, TwoVideosAreRefusedAsThePythonAppRefusesThem) {
    for (const Json& item : decisions()["pairs"]) {
        SCOPED_TRACE(item["name"].get<std::string>());
        EXPECT_EQ(refusal(video_from(item["source"]), video_from(item["test"]), 0, item["range_end"].get<long long>()),
                  item["problem"].is_null() ? "" : item["problem"].get<std::string>());
    }
}

// A range must end after it starts and start within both videos, and needs
// their frame rates to count its frames; with no end, the videos must last
// as long.
TEST(Decisions, ARangeIsRefusedWhereItCannotBeCompared) {
    VideoInfo source;
    source.fps = 24.0;
    source.duration = 60.0;
    VideoInfo shorter = source;
    shorter.duration = 30.0;
    EXPECT_EQ(refusal(source, source, 20, 10), "The range ends before it starts.");
    EXPECT_EQ(refusal(source, shorter, 40, 50), "The range starts after the end of one of the videos.");
    EXPECT_EQ(refusal(source, shorter, 10, 20), "");
    EXPECT_TRUE(refusal(source, shorter, 10, 0).starts_with("Durations do not match"));
    EXPECT_TRUE(pair_problem(source, shorter, 10, 0)->lengths_alone);
    EXPECT_FALSE(pair_problem(source, shorter, 40, 0)->lengths_alone);  // starts past the shorter's end
    VideoInfo no_rate = source;
    no_rate.fps = 0.0;
    EXPECT_EQ(refusal(no_rate, no_rate, 10, 20), "A range needs the videos' frame rates, which are not known.");
}

// Lengths count from each video's first frame, as its frames are paired: a
// Matroska cut whose first frame comes at 0.167 s, 712 frames at 24 fps
// (29.833 s from the file's zero), lasts as long as its re-encode starting
// at 0 (29.667 s). Without that lead-in, the same 0.167 s is a difference.
TEST(Decisions, LengthsCountFromEachVideosFirstFrame) {
    VideoInfo cut;
    cut.fps = 24.0;
    cut.duration = 29.833;
    cut.lead_in = 0.167;
    VideoInfo encode = cut;
    encode.duration = 29.667;
    encode.lead_in = 0.0;
    EXPECT_EQ(refusal(cut, encode, 0, 0), "");
    VideoInfo longer = encode;
    longer.duration = 29.833;
    EXPECT_TRUE(refusal(longer, encode, 0, 0).starts_with("Durations do not match (29.833 vs 29.667"));
}

// A range of frames: it must end after it starts, start within both videos
// and end no later than the shorter one's last frame.
TEST(Decisions, ARangeOfFramesIsRefusedWhereItCannotBeCompared) {
    VideoInfo source;
    source.fps = 50.0;
    source.duration = 10.0;  // 500 frames
    VideoInfo shorter = source;
    shorter.duration = 4.0;  // 200 frames
    EXPECT_EQ(refusal(source, shorter, ComparedRange{100, 50, RangeUnit::frames}),
              "The range ends before it starts.");
    EXPECT_EQ(refusal(source, shorter, ComparedRange{200, 0, RangeUnit::frames}),
              "The range starts after the end of one of the videos.");
    EXPECT_EQ(refusal(source, shorter, ComparedRange{100, 201, RangeUnit::frames}),
              "The range extends beyond the end of one of the videos.");
    EXPECT_EQ(refusal(source, shorter, ComparedRange{100, 200, RangeUnit::frames}), "");
    EXPECT_EQ(refusal(source, shorter, ComparedRange{0, 1, RangeUnit::frames}), "");
    EXPECT_TRUE(
        refusal(source, shorter, ComparedRange{100, 0, RangeUnit::frames}).starts_with("Durations do not match"));
}

// Video Compare places a raw stream's frames by its rate: it refuses one
// whose rate is not known or differs from the reference's, but a raw stream
// shorter than the reference is shown, as any shorter pair is.
TEST(Decisions, VideoCompareRefusesARawStreamOnlyForItsFrameRate) {
    VideoInfo reference;
    reference.fps = reference.nominal_fps = 60.0;
    reference.duration = 10.0;
    VideoInfo raw;
    raw.format_name = "vvc";
    raw.nb_frames = 80;
    EXPECT_EQ(untimed_pair_problem(reference, raw), frame_rate_unknown_problem(raw));
    raw.set_frame_rate(60.0);
    EXPECT_EQ(untimed_pair_problem(reference, raw), std::nullopt);
    raw.set_frame_rate(50.0);
    EXPECT_TRUE(untimed_pair_problem(reference, raw)->starts_with("Frame rates do not match"));
}

// A range is counted in frames: one ending within the shorter video's last,
// partial second compares to its end (a 300-frame encode, 12.5 s at
// 24000/1001, to 13 s), whichever of the two is shorter, and one whose
// last second has none of its frames (288 frames last 12.012 s, none in
// second 12) is refused. Below 1 fps a second may have no frame at all.
TEST(Decisions, ARangeEndingInAVideosLastPartialSecondComparesToItsEnd) {
    VideoInfo source;
    source.fps = 24000.0 / 1001.0;
    source.duration = 60.0;
    VideoInfo encode = source;
    encode.duration = 300 * 1001.0 / 24000.0;
    EXPECT_EQ(refusal(source, encode, 0, 13), "");
    EXPECT_EQ(refusal(source, encode, 12, 13), "");
    EXPECT_EQ(refusal(encode, source, 0, 13), "");
    EXPECT_EQ(refusal(source, encode, 0, 14), "The range extends beyond the end of one of the videos.");
    VideoInfo whole_seconds = source;
    whole_seconds.duration = 288 * 1001.0 / 24000.0;
    EXPECT_EQ(refusal(source, whole_seconds, 0, 12), "");
    EXPECT_EQ(refusal(source, whole_seconds, 0, 13), "The range extends beyond the end of one of the videos.");
    EXPECT_EQ(refusal(source, whole_seconds, 12, 13), "The range starts after the end of one of the videos.");
    EXPECT_EQ(refusal(source, whole_seconds, 12, 0), "The range starts after the end of one of the videos.");
    VideoInfo slides;
    slides.fps = 0.5;
    slides.duration = 6.0;  // frames at 0, 2 and 4 s
    EXPECT_EQ(refusal(slides, slides, 1, 2), "The range contains no frame of the videos.");
    EXPECT_EQ(refusal(slides, slides, 1, 3), "");
    // Milliseconds, as the frames in them: between two frames, none; past
    // the shorter video's frames, beyond its end (288 frames end at 12.012 s).
    EXPECT_EQ(refusal(slides, slides, ComparedRange{500, 1500, RangeUnit::milliseconds}),
              "The range contains no frame of the videos.");
    EXPECT_EQ(refusal(slides, slides, ComparedRange{500, 2500, RangeUnit::milliseconds}), "");
    EXPECT_EQ(refusal(source, whole_seconds, ComparedRange{11500, 12011, RangeUnit::milliseconds}), "");
    EXPECT_EQ(refusal(source, whole_seconds, ComparedRange{11500, 12013, RangeUnit::milliseconds}),
              "The range extends beyond the end of one of the videos.");
    EXPECT_EQ(refusal(source, whole_seconds, ComparedRange{2500, 1500, RangeUnit::milliseconds}),
              "The range ends before it starts.");
}

TEST(Decisions, ShapesAndComparedSizesAreThePythonAppsOwn) {
    for (const Json& item : decisions()["shapes"]) {
        VideoInfo info;
        info.width = item["width"].get<int>();
        info.height = item["height"].get<int>();
        info.sar = item["sar"].get<std::string>();
        EXPECT_EQ(display_aspect_ratio(info), *test::reference_number(item["aspect"])) << item.dump();
    }
    for (const Json& item : decisions()["compared"]) {
        VideoInfo source;
        source.width = item["source"][0].get<int>();
        source.height = item["source"][1].get<int>();
        VideoInfo test;
        test.width = item["test"][0].get<int>();
        test.height = item["test"][1].get<int>();
        const ScaleDirection direction = item["direction"].get<std::string>() == "distorted_to_source"
                                             ? ScaleDirection::distorted_to_source
                                             : ScaleDirection::source_to_distorted;
        const Size size = compared_dimensions(source, test, direction);
        EXPECT_EQ(size.first, item["size"][0].get<int>()) << item.dump();
        EXPECT_EQ(size.second, item["size"][1].get<int>()) << item.dump();
    }
}

// The 853x480 source's 1706x960 test video has the source's box scaled exactly
// (AScaledTestVideosBoxLinesUpWithTheSourcesRowForRow).
TEST(Decisions, BlackBarBoxesCoverTheSamePicture) {
    ASSERT_FALSE(decisions()["common_picture"].empty());
    const auto box = [](const Json& values) {
        return values.is_null() ? std::nullopt
                                : std::optional<CropBox>(CropBox{values[0].get<int>(), values[1].get<int>(),
                                                                 values[2].get<int>(), values[3].get<int>()});
    };
    for (const Json& item : decisions()["common_picture"]) {
        VideoInfo source;
        source.width = item["source"][0].get<int>();
        source.height = item["source"][1].get<int>();
        VideoInfo test;
        test.width = item["test"][0].get<int>();
        test.height = item["test"][1].get<int>();
        const auto [shared_source, shared_test] =
            common_picture(source, test, box(item["source_box"]), box(item["test_box"]));
        EXPECT_EQ(shared_source, box(item["shared"][0])) << item.dump();
        EXPECT_EQ(shared_test, box(item["shared"][1])) << item.dump();
    }
}

// A crop entered by hand (Manual, --source-crop): read as top:bottom:left:right, cut as entered with nothing
// detected, refused where it cannot be cut, and given back from a detected box to start from.
TEST(Decisions, ACropEnteredByHandIsCutAsEntered) {
    EXPECT_EQ(parse_crop_edges("22:22:0:0"), (CropEdges{22, 22, 0, 0}));
    EXPECT_EQ(parse_crop_edges("16384:0:0:0"), (CropEdges{16384, 0, 0, 0}));      // crop_edge_range's most
    static_assert(even_crop_edge(21).lines == 22 && even_crop_edge(21).rounded);  // as both programs take it
    static_assert(even_crop_edge(22).lines == 22 && !even_crop_edge(22).rounded);
    for (const char* wrong : {"22:22:0", "22:22:0:0:0", "a:b:c:d", "-2:0:0:0", "", "16385:0:0:0"}) {
        EXPECT_EQ(parse_crop_edges(wrong), std::nullopt) << wrong;
    }
    VideoInfo hd;
    hd.width = 1920;
    hd.height = 1080;
    EXPECT_EQ(box_from_edges({22, 22, 0, 0}, hd, "the source"), (CropBox{1920, 1036, 0, 22}));
    EXPECT_EQ(box_from_edges({}, hd, "the source"), std::nullopt);
    EXPECT_THROW(box_from_edges({21, 21, 0, 0}, hd, "the source"), CropEntryError);   // odd lines
    EXPECT_THROW(box_from_edges({540, 530, 0, 0}, hd, "the source"), CropEntryError);  // under 16 rows left
    // An odd-sized frame's box is even-sized, and its edges give it back
    VideoInfo odd;
    odd.width = 853;
    odd.height = 481;
    const std::optional<CropBox> box = box_from_edges({2, 2, 0, 0}, odd, "the source");
    EXPECT_EQ(box, (CropBox{852, 476, 0, 2}));
    EXPECT_EQ(box_from_edges(edges_of_box(*box, odd), odd, "the source"), box);
    // Nothing entered still leaves out its odd lines, as every other crop entered does
    EXPECT_EQ(box_from_edges({}, odd, "the source"), (CropBox{852, 480, 0, 0}));
    // Nothing is detected (no FFmpeg is run): the test video, given no crop, is compared whole
    const auto [source_crop, test_crop] = crops_for(CropChoice(CropMode::manual, {22, 22, 0, 0}), "no ffmpeg", hd, hd,
                                                    CancelToken(), std::nullopt, std::nullopt, "bicubic");
    EXPECT_EQ(source_crop, (CropBox{1920, 1036, 0, 22}));
    EXPECT_EQ(test_crop, std::nullopt);
}

// A crop a few lines off from the encode's (issue #12: 1920x1040 against a 1920x1036 encode) is said; a real
// difference in size, or two pictures that were not cropped, is not.
TEST(Decisions, ACropAFewLinesOffIsSaid) {
    VideoInfo source;
    source.width = 1920;
    source.height = 1080;
    VideoInfo encode;
    encode.width = 1920;
    encode.height = 1036;
    const std::optional<NearMissCrop> near = near_miss_crop(source, encode, CropBox{1920, 1040, 0, 20}, std::nullopt,
                                                            ScaleDirection::source_to_distorted);
    ASSERT_TRUE(near);
    EXPECT_TRUE(near->source_scaled);
    EXPECT_EQ(near->scaled, (Size{1920, 1040}));
    EXPECT_EQ(near->target, (Size{1920, 1036}));
    EXPECT_FALSE(near_miss_crop(source, encode, CropBox{1920, 1036, 0, 22}, std::nullopt,
                                ScaleDirection::source_to_distorted));  // the same picture
    VideoInfo smaller = encode;
    smaller.width = 1280;
    smaller.height = 690;
    EXPECT_FALSE(near_miss_crop(source, smaller, CropBox{1920, 1036, 0, 22}, std::nullopt,
                                ScaleDirection::source_to_distorted));  // a real downscale
    VideoInfo uncropped = encode;
    uncropped.height = 1072;
    EXPECT_FALSE(near_miss_crop(source, uncropped, std::nullopt, std::nullopt, ScaleDirection::source_to_distorted));
}

// Before a run, the Videos list said a letterboxed 1920x1080 reference was scaled to a 1918x958 encode cut of its
// bars (the run cuts them instead), as only a difference in one dimension was taken for bars. Pictures of different
// shapes, or a few lines apart, may be bars; an anamorphic picture the same shape as the other is scaled; with no
// bars to find, the run refuses different shapes.
TEST(Decisions, BeforeARunBarsAreToldByThePicturesShapes) {
    const auto video = [](int width, int height, const char* sar) {
        VideoInfo info;
        info.width = width;
        info.height = height;
        info.sar = sar;
        return info;
    };
    const VideoInfo letterboxed = video(1920, 1080, "1:1");
    const VideoInfo cut_of_its_bars = video(1918, 958, "1:1");
    EXPECT_EQ(unrun_sizes(letterboxed, cut_of_its_bars, std::nullopt, std::nullopt, true), UnrunSizes::bars_decide);
    EXPECT_EQ(unrun_sizes(letterboxed, video(1920, 1036, "1:1"), std::nullopt, std::nullopt, true),
              UnrunSizes::bars_decide);
    EXPECT_EQ(unrun_sizes(letterboxed, video(1440, 1080, "4:3"), std::nullopt, std::nullopt, true),
              UnrunSizes::scaled);  // anamorphic: the same shape, though the heights match
    EXPECT_EQ(unrun_sizes(letterboxed, video(1280, 720, "1:1"), std::nullopt, std::nullopt, true), UnrunSizes::scaled);
    EXPECT_EQ(unrun_sizes(letterboxed, video(1920, 1076, "1:1"), std::nullopt, std::nullopt, true),
              UnrunSizes::bars_decide);  // the same shape, two lines off each edge: a thin bar or a scaling
    EXPECT_EQ(unrun_sizes(letterboxed, cut_of_its_bars, std::nullopt, std::nullopt, false), UnrunSizes::refused);
    // Crops entered by hand that cut the bars: the same shape, scaled by two columns.
    EXPECT_EQ(unrun_sizes(letterboxed, cut_of_its_bars, CropBox{1920, 958, 0, 62}, std::nullopt, false),
              UnrunSizes::scaled);
}

TEST(Decisions, AScaledTestVideosBoxLinesUpWithTheSourcesRowForRow) {
    // 2/3 of the size: each box rounded on its own put the test picture's top at row 46, the source's row 69, not
    // 68; on one grid both are cut to rows the scaling maps onto each other.
    const auto [source, test] = common_picture(video(3840, 2160), video(2560, 1440), CropBox{3840, 2024, 0, 68},
                                               CropBox{2560, 1352, 0, 44});
    const CropBox source_rows{3840, 2016, 0, 72};
    const CropBox test_rows{2560, 1344, 0, 48};
    EXPECT_EQ(source, source_rows);
    EXPECT_EQ(test, test_rows);
    // Sizes only nearly one ratio apart: each box rounded on its own, as before.
    const CropBox bars{1920, 800, 0, 140};
    const auto [near_source, near_test] =
        common_picture(video(1920, 1080), video(1366, 768), bars, CropBox{1366, 570, 0, 99});
    const CropBox near_rows{1366, 568, 0, 100};
    EXPECT_EQ(near_source, bars);
    EXPECT_EQ(near_test, near_rows);
}

// Issue #18: an encode cropped when it was made (HandBrake's crop, FFmpeg's crop filter) is the source's picture at
// the same size, though its frame is a fraction of a percent from the source's in shape: compared as it is, never
// read as the source scaled.
TEST(Decisions, AnEncodeCroppedWhenItWasMadeIsComparedAtItsOwnSize) {
    const VideoInfo hd = video(1920, 1080);
    // A 1-row line at the bottom, cut to HandBrake's 0/2/0/0: the test's whole frame, not 1920x1076.
    const CropBox picture{1920, 1078, 0, 0};
    const VideoInfo cut = video(1920, 1078);
    EXPECT_EQ(common_picture(hd, cut, picture, picture), std::pair(std::optional(picture), std::optional(picture)));
    // As black bars Source only cuts it, so the two share their saved scores (auto_folder_for_source_only).
    EXPECT_EQ(test_crop_beside_source_box(picture, cut), std::nullopt);
    // Bars of its own left after 2 rows were cut at the bottom, or at the top: each box as detected.
    const CropBox bars{1920, 800, 0, 140};
    EXPECT_EQ(common_picture(hd, cut, bars, bars), std::pair(std::optional(bars), std::optional(bars)));
    const CropBox raised{1920, 800, 0, 138};
    EXPECT_EQ(common_picture(hd, cut, bars, raised), std::pair(std::optional(bars), std::optional(raised)));
    // A box further off than the rows cut cannot be this encode's: the picture both show, as before.
    const CropBox too_high{1920, 800, 0, 137};
    EXPECT_NE(common_picture(hd, cut, bars, too_high).second, std::optional(too_high));
}

// Frame Compare's crops for a pair not scored yet (crops_of_files): a file's
// box may be unknown, its detection failed; nothing here needs pictures.
TEST(Decisions, CropsOfFilesWithABoxUnknown) {
    const VideoInfo source = video(1920, 1080, "source.mkv");
    const VideoInfo test = video(1280, 720, "test.mkv");
    const CropBox bars{1920, 800, 0, 140};
    const CropBox test_bars{1280, 534, 0, 93};
    using Crops = std::pair<std::optional<CropBox>, std::optional<CropBox>>;
    // One file with itself keeps each box; Source only without the source's box cuts nothing.
    EXPECT_EQ(crops_of_files(CropMode::automatic, source, source, bars, std::nullopt), Crops(bars, std::nullopt));
    EXPECT_EQ(crops_of_files(CropMode::source_only, source, test, std::nullopt, test_bars), Crops());
    // Auto with either box unknown, and both known: the picture both show.
    EXPECT_EQ(crops_of_files(CropMode::automatic, source, test, bars, std::nullopt),
              common_picture(source, test, bars, std::nullopt));
    EXPECT_EQ(crops_of_files(CropMode::automatic, source, test, std::nullopt, test_bars),
              common_picture(source, test, std::nullopt, test_bars));
    EXPECT_EQ(crops_of_files(CropMode::automatic, source, test, bars, test_bars),
              common_picture(source, test, bars, test_bars));
    // Source only: the source's box beside the test's full frame.
    EXPECT_EQ(crops_of_files(CropMode::source_only, source, test, bars, test_bars),
              Crops(bars, test_crop_beside_source_box(bars, test)));
    EXPECT_FALSE(crops_need_pictures(CropMode::automatic, source, test, bars, std::nullopt));
    EXPECT_FALSE(crops_need_pictures(CropMode::automatic, source, source, bars, bars));
}

// An encode cut to the source's bars when it was made and then scaled shows the source's box: both compared as
// detected, never the source's bars cut from it again. A whole-frame scale still has them cut, and one that cannot
// be told from a cut (its frame within a sample of the source's) is read so.
TEST(Decisions, AnEncodeCutToTheSourcesBarsAndScaledShowsTheSourcesBox) {
    const auto kept = [](const CropBox& source, const CropBox& test) {
        return std::pair(std::optional(source), std::optional(test));
    };
    const CropBox thin{1920, 1078, 0, 0};
    const CropBox scaled{1280, 718, 0, 0};
    EXPECT_EQ(common_picture(video(1920, 1080), video(1280, 718), thin, scaled), kept(thin, scaled));
    const CropBox uhd{3840, 2156, 0, 2};
    const CropBox hd{1920, 1078, 0, 0};
    EXPECT_EQ(common_picture(video(3840, 2160), video(1920, 1078), uhd, hd), kept(uhd, hd));
    const CropBox pillars{1912, 1080, 4, 0};
    const CropBox narrow{1276, 720, 0, 0};
    EXPECT_EQ(common_picture(video(1920, 1080), video(1276, 720), pillars, narrow), kept(pillars, narrow));
    // Cut to the bars at the same size, its own dark row found too: that row cut from the source as well.
    const auto [source_rows, test_rows] = common_picture(video(1920, 1080), video(1920, 800), CropBox{1920, 800, 0, 140},
                                                         CropBox{1920, 798, 0, 2});
    EXPECT_EQ(source_rows, (CropBox{1920, 798, 0, 142}));
    EXPECT_EQ(test_rows, (CropBox{1920, 798, 0, 2}));
    // The whole frame scaled: the source's thin bars cut from the test video too.
    const CropBox thin_bars{1920, 1076, 0, 2};
    EXPECT_NE(common_picture(video(1920, 1080), video(1280, 720), thin_bars, CropBox{1280, 720, 0, 0}).second,
              std::optional(CropBox{1280, 720, 0, 0}));
    EXPECT_NE(common_picture(video(1920, 1080), video(720, 404), thin_bars, CropBox{720, 404, 0, 0}).second,
              std::optional(CropBox{720, 404, 0, 0}));
}

// Issue #20: a thin dark edge of the source, cut 2 columns wide, that an encode cut to the bars kept (1920x816
// beside a 1918x816 box): both compared at the source's box column for column, never 1918 columns scaled to 1920.
TEST(Decisions, AnEncodeThatKeptTheSourcesThinEdgeIsComparedColumnForColumn) {
    const CropBox whole_test{1920, 816, 0, 0};
    const auto [source_box, test_box] =
        common_picture(video(1920, 1080), video(1920, 816), CropBox{1918, 816, 0, 132}, whole_test);
    EXPECT_EQ(source_box, (CropBox{1918, 816, 0, 132}));
    EXPECT_EQ(test_box, (CropBox{1918, 816, 0, 0}));
    // The edge at the left, and a thin edge on both sides of a frame as wide as the test.
    EXPECT_EQ(common_picture(video(1920, 1080), video(1920, 816), CropBox{1918, 816, 2, 132}, whole_test).second,
              std::optional(CropBox{1918, 816, 2, 0}));
    EXPECT_EQ(common_picture(video(1920, 1080), video(1920, 816), CropBox{1916, 816, 2, 132}, whole_test).second,
              std::optional(CropBox{1916, 816, 2, 0}));
    // Pillars at the left and a thin edge at the right: the box at no edge of the frame on that axis is not
    // grown, as it could grow either way.
    const CropBox pillar_box{1638, 816, 140, 132};
    const auto [pillar_source, pillar_test] =
        common_picture(video(1920, 1080), video(1640, 816), pillar_box, CropBox{1640, 816, 0, 0});
    EXPECT_EQ(pillar_source, std::optional(pillar_box));
    EXPECT_EQ(pillar_test, std::optional(CropBox{1640, 816, 0, 0}));
    // A thick edge (4 columns) is not one dark line rounded up: not grown.
    EXPECT_EQ(common_picture(video(1920, 1080), video(1920, 816), CropBox{1916, 816, 0, 132}, whole_test).second,
              std::optional(whole_test));
}

// Sizes not one fraction apart (854x480 against 1920x1080): the test video's picture rounded to even rows, and
// the source's box those rows scaled to its size, so the two show the same rows. Each rounded on its own, the
// source's box was 8 rows taller than the test's showed, and the pair was refused for its shapes.
TEST(Decisions, SizesNotOneFractionApartStillShowTheSameRows) {
    const auto [source, test] =
        common_picture(video(1920, 1080), video(854, 480), CropBox{1920, 800, 0, 140}, CropBox{854, 356, 0, 62});
    EXPECT_EQ(source, (CropBox{1920, 792, 0, 144}));  // the test's rows 64 to 416 at the source's size
    EXPECT_EQ(test, (CropBox{854, 352, 0, 64}));
    EXPECT_FALSE(shape_problem(video(1920, 1080), video(854, 480), source, test));
    const auto [uhd_source, uhd_test] =
        common_picture(video(3840, 2160), video(854, 480), CropBox{3840, 1600, 0, 280}, CropBox{854, 356, 0, 62});
    EXPECT_EQ(uhd_source, (CropBox{3840, 1584, 0, 288}));
    EXPECT_EQ(uhd_test, (CropBox{854, 352, 0, 64}));
    EXPECT_FALSE(shape_problem(video(3840, 2160), video(854, 480), uhd_source, uhd_test));
}

// Black bars Source only takes Auto's saved scores where Auto kept the test
// video's whole frame (metric_cache.cpp, auto_folder_for_source_only): so a
// box of the whole frame must be no box to every route that crops, and Auto
// must give one only with the source's box as detected (an encode cropped
// when it was made, or a picture with no bars at all).
TEST(Decisions, AWholeFrameBoxIsNoBoxOnEveryRoute) {
    VideoInfo source;
    source.path = "source.mkv";
    source.codec_name = "hevc";
    source.pix_fmt = "yuv420p10le";
    source.width = 3840;
    source.height = 2160;
    source.fps = 24.0;
    source.duration = 10.0;
    VideoInfo test = source;
    test.path = "test.mkv";
    test.height = 1608;
    const CropBox bars{3840, 1608, 0, 276};
    const CropBox whole{3840, 1608, 0, 0};
    const VmafOptions options;
    const auto graph = [&](const std::optional<CropBox>& test_box) {
        return build_filtergraph(source, test, options, bars, test_box, HardwareDecoding{}, "vmaf.json",
                                 "version=vmaf_v0.6.1", "xpsnr.log", 8);
    };
    EXPECT_EQ(graph(whole), graph(std::nullopt));
    EXPECT_EQ(image_filtergraph(source, test, options, bars, whole, 1),
              image_filtergraph(source, test, options, bars, std::nullopt, 1));
    const auto chain = [&](const std::optional<CropBox>& box) {
        return vship_filter_chain(test, box, {3840, 1608}, "p010le", 1, "bicubic", std::nullopt, Rational{24, 1}, false);
    };
    EXPECT_EQ(chain(whole), chain(std::nullopt));
    const auto planned = [&](const std::optional<CropBox>& box) {
        const DecodePlan plan = plan_decode(test, box);
        return std::tuple(plan.crop_x, plan.crop_y, plan.crop_w, plan.crop_h, plan.out_w, plan.out_h);
    };
    EXPECT_EQ(planned(whole), planned(std::nullopt));

    // Sizes not one factor apart (the cropped encode): both boxes as detected.
    EXPECT_EQ(common_picture(source, test, bars, whole), std::pair(std::optional(bars), std::optional(whole)));
    // One factor apart: the source's bars cut from the test video too, unless the source has none.
    VideoInfo half = source;
    half.width = 1920;
    half.height = 1080;
    const CropBox half_whole{1920, 1080, 0, 0};
    const std::optional<CropBox> test_cut = common_picture(source, half, bars, half_whole).second;
    ASSERT_TRUE(test_cut);
    EXPECT_FALSE(test_cut->is_noop(1920, 1080));
    const CropBox source_whole{3840, 2160, 0, 0};
    EXPECT_EQ(common_picture(source, half, source_whole, half_whole),
              std::pair(std::optional(source_whole), std::optional(half_whole)));
}

TEST(Decisions, SourceOnlyCutsOnlyTheTestVideosOddLine) {
    const CropBox whole_on_even_samples{852, 480, 0, 0};
    const CropBox letterboxed{852, 400, 0, 40};
    EXPECT_EQ(test_crop_beside_source_box(whole_on_even_samples, video(853, 481)), whole_on_even_samples);
    EXPECT_EQ(test_crop_beside_source_box(letterboxed, video(853, 401)), (CropBox{852, 400, 0, 0}));
    EXPECT_EQ(test_crop_beside_source_box(letterboxed, video(852, 400)), std::nullopt);
    EXPECT_EQ(test_crop_beside_source_box(letterboxed, video(853, 481)), std::nullopt);
}

// The black bars of a video whose codec the app's own decoder decodes
// (app_decoders.h: VVC) are sampled from that decoder's pictures, grain or
// not; every other video's as before, by FFmpeg, and so a raw stream's.
TEST(Decisions, VideosTheAppDecodesAreSampledFromTheAppsDecoder) {
    VideoInfo vvc;
    vvc.codec_name = "vvc";
    vvc.format_name = "matroska,webm";
    vvc.pix_fmt = "yuv420p10le";
    EXPECT_TRUE(samples_through_the_app(vvc));
    vvc.film_grain = film_grain_h274_model_1;  // VVenC's --fga 3, which FFmpeg's vvc fails on
    EXPECT_TRUE(samples_through_the_app(vvc));
    VideoInfo other = vvc;
    other.codec_name = "hevc";
    EXPECT_FALSE(samples_through_the_app(other));
    other = vvc;
    other.format_name = "vvc";  // a raw stream, sampled from its bytes
    EXPECT_FALSE(samples_through_the_app(other));
}

// A model= value with the resource folder written as "<resources>/", as
// decisions.json has it (the folder differs between PCs).
Json portable_model(const std::string& value) {
    // The folder with its trailing separator, as the system writes it.
    const std::string folder = platform::path_text(resource_folder() / "");
    if (value.starts_with("path=" + folder)) {
        std::string relative = value.substr(5 + folder.size());
        std::replace(relative.begin(), relative.end(), '\\', '/');
        return "path=<resources>/" + relative;
    }
    return value;
}

TEST(Decisions, TheVmafModelIsChosenAsThePythonAppChoosesIt) {
    ASSERT_FALSE(decisions()["models"].empty());
    for (const Json& item : decisions()["models"]) {
        VmafOptions options;
        options.model_choice = item["choice"].get<std::string>();
        options.model_choice_v1 = item["choice_v1"].get<std::string>();
        options.custom_model_path = "C:/m/custom.json";
        const int width = item["size"][0].get<int>();
        const int height = item["size"][1].get<int>();
        SCOPED_TRACE(item.dump());
        try {
            EXPECT_EQ(portable_model(resolve_model(options, width, height)), item["model"]);
        } catch (const std::exception& error) {
            EXPECT_EQ(Json({{"error", error.what()}}), item["model"]);
        }
        try {
            EXPECT_EQ(portable_model(resolve_v1_model(options, width, height)), item["model_v1"]);
        } catch (const std::exception& error) {
            EXPECT_EQ(Json({{"error", error.what()}}), item["model_v1"]);
        }
    }
    for (const Json& item : decisions()["resolutions"]) {
        EXPECT_EQ(model_for_resolution(item["size"][0].get<int>(), item["size"][1].get<int>()),
                  item["model"].get<std::string>());
    }
}

// An empty VML_RESOURCES names no folder: the models are found where they are
// with it unset, not in the working folder (PowerShell 7 leaves a variable
// "removed" with SetEnvironmentVariable($name, $null) set, and empty).
TEST(Decisions, AnEmptyResourcesVariableIsTakenAsUnset) {
    const std::optional<std::string> previous = platform::environment_variable("VML_RESOURCES");
    platform::set_environment_variable("VML_RESOURCES", "");  // removes it
    const std::filesystem::path unset = resource_folder();
#ifdef _WIN32
    SetEnvironmentVariableW(L"VML_RESOURCES", L"");  // set, and empty
#else
    setenv("VML_RESOURCES", "", 1);
#endif
    const std::optional<std::string> value = platform::environment_variable("VML_RESOURCES");
    const std::filesystem::path empty = resource_folder();
    platform::set_environment_variable("VML_RESOURCES", previous.value_or(""));
    ASSERT_EQ(value, std::optional<std::string>(""));
    EXPECT_FALSE(unset.empty());
    EXPECT_EQ(empty, unset);
}

// A development build finds the resources of the repository it is in, from any
// folder below; another "resources" folder on the way, or above a damaged
// installation, is passed over. The way up ends at the root, a share's too.
TEST(Decisions, AProgramFindsTheRepositorysResourcesFromItsOwnFolder) {
    const test::Folder folder;
    folder.write("repository/cpp/CMakeLists.txt");
    folder.write("repository/resources/models/model.json");
    folder.write("repository/cpp/build/resources/models/model.json");  // no cpp/CMakeLists.txt beside it
    folder.write("repository/cpp/build/tests/Release/program");
    const std::filesystem::path repository = folder.path() / "repository";
    const std::optional<std::filesystem::path> found = repository / "resources";
    EXPECT_EQ(repository_resource_folder(repository / "cpp" / "build" / "tests" / "Release"), found);
    EXPECT_EQ(repository_resource_folder(repository), found);

    folder.write("installed/resources/models/model.json");
    EXPECT_EQ(repository_resource_folder(folder.path() / "installed" / "app"), std::nullopt);
    EXPECT_EQ(repository_resource_folder(folder.path().root_path()), std::nullopt);
    EXPECT_EQ(repository_resource_folder("a/folder/named/from/here"), std::nullopt);
    EXPECT_EQ(repository_resource_folder({}), std::nullopt);
#ifdef _WIN32
    EXPECT_EQ(repository_resource_folder(R"(\\no-such-server.invalid\share\folder)"), std::nullopt);
#endif
}

// D3D11VA decodes on the adapter the app names as it starts (the AMD GPU's):
// FFmpeg given no -hwaccel_device would take D3D11's default adapter, which on
// a PC with an NVIDIA card and an AMD iGPU is NVIDIA's. The other decoders
// pick their maker's GPU themselves.
TEST(Decisions, D3d11vaDecodesOnTheAdapterNamed) {
    use_d3d11va_adapter(1);
    const std::vector<std::string> d3d11va = hwaccel_args("d3d11va");
    const std::vector<std::string> cuda = hwaccel_args("cuda");
    use_d3d11va_adapter(std::nullopt);
    EXPECT_EQ(d3d11va, (std::vector<std::string>{"-hwaccel", "d3d11va", "-hwaccel_output_format", "d3d11",
                                                 "-hwaccel_device", "1"}));
    EXPECT_EQ(cuda, (std::vector<std::string>{"-threads", "1", "-hwaccel", "cuda", "-hwaccel_output_format", "cuda"}));
    EXPECT_EQ(hwaccel_args("d3d11va"),
              (std::vector<std::string>{"-hwaccel", "d3d11va", "-hwaccel_output_format", "d3d11"}));
}

// The warning before SSIMULACRA2 or Butteraugli on the CPU: only over 10 minutes of the range compared, the
// estimate of a 4K pair (0.17 s for SSIMULACRA2, 0.34 s with Butteraugli), given roughly.
TEST(LongCpuRun, CountsTheRangeAndTheMetricsCalculated) {
    VideoInfo video;
    video.width = 3840;
    video.height = 2160;
    video.fps = 24;
    video.duration = 3600;
    VmafOptions options;
    const auto no_gpu = [](VshipBuild) { return false; };
    EXPECT_FALSE(long_cpu_run({"vmaf", "psnr"}, video, video, options, no_gpu));
    const std::optional<LongCpuRun> both = long_cpu_run({"butteraugli", "vmaf", "ssimulacra2"}, video, video, options, no_gpu);
    ASSERT_TRUE(both);
    EXPECT_EQ(both->keys, (std::vector<std::string>{"ssimulacra2", "butteraugli"}));
    EXPECT_DOUBLE_EQ(both->video_seconds, 3600);
    EXPECT_NEAR(both->scoring_seconds, 3600 * 24 * 0.34, 30);  // a 4K pair: 0.34 s, within 0.1 %
    const std::optional<LongCpuRun> one = long_cpu_run({"ssimulacra2"}, video, video, options, no_gpu);
    ASSERT_TRUE(one);
    EXPECT_NEAR(one->scoring_seconds, 3600 * 24 * 0.17, 15);
    // With a GPU, only what was put on the CPU counts.
    EXPECT_TRUE(one->no_gpu);
    const auto a_gpu = [](VshipBuild) { return true; };
    EXPECT_FALSE(long_cpu_run({"ssimulacra2", "butteraugli"}, video, video, options, a_gpu));
    VmafOptions chosen = options;
    test::put(chosen.devices, "ssimulacra2", MetricDevice::cpu);
    const std::optional<LongCpuRun> put = long_cpu_run({"ssimulacra2", "butteraugli"}, video, video, chosen, a_gpu);
    ASSERT_TRUE(put);
    EXPECT_EQ(put->keys, std::vector<std::string>{"ssimulacra2"});
    EXPECT_FALSE(put->no_gpu);
    options.set_time_range(0, 600'000);  // 10 minutes: not long
    EXPECT_FALSE(long_cpu_run({"ssimulacra2"}, video, video, options, no_gpu));
    options.set_time_range(1'800'000, 0);  // the last 30 minutes
    ASSERT_TRUE(long_cpu_run({"ssimulacra2"}, video, video, options, no_gpu));
    EXPECT_NEAR(long_cpu_run({"ssimulacra2"}, video, video, options, no_gpu)->video_seconds, 1800, 1e-9);

    // A sample of 30 minutes from a film's minute 20 on: its own length, whole and over a range of the film's
    // frames past the sample's length. A resolution test of the film has no lead.
    VideoInfo sample = video;
    sample.duration = 1800;
    VmafOptions led;
    led.leads.source = 1200 * 24;
    const std::optional<LongCpuRun> whole = long_cpu_run({"ssimulacra2"}, video, sample, led, no_gpu);
    ASSERT_TRUE(whole);
    EXPECT_DOUBLE_EQ(whole->video_seconds, 1800);
    led.set_compared_range({2000 * 24, 2700 * 24, RangeUnit::frames});
    const std::optional<LongCpuRun> part = long_cpu_run({"ssimulacra2"}, video, sample, led, no_gpu);
    ASSERT_TRUE(part);
    EXPECT_DOUBLE_EQ(part->video_seconds, 700);
    led.set_compared_range({2000 * 24, 2600 * 24, RangeUnit::frames});
    EXPECT_FALSE(long_cpu_run({"ssimulacra2"}, video, sample, led, no_gpu));  // 10 minutes
    led.set_compared_range({});
    led.resample_test = ResampleTarget{1280, "720p"};
    ASSERT_TRUE(long_cpu_run({"ssimulacra2"}, video, video, led, no_gpu));
    EXPECT_DOUBLE_EQ(long_cpu_run({"ssimulacra2"}, video, video, led, no_gpu)->video_seconds, 3600);

    EXPECT_EQ(rough_time(3 * 86400.0), (std::pair<long long, std::string_view>{3, "day"}));
    EXPECT_EQ(rough_time(5.5 * 3600), (std::pair<long long, std::string_view>{6, "hour"}));  // halves to even
    EXPECT_EQ(rough_time(4.5 * 3600), (std::pair<long long, std::string_view>{4, "hour"}));
    EXPECT_EQ(rough_time(10), (std::pair<long long, std::string_view>{1, "minute"}));
}

}  // namespace
}  // namespace vml
