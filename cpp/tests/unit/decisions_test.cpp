// The run's pure decisions, held to decisions.json: pixel formats and GPU decoding, frame-rate fractions and frame
// counts, the filters that pair frames, why two videos cannot be compared, the shapes they are compared at, and the
// VMAF model.
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <initializer_list>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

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

std::optional<std::string> optional_text(const Json& value) {
    return value.is_null() ? std::nullopt : std::optional(value.get<std::string>());
}

VideoInfo profiled_video(const std::string& codec, const std::string& format, const std::string& profile,
                         Size size = {1920, 1080}, const std::string& fields = "") {
    VideoInfo info = video(size.first, size.second);
    info.codec_name = codec;
    info.pix_fmt = format;
    info.profile = profile;
    info.field_order = fields;
    return info;
}

// Only the plain format checks know that the stream has no film grain.
VideoInfo plain_video(const std::string& codec, const std::string& format, int width = 1920, int height = 1080) {
    VideoInfo info = profiled_video(codec, format, codec == "h264" ? "High" : "", {width, height});
    info.film_grain = 0;
    return info;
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

    // An unknown range falls back to the pixel format.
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

// The reference NVIDIA GPUs take 10-bit H.264, as the RTX 50 series does.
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
        EXPECT_EQ(chosen, optional_text(item["hwaccel"])) << item.dump();
    }
    for (const Json& item : decisions()["hwaccel_args"]) {
        EXPECT_EQ(hwaccel_args(optional_text(item["hwaccel"])), item["args"].get<std::vector<std::string>>())
            << item.dump();
    }
}

DecodingCapabilities apple_decoders(std::set<std::string> codecs) {
    DecodingCapabilities mac;
    mac.hwaccels = {"videotoolbox"};
    mac.videotoolbox_codecs = std::move(codecs);
    return mac;
}

struct DecoderCase {
    const char* name;
    GpuVendor vendor;
    VideoInfo input;
    std::optional<std::string> expected;
    std::optional<MacGpuDecoding> policy = std::nullopt;
};

void check_decoders(const DecodingCapabilities& machine, std::initializer_list<DecoderCase> cases) {
    for (const auto& row : cases) {
        SCOPED_TRACE(row.name);
        const auto picked = row.policy ? pick_decode(machine, row.vendor, row.input, *row.policy)
                                       : pick_decode(machine, row.vendor, row.input);
        EXPECT_EQ(picked, row.expected);
    }
}

TEST(Decisions, GpuDecodingRequiresBothAnAvailableCodecAndCallerSupport) {
    using enum GpuVendor;
    using enum MacGpuDecoding;
    auto mac = apple_decoders({"h264", "hevc", "mpeg2video"});
    const auto hevc = plain_video("hevc", "yuv420p");
    const auto ten_bit = plain_video("hevc", "yuv420p10le");
    const auto h264 = plain_video("h264", "yuv420p");
    check_decoders(mac, {
        {"10-bit HEVC", automatic, ten_bit, "videotoolbox", on},
        {"H.264", automatic, h264, "videotoolbox", on},
        {"default policy", automatic, ten_bit, "videotoolbox"},
        {"small frame", automatic, plain_video("hevc", "yuv420p", 640, 360), "videotoolbox"},
        {"caller disabled", automatic, hevc, std::nullopt, off},
        {"no GPU", none, hevc, std::nullopt, on},
        {"unsupported codec", automatic, plain_video("vp9", "yuv420p"), std::nullopt, on},
        {"FFV1", automatic, plain_video("ffv1", "yuv420p"), std::nullopt, on},
        {"inexact MPEG-2", automatic, plain_video("mpeg2video", "yuv420p"), std::nullopt, on},
        {"10-bit H.264", automatic, plain_video("h264", "yuv420p10le"), std::nullopt, on},
        {"4:4:4", automatic, plain_video("hevc", "yuv444p"), std::nullopt, on},
        {"odd width", automatic, plain_video("hevc", "yuv420p", 1919), std::nullopt, on},
    });
    mac.hwaccels.clear();
    EXPECT_EQ(pick_decode(mac, automatic, hevc, on), std::nullopt);
    EXPECT_EQ(hwaccel_args("videotoolbox"),
              (std::vector<std::string>{"-hwaccel", "videotoolbox", "-hwaccel_output_format", "videotoolbox_vld"}));

    // D3D11VA tries VC-1 only if the adapter's profile list is unknown or includes it.
    DecodingCapabilities pc;
    pc.hwaccels = {"d3d11va"};
    pc.vendors = {amd};
    const auto vc1 = plain_video("vc1", "yuv420p");
    EXPECT_EQ(pick_decode(pc, amd, vc1), "d3d11va");
    pc.d3d11va_codecs = std::set<std::string>{"h264", "hevc", "vp9", "av1"};
    check_decoders(pc, {
        {"VC-1 absent", amd, vc1, std::nullopt},
        {"automatic VC-1", automatic, vc1, std::nullopt},
        {"H.264 present", amd, h264, "d3d11va"},
        {"automatic HEVC", automatic, ten_bit, "d3d11va"},
    });
}

TEST(Decisions, ProResRequiresTheMatchingProfileAndKeepsTwelveBits) {
    using enum GpuVendor;
    auto mac = apple_decoders({"h264", "hevc", "prores"});
    const auto prores = [](const char* profile) { return profiled_video("prores", "yuv422p10le", profile); };
    const auto hq = prores("HQ");
    const auto hevc = profiled_video("hevc", "yuv422p10le", "HQ");
    const auto full = profiled_video("prores", "yuv444p12le", "4444");
    for (const char* profile : {"Proxy", "LT", "Standard", "HQ"}) {
        EXPECT_EQ(pick_decode(mac, automatic, prores(profile)), "videotoolbox") << profile;
    }
    check_decoders(mac, {
        {"enabled", automatic, hq, "videotoolbox", MacGpuDecoding::on},
        {"disabled", automatic, hq, std::nullopt, MacGpuDecoding::off},
        {"no GPU", none, hq, std::nullopt},
        {"unknown profile", automatic, prores(""), std::nullopt},
        {"only 422 supported", automatic, full, std::nullopt},
        {"wrong codec", automatic, hevc, std::nullopt},
    });
    EXPECT_EQ(ffmpeg_hwaccel("videotoolbox", hq), std::nullopt);
    EXPECT_EQ(seek_safe_decoder("videotoolbox", hq), std::nullopt);
    EXPECT_EQ(ffmpeg_hwaccel("videotoolbox", profiled_video("hevc", "yuv420p10le", "HQ")), "videotoolbox");
    mac.videotoolbox_codecs.erase("prores");
    EXPECT_EQ(pick_decode(mac, automatic, hq), std::nullopt);

    DecodingCapabilities pc;
    pc.hwaccels = {"cuda"};
    pc.vendors = {nvidia};
    EXPECT_EQ(pick_decode(pc, automatic, hq), std::nullopt);
    pc.vulkan_prores = true;
    EXPECT_EQ(pick_decode(pc, automatic, hq), "vulkan");
    EXPECT_EQ(pick_decode(pc, automatic, hq, MacGpuDecoding::off), std::nullopt);
    EXPECT_EQ(pick_decode(pc, none, hq), std::nullopt);
    EXPECT_EQ(ffmpeg_hwaccel("vulkan", hq), std::nullopt);
    EXPECT_EQ(pick_decode(pc, automatic, hevc), std::nullopt);

    auto mac4444 = apple_decoders({});
    mac4444.videotoolbox_prores_4444 = true;
    const auto decoder = pick_decode(mac4444, automatic, full);
    EXPECT_EQ(decoder, "videotoolbox");
    EXPECT_EQ(ffmpeg_hwaccel(decoder, full), decoder);
    // Beside VideoToolbox the software decoder takes the other 12-bit video.
    const std::string apple(apple_decoder), software(software_decoder);
    EXPECT_EQ(app_decoders(full, full, {decoder, std::nullopt}), (std::pair{apple, software}));
    EXPECT_EQ(app_decoders(full, full, {std::nullopt, decoder}), (std::pair{software, apple}));
    EXPECT_EQ(hw_native_format(full.pix_fmt), "p416le");
    EXPECT_EQ(hw_native_format("yuva444p12le"), "ayuv64le");
    EXPECT_EQ(analysis_pix_fmt({full.pix_fmt, "yuv420p"}), "yuv420p12le");
    EXPECT_FALSE(ffmpeg_hwaccel("vulkan", full));
    EXPECT_FALSE(pick_decode(mac4444, none, full));
    EXPECT_FALSE(pick_decode(mac4444, automatic, full, MacGpuDecoding::off));
    EXPECT_FALSE(pick_decode(mac4444, automatic, profiled_video("prores", "yuv444p12le", "XQ")));
    mac4444.videotoolbox_prores_xq = true;
    VideoInfo alpha = profiled_video("prores", "yuva444p12le", "XQ");
    EXPECT_EQ(pick_decode(mac4444, automatic, alpha), decoder);
    alpha.width = 1919;
    EXPECT_FALSE(pick_decode(mac4444, automatic, alpha));
}

// Lossless x264 can tag a 4:2:0 stream as High 4:4:4 Predictive. Only Apple and the RTX 50 series decode it exactly.
TEST(Decisions, H264ProfilesAndMonochromeHaveExplicitSoftwareFallbacks) {
    using enum GpuVendor;
    DecodingCapabilities pc;
    pc.hwaccels = {"cuda", "qsv", "d3d11va"};
    pc.nvidia_decodes_10bit_h264 = true;
    const auto h264 = [](const char* profile) { return profiled_video("h264", "yuv420p", profile); };
    const auto lossless = h264("High 4:4:4 Predictive");
    const auto ten_bit = profiled_video("h264", "yuv420p10le", lossless.profile);
    const auto high = h264("High");
    const auto unknown = h264("");
    VideoInfo mono = high;
    mono.monochrome_h264 = true;
    check_decoders(pc, {
        {"lossless", nvidia, lossless, "cuda"},
        {"10-bit", nvidia, ten_bit, "cuda"},
        {"High on Intel", intel, high, "qsv"},
        {"High on AMD", amd, high, "d3d11va"},
        {"unprobed on Intel", intel, unknown, std::nullopt},
        {"unprobed on NVIDIA", nvidia, unknown, "cuda"},
    });
    for (const char* profile : {"High 4:4:4 Predictive", "High 4:4:4", "High 4:4:4 Intra", "CAVLC 4:4:4"}) {
        SCOPED_TRACE(profile);
        EXPECT_EQ(pick_decode(pc, intel, h264(profile)), std::nullopt);
        EXPECT_EQ(pick_decode(pc, amd, h264(profile)), std::nullopt);
    }
    for (const auto vendor : {nvidia, intel, amd}) {
        SCOPED_TRACE(vendor_label(vendor));
        EXPECT_EQ(pick_decode(pc, vendor, mono), std::nullopt);
    }
    EXPECT_EQ(software_decoding_reason(h264("CAVLC 4:4:4"), true),
              "only Apple's GPUs and NVIDIA's of the RTX 50 series decode H.264's CAVLC 4:4:4 profile exactly");
    EXPECT_EQ(software_decoding_reason(unknown, true),
              "its H.264 profile is not known (a run saved before 2.3) and may be a lossless 4:4:4 one, which only "
              "Apple's GPUs and NVIDIA's of the RTX 50 series decode exactly");
#ifdef __APPLE__
    EXPECT_EQ(software_decoding_reason(ten_bit, true),
              "the Mac's GPU decoder (VideoToolbox) does not decode H.264 deeper than 8 bits");
#else
    EXPECT_EQ(software_decoding_reason(ten_bit, true),
              "only NVIDIA's GPUs (the RTX 50 series) decode H.264 deeper than 8 bits");
#endif
    EXPECT_EQ(software_decoding_reason(mono, true),
              "it is monochrome H.264: GPU decoders are not known to give its gray chroma (an RTX 5090's leaves it "
              "unset)");

    // Check both an older NVIDIA decoder and one never probed.
    for (const std::optional<bool> known : {std::optional<bool>(false), std::optional<bool>()}) {
        pc.nvidia_decodes_10bit_h264 = known;
        SCOPED_TRACE(known.has_value() ? "8-bit decoder" : "unprobed decoder");
        EXPECT_EQ(pick_decode(pc, nvidia, ten_bit), std::nullopt);
        EXPECT_EQ(pick_decode(pc, nvidia, lossless), std::nullopt);
        EXPECT_EQ(pick_decode(pc, nvidia, unknown), std::nullopt);
        EXPECT_EQ(pick_decode(pc, nvidia, high), "cuda");
    }
    const auto mac = apple_decoders({"h264"});
    EXPECT_EQ(pick_decode(mac, automatic, lossless, MacGpuDecoding::on), "videotoolbox");
    EXPECT_EQ(pick_decode(mac, automatic, mono, MacGpuDecoding::on), std::nullopt);

    // A software rule takes priority over a failure. Omit explanations for GPU decoding and missing plans.
    const auto vvc = profiled_video("vvc", "yuv420p", "High");
    const HardwareDecoding software{};
    EXPECT_EQ(software_decoding_why(std::nullopt, high, mono, true, std::nullopt), SoftwareDecodingWhy{});
    EXPECT_EQ(software_decoding_why(HardwareDecoding{"cuda", std::nullopt}, high, mono, true, "it hung"),
              (SoftwareDecodingWhy{"", software_decoding_reason(mono, true)}));
    EXPECT_EQ(software_decoding_why(software, vvc, high, true, "it hung"),
              (SoftwareDecodingWhy{"VVdeC decodes it on the CPU",
                                   "the GPU's video decoding failed in this run (it hung)"}));
    EXPECT_EQ(software_decoding_why(software, high, high, true, std::nullopt).distorted,
              "no GPU decoder here for h264");
    EXPECT_EQ(software_decoding_why(software, high, high, false, "it hung"),
              (SoftwareDecodingWhy{"GPU decoding is off", "GPU decoding is off"}));
}

// The chosen maker must support the chroma layout. No switching adapters to find another decoder.
TEST(Decisions, OtherChromaGoesToADecoderThatTakesIt) {
    using enum GpuVendor;
    using enum MacGpuDecoding;
    DecodingCapabilities pc;
    pc.hwaccels = {"cuda", "qsv"};
    pc.vendors = {nvidia, intel};
    pc.other_chroma = {{"cuda", {"h264 yuv422p", "hevc yuv422p10le"}}, {"qsv", {"hevc yuv444p"}}};
    const auto stream = [](const char* codec, const char* format, const char* profile = "High 4:2:2",
                           Size size = {1920, 1080}, const char* fields = "progressive") {
        return profiled_video(codec, format, profile, size, fields);
    };
    const auto hevc422 = stream("hevc", "yuv422p10le");
    const auto hevc444 = stream("hevc", "yuv444p");
    check_decoders(pc, {
        {"full range", automatic, stream("h264", "yuvj422p"), "cuda", on},
        {"422 automatic", automatic, hevc422, "cuda", on},
        {"422 Intel", intel, hevc422, std::nullopt, on},
        {"444 automatic", automatic, hevc444, std::nullopt, on},
        {"444 Intel", intel, hevc444, "qsv", on},
        {"FFmpeg", nvidia, stream("hevc", "yuv422p10le", "Rext"), std::nullopt, off},
    });
    pc.nvidia_decodes_10bit_h264 = true;
    check_decoders(pc, {
        {"444 profile", nvidia, stream("h264", "yuv422p", "High 4:4:4 Predictive"), std::nullopt, on},
        {"unprobed", nvidia, stream("h264", "yuv422p", ""), std::nullopt, on},
        {"interlaced NVIDIA", nvidia, stream("h264", "yuv422p", "High 4:2:2", {1920, 1080}, "tt"), std::nullopt, on},
    });

    auto mac = apple_decoders({"hevc", "h264"});
    mac.nvidia_decodes_10bit_h264 = true;
    mac.other_chroma = {{"videotoolbox", {"hevc yuv444p10le"}}};
    const auto wide = stream("hevc", "yuv444p10le", "Rext", {3840, 1600});
    check_decoders(mac, {
        {"wide", automatic, wide, "videotoolbox", on},
        {"HD", automatic, stream("hevc", "yuv444p10le", "Rext"), "videotoolbox", on},
        {"disabled", automatic, wide, std::nullopt, off},
        {"H.264 422", automatic, stream("h264", "yuv422p", "Rext", {3840, 1600}), std::nullopt, on},
        {"progressive", automatic, stream("h264", "yuv420p", "High"), "videotoolbox", on},
        {"interlaced Apple", automatic, stream("h264", "yuv420p", "High", {1920, 1080}, "tt"), std::nullopt, on},
    });

    // A failed decoder changes only its side unless the GPU itself was wrong.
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

// Backfill only missing details for the same file and codec. Keep the saved dimensions.
TEST(Decisions, SavedVideosPreserveRunDetailsAndRefreshFileMetadata) {
    VideoInfo saved = video(1920, 0, "E:/videos/source.mkv");
    saved.codec_name = "h264";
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

    // A probe that did not look for monochrome must never clear an earlier detection.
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

    // A saved result takes the current file's metadata but keeps the run's scaling.
    VideoInfo moved = video(0, 0, "E:/videos/moved from here/test.mkv");
    moved.duration = 10.302;
    moved.scaled_to = std::pair(1920, 1080);
    VideoInfo current = video(0, 0, "E:/videos/test.mkv");
    current.duration = 10.302;
    current.lead_in = 0.167;
    current.format_name = "matroska,webm";
    current.bit_rate = 1'500'000;
    current.film_grain = 1u;
    moved.take_current_reading(current);
    EXPECT_EQ(moved.path, current.path);
    EXPECT_EQ(moved.lead_in, 0.167);
    EXPECT_EQ(moved.format_name, "matroska,webm");
    EXPECT_EQ(moved.bit_rate, 1'500'000);
    EXPECT_EQ(moved.film_grain, 1u);
    EXPECT_EQ(moved.scaled_to, std::pair(1920, 1080));
}

TEST(Decisions, RoundingFrameRatesAndPairingMatchThePythonApp) {
    // Round true halves to even. The binary value of 2.675 lies just below halfway.
    EXPECT_EQ(python_round(2.5, 0), 2.0);
    EXPECT_EQ(python_round(3.5, 0), 4.0);
    EXPECT_EQ(python_round(2.675, 2), 2.67);

    for (const Json& item : decisions()["fractions"]) {
        const double rate = *test::reference_number(item["value"]);
        const Rational fraction = limit_denominator(rate);
        EXPECT_EQ(fraction.numerator, item["fraction"][0].get<long long>()) << item["value"];
        EXPECT_EQ(fraction.denominator, item["fraction"][1].get<long long>()) << item["value"];
    }
    for (const Json& item : decisions()["within"]) {
        const auto limit = optional_text(item["limit"]);
        const Rational rate{item["rate"][0].get<long long>(), item["rate"][1].get<long long>()};
        const auto frames = item["frames"].is_null() ? std::nullopt : std::optional(item["frames"].get<long long>());
        EXPECT_EQ(frames_within(limit, rate), frames) << item.dump();
    }
    const Json& expected = decisions()["frame_filters"];
    const Rational rate{24000, 1001};
    EXPECT_EQ(framesync_opts(), expected["framesync"].get<std::vector<std::string>>());
    EXPECT_EQ(numbering_filters(rate), expected["numbering"].get<std::vector<std::string>>());
}

VideoInfo video_from(const Json& item) {
    VideoInfo info = video(1920, 1080, platform::path_from_text(item["path"].get<std::string>()));
    info.fps = *test::reference_number(item["fps"]);
    info.duration = *test::reference_number(item["duration"]);
    info.nominal_fps = *test::reference_number(item["nominal_fps"]);
    info.format_name = item["format_name"].get<std::string>();
    info.codec_name = item["codec_name"].get<std::string>();
    return info;
}

std::string refusal(const std::optional<PairProblem>& problem) {
    return problem ? problem->text : "";
}

TEST(Decisions, ComparisonRejectsIncompatibleVideoPairs) {
    for (const Json& item : decisions()["pairs"]) {
        SCOPED_TRACE(item["name"].get<std::string>());
        EXPECT_EQ(refusal(pair_problem(video_from(item["source"]), video_from(item["test"]), 0,
                                       item["range_end"].get<long long>())),
                  optional_text(item["problem"]).value_or(""));
    }

    // Video Compare allows shorter raw streams when their frame rates match.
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
    const auto mismatch = untimed_pair_problem(reference, raw);
    ASSERT_TRUE(mismatch);
    EXPECT_TRUE(mismatch->starts_with("Frame rates do not match"));
}

VideoInfo timed_video(double fps, double duration, double lead_in = 0) {
    VideoInfo info;
    info.fps = fps;
    info.duration = duration;
    info.lead_in = lead_in;
    return info;
}

TEST(Decisions, RangesAreCheckedAgainstTheFramesInBothVideos) {
    const auto minute = timed_video(24, 60);
    const auto shorter = timed_video(24, 30.0);
    const auto no_rate = timed_video(0.0, 60);
    const auto film = timed_video(50, 10);
    const auto sample = timed_video(50, 4);
    const auto slides = timed_video(0.5, 6.0);  // frames at 0, 2 and 4 seconds
    const auto source = timed_video(24000.0 / 1001.0, 60);
    const auto partial = timed_video(source.fps, 300 * 1001.0 / 24000.0);
    const auto whole = timed_video(source.fps, 288 * 1001.0 / 24000.0);  // lasts 12.012 s, no frame in second 12
    const auto cut = timed_video(24, 29.833, 0.167);
    const auto encode = timed_video(24, 29.667);
    constexpr auto reversed = "The range ends before it starts.";
    constexpr auto late = "The range starts after the end of one of the videos.";
    constexpr auto beyond = "The range extends beyond the end of one of the videos.";
    constexpr auto empty = "The range contains no frame of the videos.";
    constexpr auto unknown = "A range needs the videos' frame rates, which are not known.";
    struct RangeCase {
        const char* name;
        const VideoInfo& source;
        const VideoInfo& test;
        ComparedRange range;
        const char* expected;
    };
    using enum RangeUnit;
    const RangeCase cases[] = {
        {"reversed", minute, minute, {20, 10}, reversed},
        {"past shorter", minute, shorter, {40, 50}, late},
        {"within both", minute, shorter, {10, 20}, ""},
        {"unknown fps", no_rate, no_rate, {10, 20}, unknown},
        {"lead-in", cut, encode, {0, 0}, ""},
        {"reversed frames", film, sample, {100, 50, frames}, reversed},
        {"starts at EOF", film, sample, {200, 0, frames}, late},
        {"ends past EOF", film, sample, {100, 201, frames}, beyond},
        {"ends at EOF", film, sample, {100, 200, frames}, ""},
        {"first frame", film, sample, {0, 1, frames}, ""},
        {"partial last second", source, partial, {0, 13}, ""},
        {"only last second", source, partial, {12, 13}, ""},
        {"shorter source", partial, source, {0, 13}, ""},
        {"past partial", source, partial, {0, 14}, beyond},
        {"all frames", source, whole, {0, 12}, ""},
        {"empty last second", source, whole, {0, 13}, beyond},
        {"starts after last frame", source, whole, {12, 13}, late},
        {"open end after last frame", source, whole, {12, 0}, late},
        {"between slides", slides, slides, {1, 2}, empty},
        {"one slide", slides, slides, {1, 3}, ""},
        {"between slides in ms", slides, slides, {500, 1500, milliseconds}, empty},
        {"one slide in ms", slides, slides, {500, 2500, milliseconds}, ""},
        {"just before EOF", source, whole, {11500, 12011, milliseconds}, ""},
        {"just after EOF", source, whole, {11500, 12013, milliseconds}, beyond},
        {"reversed ms", source, whole, {2500, 1500, milliseconds}, reversed},
    };
    for (const auto& row : cases) {
        SCOPED_TRACE(row.name);
        const auto problem = row.range.unit == seconds
                                 ? pair_problem(row.source, row.test, row.range.start, row.range.end)
                                 : pair_problem(row.source, row.test, row.range);
        EXPECT_EQ(refusal(problem), row.expected);
    }

    const auto check_length_flag = [](const std::optional<PairProblem>& problem, bool lengths_only) {
        SCOPED_TRACE(lengths_only);
        ASSERT_TRUE(problem);
        EXPECT_EQ(problem->lengths_alone, lengths_only);
    };
    const auto open_end = pair_problem(minute, shorter, 10, 0);
    EXPECT_TRUE(refusal(open_end).starts_with("Durations do not match"));
    check_length_flag(open_end, true);
    check_length_flag(pair_problem(minute, shorter, 40, 0), false);
    EXPECT_TRUE(refusal(pair_problem(film, sample, {100, 0, frames})).starts_with("Durations do not match"));
    EXPECT_TRUE(refusal(pair_problem(timed_video(24, 29.833), encode, 0, 0))
                    .starts_with("Durations do not match (29.833 vs 29.667"));
}

VideoInfo frame_from(const Json& size) {
    return video(size[0].get<int>(), size[1].get<int>());
}

VideoInfo with_sar(int width, int height, const std::string& sar = "1:1") {
    auto info = video(width, height);
    info.sar = sar;
    return info;
}

TEST(Decisions, PictureShapeDeterminesComparedAndResampledSizes) {
    for (const Json& item : decisions()["shapes"]) {
        const auto info = with_sar(item["width"].get<int>(), item["height"].get<int>(), item["sar"].get<std::string>());
        EXPECT_EQ(display_aspect_ratio(info), *test::reference_number(item["aspect"])) << item.dump();
    }
    for (const Json& item : decisions()["compared"]) {
        const ScaleDirection direction = item["direction"].get<std::string>() == "distorted_to_source"
                                             ? ScaleDirection::distorted_to_source
                                             : ScaleDirection::source_to_distorted;
        const Size size = compared_dimensions(frame_from(item["source"]), frame_from(item["test"]), direction);
        EXPECT_EQ(size.first, item["size"][0].get<int>()) << item.dump();
        EXPECT_EQ(size.second, item["size"][1].get<int>()) << item.dump();
    }

    // Typed dimensions keep the aspect ratio. A listed width keeps its saved score label.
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

// Manual crops are top:bottom:left:right. They bypass detection.
TEST(Decisions, ACropEnteredByHandIsCutAsEntered) {
    EXPECT_EQ(parse_crop_edges("22:22:0:0"), (CropEdges{22, 22, 0, 0}));
    EXPECT_EQ(parse_crop_edges("16384:0:0:0"), (CropEdges{16384, 0, 0, 0}));      // crop_edge_range's most
    static_assert(even_crop_edge(21).lines == 22 && even_crop_edge(21).rounded);  // as both programs take it
    static_assert(even_crop_edge(22).lines == 22 && !even_crop_edge(22).rounded);
    for (const char* wrong : {"22:22:0", "22:22:0:0:0", "a:b:c:d", "-2:0:0:0", "", "16385:0:0:0"}) {
        EXPECT_EQ(parse_crop_edges(wrong), std::nullopt) << wrong;
    }
    const auto hd = video(1920, 1080);
    EXPECT_EQ(box_from_edges({22, 22, 0, 0}, hd, "the source"), (CropBox{1920, 1036, 0, 22}));
    EXPECT_EQ(box_from_edges({}, hd, "the source"), std::nullopt);
    EXPECT_THROW(box_from_edges({21, 21, 0, 0}, hd, "the source"), CropEntryError);   // odd lines
    EXPECT_THROW(box_from_edges({540, 530, 0, 0}, hd, "the source"), CropEntryError);  // under 16 rows left
    // Even an empty crop drops the odd rows and columns.
    const auto odd = video(853, 481);
    EXPECT_EQ(box_from_edges({}, odd, "the source"), (CropBox{852, 480, 0, 0}));
    // Nothing is detected (no FFmpeg is run): the test video, given no crop, is compared whole
    const auto [source_crop, test_crop] = crops_for(CropChoice(CropMode::manual, {22, 22, 0, 0}), "no ffmpeg", hd, hd,
                                                    CancelToken(), std::nullopt, std::nullopt, "bicubic");
    EXPECT_EQ(source_crop, (CropBox{1920, 1036, 0, 22}));
    EXPECT_EQ(test_crop, std::nullopt);

    const auto box = box_from_edges({2, 2, 0, 0}, odd, "the source");
    ASSERT_TRUE(box);
    EXPECT_EQ(box, (CropBox{852, 476, 0, 2}));
    EXPECT_EQ(box_from_edges(edges_of_box(*box, odd), odd, "the source"), box);
}

// A few rows can be residual bars (#12). A genuine resize or two uncropped pictures need no warning.
TEST(Decisions, PictureShapesDistinguishBlackBarsFromScaling) {
    const auto source = video(1920, 1080);
    const auto encode = video(1920, 1036);
    const auto mismatch = [&](const VideoInfo& test, const std::optional<CropBox>& crop) {
        return near_miss_crop(source, test, crop, std::nullopt, ScaleDirection::source_to_distorted);
    };
    const CropBox exact{1920, 1036, 0, 22};
    EXPECT_FALSE(mismatch(encode, exact));
    EXPECT_FALSE(mismatch(video(1280, 690), exact));
    EXPECT_FALSE(mismatch(video(1920, 1072), std::nullopt));

    // Before detection, an anamorphic frame can match the shape even when only the width changes.
    const auto letterboxed = with_sar(1920, 1080);
    const auto cut = with_sar(1918, 958);
    const auto automatic_size = [&](const VideoInfo& test) {
        return unrun_sizes(letterboxed, test, std::nullopt, std::nullopt, true);
    };
    EXPECT_EQ(automatic_size(cut), UnrunSizes::bars_decide);
    EXPECT_EQ(automatic_size(with_sar(1920, 1036)), UnrunSizes::bars_decide);
    EXPECT_EQ(automatic_size(with_sar(1440, 1080, "4:3")), UnrunSizes::scaled);
    EXPECT_EQ(automatic_size(with_sar(1280, 720)), UnrunSizes::scaled);
    EXPECT_EQ(automatic_size(with_sar(1920, 1076)), UnrunSizes::bars_decide);
    EXPECT_EQ(unrun_sizes(letterboxed, cut, std::nullopt, std::nullopt, false), UnrunSizes::refused);
    EXPECT_EQ(unrun_sizes(letterboxed, cut, CropBox{1920, 958, 0, 62}, std::nullopt, false), UnrunSizes::scaled);

    const auto near = mismatch(encode, CropBox{1920, 1040, 0, 20});
    ASSERT_TRUE(near);
    EXPECT_TRUE(near->source_scaled);
    EXPECT_EQ(near->scaled, Size(1920, 1040));
    EXPECT_EQ(near->target, Size(1920, 1036));
}

void check_reference_boxes() {
    ASSERT_FALSE(decisions()["common_picture"].empty());
    for (const Json& item : decisions()["common_picture"]) {
        const auto [source, test_box] =
            common_picture(frame_from(item["source"]), frame_from(item["test"]), test::crop_from(item["source_box"]),
                           test::crop_from(item["test_box"]));
        EXPECT_EQ(source, test::crop_from(item["shared"][0])) << item.dump();
        EXPECT_EQ(test_box, test::crop_from(item["shared"][1])) << item.dump();
    }
}

// Map a cropped encode to the rows and columns the source actually shows (#18, #20).
TEST(Decisions, BlackBarBoxesCoverTheSamePicture) {
    check_reference_boxes();
    const Size hd{1920, 1080}, uhd{3840, 2160};
    const CropBox bars{1920, 800, 0, 140};
    const CropBox thin{1920, 1078, 0, 0};
    const CropBox sd_box{854, 356, 0, 62};
    const CropBox pillar{1638, 816, 140, 132};
    const CropBox whole{1920, 816, 0, 0};
    struct PictureCase {
        const char* name;
        Size source, test;
        CropBox source_box, test_box;
        CropBox expected_source = source_box;
        CropBox expected_test = test_box;
        bool check_shape = false;
    };
    const PictureCase cases[] = {
        {"two thirds", uhd, {2560, 1440}, {3840, 2024, 0, 68}, {2560, 1352, 0, 44},
         {3840, 2016, 0, 72}, {2560, 1344, 0, 48}},
        {"nearly proportional", hd, {1366, 768}, bars, {1366, 570, 0, 99}, bars, {1366, 568, 0, 100}},
        {"two rows cut", hd, {1920, 1078}, thin, thin},
        {"cut below bars", hd, {1920, 1078}, bars, bars},
        {"cut above bars", hd, {1920, 1078}, bars, {1920, 800, 0, 138}},
        {"cut then scaled", hd, {1280, 718}, thin, {1280, 718, 0, 0}},
        {"cut then halved", uhd, {1920, 1078}, {3840, 2156, 0, 2}, thin},
        {"scaled pillars", hd, {1276, 720}, {1912, 1080, 4, 0}, {1276, 720, 0, 0}},
        {"extra dark row", hd, {1920, 800}, bars, {1920, 798, 0, 2}, {1920, 798, 0, 142}, {1920, 798, 0, 2}},
        {"thin right edge", hd, {1920, 816}, {1918, 816, 0, 132}, whole, {1918, 816, 0, 132}, {1918, 816, 0, 0}},
        {"ambiguous edge", hd, {1640, 816}, pillar, {1640, 816, 0, 0}},
        // Independently rounded boxes would show different rows and fail the shape check.
        {"HD rows", hd, {854, 480}, bars, sd_box, {1920, 792, 0, 144}, {854, 352, 0, 64}, true},
        {"UHD rows", uhd, {854, 480}, {3840, 1600, 0, 280}, sd_box, {3840, 1584, 0, 288}, {854, 352, 0, 64}, true},
    };
    for (const auto& row : cases) {
        SCOPED_TRACE(row.name);
        const auto source = video(row.source.first, row.source.second);
        const auto test = video(row.test.first, row.test.second);
        const auto [left, right] = common_picture(source, test, row.source_box, row.test_box);
        EXPECT_EQ(left, row.expected_source);
        EXPECT_EQ(right, row.expected_test);
        if (row.check_shape) {
            EXPECT_FALSE(shape_problem(source, test, left, right));
        }
    }

    const auto source = video(1920, 1080);
    const auto cut = video(1920, 1078);
    EXPECT_EQ(test_crop_beside_source_box(thin, cut), std::nullopt);
    const CropBox too_high{1920, 800, 0, 137};
    EXPECT_NE(common_picture(source, cut, bars, too_high).second, too_high);
    for (const CropBox frame : {CropBox{1280, 720, 0, 0}, CropBox{720, 404, 0, 0}}) {
        SCOPED_TRACE(frame.w);
        EXPECT_NE(common_picture(source, video(frame.w, frame.h), CropBox{1920, 1076, 0, 2}, frame).second, frame);
    }

    // Thin edges can come from rounding one dark line. A four-column edge cannot.
    const auto cropped = [&](CropBox box) { return common_picture(source, video(1920, 816), box, whole).second; };
    EXPECT_EQ(cropped({1918, 816, 2, 132}), (CropBox{1918, 816, 2, 0}));
    EXPECT_EQ(cropped({1916, 816, 2, 132}), (CropBox{1916, 816, 2, 0}));
    EXPECT_EQ(cropped({1916, 816, 0, 132}), whole);
}

// Frame Compare's crops for a pair not scored yet (crops_of_files): a file's
// box may be unknown, its detection failed; nothing here needs pictures.
TEST(Decisions, AutomaticAndSourceOnlyCropsHandleUnknownBoxesAndOddSizes) {
    const VideoInfo source = video(1920, 1080, "source.mkv");
    const VideoInfo test = video(1280, 720, "test.mkv");
    const CropBox bars{1920, 800, 0, 140};
    const CropBox test_bars{1280, 534, 0, 93};
    using Crops = std::pair<std::optional<CropBox>, std::optional<CropBox>>;
    // One file with itself keeps each box; Source only without the source's box cuts nothing.
    EXPECT_EQ(crops_of_files(CropMode::automatic, source, source, bars, std::nullopt), Crops(bars, std::nullopt));
    EXPECT_EQ(crops_of_files(CropMode::source_only, source, test, std::nullopt, test_bars), Crops());
    const Crops detected[] = {{bars, std::nullopt}, {std::nullopt, test_bars}, {bars, test_bars}};
    for (const auto& [left, right] : detected) {
        SCOPED_TRACE(!left ? "test only" : !right ? "source only" : "both boxes");
        EXPECT_EQ(crops_of_files(CropMode::automatic, source, test, left, right),
                  common_picture(source, test, left, right));
    }
    // Source only: the source's box beside the test's full frame.
    EXPECT_EQ(crops_of_files(CropMode::source_only, source, test, bars, test_bars),
              Crops(bars, test_crop_beside_source_box(bars, test)));
    EXPECT_FALSE(crops_need_pictures(CropMode::automatic, source, test, bars, std::nullopt));
    EXPECT_FALSE(crops_need_pictures(CropMode::automatic, source, source, bars, bars));

    // Source only trims a lone odd sample, leaving other bars intact.
    const CropBox whole_on_even_samples{852, 480, 0, 0};
    const CropBox letterboxed{852, 400, 0, 40};
    EXPECT_EQ(test_crop_beside_source_box(whole_on_even_samples, video(853, 481)), whole_on_even_samples);
    EXPECT_EQ(test_crop_beside_source_box(letterboxed, video(853, 401)), (CropBox{852, 400, 0, 0}));
    EXPECT_EQ(test_crop_beside_source_box(letterboxed, video(852, 400)), std::nullopt);
    EXPECT_EQ(test_crop_beside_source_box(letterboxed, video(853, 481)), std::nullopt);
}

// Source only may reuse Auto's scores when every route treats a whole-frame box as no crop.
TEST(Decisions, AWholeFrameBoxIsNoBoxOnEveryRoute) {
    VideoInfo source = video(3840, 2160, "source.mkv");
    source.codec_name = "hevc";
    source.pix_fmt = "yuv420p10le";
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
        return vship_filter_chain(test, box, {3840, 1608}, "p010le", 1, "bicubic", std::nullopt, Rational{24, 1},
                                  false);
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
    const CropBox source_whole{3840, 2160, 0, 0};
    EXPECT_EQ(common_picture(source, half, source_whole, half_whole),
              std::pair(std::optional(source_whole), std::optional(half_whole)));
    const std::optional<CropBox> test_cut = common_picture(source, half, bars, half_whole).second;
    ASSERT_TRUE(test_cut);
    EXPECT_FALSE(test_cut->is_noop(1920, 1080));
}

// Use the in-app VVC pictures for detection, including film grain. A raw stream is sampled by byte offset.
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

void check_model_choices() {
    ASSERT_FALSE(decisions()["models"].empty());
    for (const Json& item : decisions()["models"]) {
        VmafOptions options;
        options.model_choice = item["choice"].get<std::string>();
        options.model_choice_v1 = item["choice_v1"].get<std::string>();
        options.custom_model_path = "C:/m/custom.json";
        const int width = item["size"][0].get<int>();
        const int height = item["size"][1].get<int>();
        SCOPED_TRACE(item.dump());
        const auto resolved = [&](auto resolve) -> Json {
            try {
                return portable_model(resolve(options, width, height));
            } catch (const std::exception& error) {
                return Json{{"error", error.what()}};
            }
        };
        EXPECT_EQ(resolved(resolve_model), item["model"]);
        EXPECT_EQ(resolved(resolve_v1_model), item["model_v1"]);
    }
    for (const Json& item : decisions()["resolutions"]) {
        EXPECT_EQ(model_for_resolution(item["size"][0].get<int>(), item["size"][1].get<int>()),
                  item["model"].get<std::string>());
    }
}

TEST(Decisions, VmafModelSelectionAndDisplay) {
    check_model_choices();
    // A bundled model is displayed by version regardless of installation path or separator.
    EXPECT_EQ(model_shown("path=C:/Apps/VideoMetricsLab/resources/models/vmaf_v1.0.16/vmaf_v1.0.16_3d0h.json"),
              "version=vmaf_v1.0.16_3d0h");
    EXPECT_EQ(model_shown("path=C:\\Apps\\models\\vmaf_v1.0.16_hfr\\vmaf_v1.0.16_hfr_3d0h_2160.json"),
              "version=vmaf_v1.0.16_hfr_3d0h_2160");
    EXPECT_EQ(model_shown("version=vmaf_v0.6.1neg"), "version=vmaf_v0.6.1neg");
    // A model file of one's own keeps its path: it is what names it.
    EXPECT_EQ(model_shown("path=Y:/models/mine.json"), "path=Y:/models/mine.json");
    EXPECT_EQ(model_shown(""), "");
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

// The CPU warning counts only selected CPU metrics and ranges over ten minutes.
TEST(LongCpuRun, CountsTheRangeAndTheMetricsCalculated) {
    VideoInfo film = video(3840, 2160);
    film.fps = 24;
    film.duration = 3600;
    VmafOptions options;
    const auto no_gpu = [](VshipBuild) { return false; };
    EXPECT_FALSE(long_cpu_run({"vmaf", "psnr"}, film, film, options, no_gpu));
    const auto both = long_cpu_run({"butteraugli", "vmaf", "ssimulacra2"}, film, film, options, no_gpu);
    ASSERT_TRUE(both);
    EXPECT_EQ(both->keys, (std::vector<std::string>{"ssimulacra2", "butteraugli"}));
    EXPECT_DOUBLE_EQ(both->video_seconds, 3600);
    EXPECT_NEAR(both->scoring_seconds, 3600 * 24 * 0.34, 30);  // a 4K pair: 0.34 s, within 0.1 %
    const auto one = long_cpu_run({"ssimulacra2"}, film, film, options, no_gpu);
    ASSERT_TRUE(one);
    EXPECT_NEAR(one->scoring_seconds, 3600 * 24 * 0.17, 15);
    // With a GPU, only what was put on the CPU counts.
    EXPECT_TRUE(one->no_gpu);
    const auto a_gpu = [](VshipBuild) { return true; };
    EXPECT_FALSE(long_cpu_run({"ssimulacra2", "butteraugli"}, film, film, options, a_gpu));
    VmafOptions chosen = options;
    test::put(chosen.devices, "ssimulacra2", MetricDevice::cpu);
    const auto put = long_cpu_run({"ssimulacra2", "butteraugli"}, film, film, chosen, a_gpu);
    ASSERT_TRUE(put);
    EXPECT_EQ(put->keys, std::vector<std::string>{"ssimulacra2"});
    EXPECT_FALSE(put->no_gpu);
    options.set_time_range(0, 600'000);  // 10 minutes: not long
    EXPECT_FALSE(long_cpu_run({"ssimulacra2"}, film, film, options, no_gpu));
    options.set_time_range(1'800'000, 0);  // the last 30 minutes
    const auto last = long_cpu_run({"ssimulacra2"}, film, film, options, no_gpu);
    ASSERT_TRUE(last);
    EXPECT_NEAR(last->video_seconds, 1800, 1e-9);

    // The sample starts at minute 20. Resolution tests ignore the lead.
    VideoInfo sample = film;
    sample.duration = 1800;
    VmafOptions led;
    led.leads.source = 1200 * 24;
    const auto check_duration = [&](const VideoInfo& test, double seconds) {
        SCOPED_TRACE(seconds);
        const auto run = long_cpu_run({"ssimulacra2"}, film, test, led, no_gpu);
        ASSERT_TRUE(run);
        EXPECT_DOUBLE_EQ(run->video_seconds, seconds);
    };
    check_duration(sample, 1800);
    led.set_compared_range({2000 * 24, 2700 * 24, RangeUnit::frames});
    check_duration(sample, 700);
    led.set_compared_range({2000 * 24, 2600 * 24, RangeUnit::frames});
    EXPECT_FALSE(long_cpu_run({"ssimulacra2"}, film, sample, led, no_gpu));  // 10 minutes
    led.set_compared_range({});
    led.resample_test = ResampleTarget{1280, "720p"};
    check_duration(film, 3600);

    using Estimate = std::pair<long long, std::string_view>;
    EXPECT_EQ(rough_time(3 * 86400.0), (Estimate{3, "day"}));
    EXPECT_EQ(rough_time(5.5 * 3600), (Estimate{6, "hour"}));  // halves to even
    EXPECT_EQ(rough_time(4.5 * 3600), (Estimate{4, "hour"}));
    EXPECT_EQ(rough_time(10), (Estimate{1, "minute"}));
}

}  // namespace
}  // namespace vml
