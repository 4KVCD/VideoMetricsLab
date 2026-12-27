#include "vml/frame_extract.h"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <iterator>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "reference.h"
#include "vml/platform/system.h"
#include "vml/video_playback.h"

namespace vml {
namespace {

using Json = nlohmann::json;
using Command = std::vector<std::string>;

template <class Args>
auto option(Args& command, const std::string& name) {
    const auto pos = std::find(command.begin(), command.end(), name);
    if (pos == command.end() || std::next(pos) == command.end()) {
        throw std::runtime_error("Missing argument for " + name + " in " + Json(command).dump());
    }
    return std::next(pos);
}

std::string argument(const Command& command, const std::string& name) {
    return *option(command, name);
}

VideoInfo video_from(const Json& data) {
    VideoInfo info;
    info.path = platform::path_from_text(data.at("path").get<std::string>());
    info.width = data.at("width");
    info.height = data.at("height");
    info.fps = test::reference_number(data.at("fps")).value();
    info.sar = data.at("sar");
    info.pix_fmt = data.at("pix_fmt");
    info.color_primaries = data.at("color_primaries");
    info.color_space = data.at("color_space");
    info.color_transfer = data.at("color_transfer");
    info.color_range = data.at("color_range");
    info.start_offset = test::reference_number(data.at("start_offset")).value();
    return info;
}

PreviewColorSettings colours_from(const Json& data) {
    PreviewColorSettings colours;
    colours.mode = preview_color_mode_from(data.at("mode").get<std::string>());
    if (!data.at("hdr").is_null()) {
        colours.display_hdr_enabled = data.at("hdr").get<bool>();
    }
    if (!data.at("white").is_null()) {
        colours.display_sdr_white_nits = data.at("white").get<double>();
    }
    return colours;
}

TEST(FrameExtract, PreparesFramesAsThePythonAppDoes) {
    const Json reference = test::load_reference("frame_extract.json");
    std::map<std::string, PreviewColorSettings> colours;
    const Json& colour_cases = reference.at("colours");
    ASSERT_FALSE(colour_cases.empty());
    for (const Json& item : colour_cases) {
        const PreviewColorSettings settings = colours_from(item);
        EXPECT_EQ(preview_color_mode_value(settings.mode), item.at("mode").get<std::string>());
        EXPECT_EQ(settings.target_nits(), test::reference_number(item.at("target_nits")).value()) << item.at("name");
        colours[item.at("name")] = settings;
    }

    const Json& comparisons = reference.at("comparisons");
    ASSERT_FALSE(comparisons.empty());
    for (const Json& item : comparisons) {
        SCOPED_TRACE(item.at("name").get<std::string>());
        FrameComparison comparison;
        comparison.source_info = video_from(item.at("source"));
        comparison.distorted_info = video_from(item.at("distorted"));
        comparison.source_crop = test::crop_from(item.at("source_crop"));
        comparison.distorted_crop = test::crop_from(item.at("distorted_crop"));
        comparison.scale_direction = item.at("scale_direction") == "distorted_to_source"
                                         ? ScaleDirection::distorted_to_source
                                         : ScaleDirection::source_to_distorted;
        comparison.scale_algorithm = item.at("scale_algorithm");
        if (!item.at("resample_width").is_null()) {
            comparison.resample_target = ResampleTarget{item.at("resample_width").get<int>(), "test"};
        }
        comparison.fps = test::reference_number(item.at("fps")).value();
        comparison.frame_count = item.at("frame_count");
        comparison.auto_crop_pending = item.at("auto_crop_pending");
        EXPECT_EQ(comparison_dimensions(comparison), (Size{item.at("dimensions")[0], item.at("dimensions")[1]}));
        for (const Json& side_case : item.at("sides")) {
            const FrameSide side = side_case.at("side") == "source" ? FrameSide::source : FrameSide::distorted;
            SCOPED_TRACE(side_case.at("side").get<std::string>());
            for (const auto& [name, filter] : side_case.at("filters").items()) {
                EXPECT_EQ(frame_filter(comparison, side, colours.at(name)), filter.get<std::string>()) << name;
            }
            for (const auto& [frame, expected] : side_case.at("commands").items()) {
                auto wanted = expected.get<Command>();
                const auto command =
                    build_frame_command("<ffmpeg>", comparison, side, std::stoll(frame), colours.at("display-aware, unknown"));
#ifndef _WIN32
                // Resolve the Windows reference path on this platform.
                const auto input = option(wanted, "-i");
                *input = platform::path_text(std::filesystem::weakly_canonical(frame_input_path(comparison, side)));
#endif
                EXPECT_EQ(command, wanted) << "frame " << frame;
            }
        }
    }

    for (const Json& item : reference.at("hdr_kinds")) {
        const std::optional<std::string> kind = hdr_kind(video_from(item.at("video")));
        EXPECT_EQ(kind.value_or("none"), item.at("kind").is_null() ? "none" : item.at("kind").get<std::string>())
            << item.at("video").at("path");
    }
    for (const Json& item : reference.at("seeks")) {
        EXPECT_EQ(seek_seconds(video_from(item.at("video")), item.at("frame"), test::reference_number(item.at("fps")).value()),
                  test::reference_number(item.at("seconds")).value())
            << item.at("frame");
    }
    FrameComparison no_rate;
    no_rate.source_info.path = "source.mkv";
    try {
        build_frame_command("<ffmpeg>", no_rate, FrameSide::source, 0);
        ADD_FAILURE() << "no error";
    } catch (const FrameExtractError& error) {
        EXPECT_EQ(error.what(), reference.at("no_frame_rate").get<std::string>());
    }
}

FrameComparison comparison_of(const char* path, double fps = 24000.0 / 1001, const char* format = "") {
    FrameComparison pair;
    auto& source = pair.source_info;
    source.path = path;
    source.format_name = format;
    source.width = 1920;
    source.height = 1080;
    source.fps = pair.fps = fps;
    pair.distorted_info = source;
    return pair;
}

Command still(const FrameComparison& pair, long long frame, SeekTiming timing = {}) {
    return build_frame_command("<ffmpeg>", pair, FrameSide::source, frame, {}, timing);
}

Command playback(const FrameComparison& pair, long long frame, SeekTiming timing = {}) {
    return build_playback_command("<ffmpeg>", pair, FrameSide::source, frame, {}, {}, std::nullopt,
                                  PlaybackProcessing::cpu, timing);
}

// Trim before any filter can renumber frames. Both paths must reach the same picture.
void expect_seek(const FrameComparison& pair, long long frame, SeekTiming timing, const std::string& start,
                 const std::string& trim = "") {
    SCOPED_TRACE(::testing::Message() << pair.source_info.format_name << " frame " << frame << ", -ss " << start);
    const auto png = still(pair, frame, timing);
    const auto video = playback(pair, frame, timing);
    EXPECT_EQ(argument(png, "-ss"), start);
    EXPECT_EQ(argument(video, "-ss"), start);
    const auto graph = argument(video, "-filter_complex");
    const auto prefix = trim.empty() ? std::string{} : "trim=start=" + trim + ",";
    EXPECT_EQ(argument(png, "-vf"), prefix + frame_filter(pair, FrameSide::source));
    if (trim.empty()) {
        EXPECT_EQ(graph.find("trim=start="), std::string::npos) << graph;
    } else {
        EXPECT_NE(graph.find("[in0]" + prefix), std::string::npos) << graph;
    }
}

TEST(FrameExtract, OpenGopBacksUpOnlyBeyondFfmpegsOwnAllowance) {
    const auto pair = comparison_of("source.mp4", 30000.0 / 1001);
    const auto plain = still(pair, 460);
    EXPECT_EQ(still(pair, 460, {0.08, {}}), plain);
    EXPECT_EQ(still(pair, 460, {0.1, {}}), plain);
    expect_seek(pair, 460, {}, "15.344495833");
    expect_seek(pair, 460, {1.2012, {}}, "14.143295833", "1.201200000");
    expect_seek(pair, 10, {1.2012, {}}, "0.000000000", "0.329495833");
}

TEST(FrameExtract, MissingPresentationTimesUseTheFirstDecodedPicture) {
    const std::string vc1 = "#tb 0: 1/1000\n"
                            "0,  0, -9223372036854775808, 42, 9233, 0x99bde5a1\n"
                            "0, 42, -9223372036854775808, 42,    5, 0x010f0100\n"
                            "0, 83, -9223372036854775808, 42, 1561, 0xa6d7078b, F=0x0\n";
    EXPECT_TRUE(packets_lack_pts(vc1));
    EXPECT_FALSE(packets_lack_pts(""));
    EXPECT_EQ(keyframe_lead_from_listing(vc1), 0.0);
    EXPECT_FALSE(first_picture_from_listing(""));
    EXPECT_FALSE(first_picture_from_listing(vc1));
    const auto first = first_picture_from_listing("#tb 0: 1/1000\n0, 42, 42, 42, 3110400, 0xeb53d44d\n");
    ASSERT_TRUE(first);
    EXPECT_DOUBLE_EQ(*first, 0.042);
    const auto pair = comparison_of("source.mkv");
    expect_seek(pair, 1000, {}, "41.703119792");
    expect_seek(pair, 1000, {0, first}, "41.745119792");
    EXPECT_DOUBLE_EQ(seek_seconds(pair.source_info, 0, pair.fps, first), 0.042 - 0.125 / pair.fps);
}

TEST(FrameExtract, UsesTheLargestValidPacketLeadCappedAtTenSeconds) {
    const std::string reordered = "#tb 0: 1/1000\n"
                                  "0, -83,   0, 42, 50000, 0x1\n"
                                  "0, -42, 125, 42,  2000, 0x2, F=0x0\n"
                                  "0,   0,  42, 42,   900, 0x3, F=0x0\n"
                                  "0,  42,  83, 42,   900, 0x4, F=0x0\n";
    EXPECT_FALSE(packets_lack_pts(reordered));
    EXPECT_DOUBLE_EQ(keyframe_lead_from_listing(reordered), 0.167);
    EXPECT_DOUBLE_EQ(keyframe_lead_from_listing("#tb 0: 1/30000\n0, -36036, 0, 1001, 80000, 0x1\n"
                                                "0, -35035, 1001, 1001, 4000, 0x2, F=0x0\n"), 1.2012);
    EXPECT_EQ(keyframe_lead_from_listing("#tb 0: 1/1000\n0, -9223372036854775807, 9223372036854775807, 42, 9, 0x1\n"),
              10.0);
    EXPECT_EQ(keyframe_lead_from_listing(""), 0.0);
}

TEST(FrameExtract, UnindexedSeeksCoverTheLongestGopAndUseVideoTimeAtTheStart) {
    // Two keyframes three frames apart, then four more frames before the sample ends.
    const std::string first = "#tb 0: 1/90000\n0, -7508, 0, 3753, 11823, 0x1, S=1, MPEGTS Stream ID, 1, 0xe0\n"
                              "0, -3754, 11261, 3753, 4000, 0x2, F=0x0, S=1, MPEGTS Stream ID, 1\n";
    const auto interval = keyframe_interval_from_listing(first +
        "0,     0,  3754, 3753,  4000, 0x3, F=0x0\n"
        "0,  3754,  7508, 3753, 11823, 0x4, F=0x5\n"
        "0,  7508, 26276, 3753,  4000, 0x5, F=0x0\n"
        "0, 11261, 15015, 3753,  4000, 0x6, F=0x0\n"
        "0, 15015, 18769, 3753,  4000, 0x7, F=0x0\n"
        "0, 18769, 22523, 3753,  4000, 0x8, F=0x0\n");
    ASSERT_TRUE(interval);
    EXPECT_DOUBLE_EQ(*interval, 15015.0 / 90000);
    EXPECT_FALSE(keyframe_interval_from_listing(first));
    EXPECT_FALSE(keyframe_interval_from_listing(""));

    auto pair = comparison_of("source.ts");
    pair.source_info.start_offset = 0.5;  // earlier audio
    const SeekTiming unknown{0, {}, std::numeric_limits<double>::infinity()};
    for (const std::string format : {"mpeg", "mpegts", "matroska,webm"}) {
        SCOPED_TRACE(format);
        pair.source_info.format_name = format;
        pair.distorted_info = pair.source_info;
        const bool indexed = format == "matroska,webm";
        EXPECT_EQ(seeks_to_any_packet(pair.source_info), !indexed);
        if (!indexed) {
            const SeekTiming gop{0.0834, {}, 2.1854};
            expect_seek(pair, 200, gop, "6.651053125", "2.185400000");
            expect_seek(pair, 30, gop, "0.000000000", "1.246036458");
        }
        expect_seek(pair, 200, unknown, "0.000000000", indexed ? "8.836453125" : "8.336453125");
        const auto audio = build_audio_command("ffplay", pair, 200, 1.75);
        ASSERT_TRUE(audio);
        EXPECT_EQ(argument(*audio, "-ss"), indexed ? "8.841666667" : "10.091666667");
    }
}

TEST(FrameExtract, RawStreamsCountFromTheStartInStillsAndPlayback) {
    auto pair = comparison_of("source.266", 60, "vvc");
    pair.source_info.timed_raw = true;
    pair.distorted_info = pair.source_info;
    const auto png = still(pair, 45);
    const auto video = playback(pair, 45);
    for (const auto* command : {&png, &video}) {
        EXPECT_EQ(std::count(command->begin(), command->end(), "-ss"), 0);
        EXPECT_EQ(argument(*command, "-framerate"), "60.0");
    }
    EXPECT_TRUE(argument(png, "-vf").starts_with("select=gte(n\\,45),"));
    EXPECT_NE(argument(video, "-filter_complex").find("[in0]select=gte(n\\,45)"), std::string::npos);
}

TEST(FrameExtract, ExportOnlyChangesPngCompression) {
    auto pair = comparison_of("source.mkv", 24);
    pair.source_info.width = pair.distorted_info.width = 3840;
    pair.source_info.height = pair.distorted_info.height = 2160;
    Command shown = still(pair, 100);
    const auto saved = build_frame_command("<ffmpeg>", pair, FrameSide::source, 100, {}, {}, PngEncoding::compressed);
    const Command tail{"-compression_level", "0", "-pred", "none", "pipe:1"};
    ASSERT_GT(shown.size(), tail.size());
    EXPECT_TRUE(std::equal(tail.rbegin(), tail.rend(), shown.rbegin()));
    *option(shown, "-compression_level") = "2";
    *option(shown, "-pred") = "paeth";
    EXPECT_EQ(saved, shown);
}

// A test video scored scaled to one size because its size changes (a 720p
// start, scored at the 1080p source's size) is shown as decoded: its crop,
// in the 1920x1080 pixels it was scored at, in its own 1280x720 ones.
TEST(FrameExtract, ShowsAVideoScoredAtAnotherSizeAsDecoded) {
    ComparisonResult result;
    result.source_info.width = 1920;
    result.source_info.height = 1080;
    result.distorted_info.width = 1280;
    result.distorted_info.height = 720;
    result.distorted_info.scaled_to = std::pair(1920, 1080);
    result.source_crop = CropBox{1920, 596, 0, 242};
    result.distorted_crop = CropBox{1920, 596, 0, 242};
    FrameComparison shown = FrameComparison::from_result(result);
    EXPECT_FALSE(shown.distorted_info.scaled_to.has_value());
    EXPECT_EQ(shown.distorted_crop, (CropBox{1280, 396, 0, 162}));
    EXPECT_EQ(shown.source_crop, result.source_crop);
    result.distorted_crop = CropBox{1920, 1080, 0, 0};
    shown = FrameComparison::from_result(result);
    ASSERT_TRUE(shown.distorted_crop);
    EXPECT_TRUE(shown.distorted_crop->is_noop(1280, 720));
}

// An untagged encode of a PQ source is shown as the metrics read it, with
// the source's colours (tone-mapped as HDR, not shown as SDR); its scores'
// record keeps its own tags.
TEST(FrameExtract, ShowsAnUntaggedVideoWithTheOthersColours) {
    ComparisonResult result;
    for (VideoInfo* info : {&result.source_info, &result.distorted_info}) {
        info->width = 3840;
        info->height = 2160;
        info->pix_fmt = "yuv420p10le";
    }
    result.source_info.color_space = "bt2020nc";
    result.source_info.color_transfer = "smpte2084";
    result.source_info.color_primaries = "bt2020";
    const FrameComparison shown = FrameComparison::from_result(result);
    EXPECT_EQ(shown.distorted_info.color_transfer, "smpte2084");
    EXPECT_EQ(shown.distorted_info.color_primaries, "bt2020");
    EXPECT_EQ(shown.distorted_info.color_space, "bt2020nc");
    EXPECT_EQ(shown.source_info.color_transfer, "smpte2084");
    EXPECT_TRUE(result.distorted_info.color_transfer.empty());
}

}  // namespace
}  // namespace vml
