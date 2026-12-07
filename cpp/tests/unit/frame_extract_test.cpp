// Video Compare's still frames held to the Python app's (reference/
// frame_extract.json, from its frame_extract.py): each side's filter chain
// and FFmpeg command in every colour mode, the seek times, the compared size,
// the HDR family of a video and the SDR white level; and, with FFmpeg, a
// real frame of a clip.
#include "vml/frame_extract.h"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <limits>
#include <string>
#include <vector>

#include "reference.h"
#include "test_videos.h"
#include "vml/platform/system.h"
#include "vml/video_playback.h"

namespace vml {
namespace {

using Json = nlohmann::json;

// A SeekTiming with this lead (set by name: GCC's -Wextra stops at a designated initializer that leaves some out).
SeekTiming with_lead(double lead) {
    SeekTiming timing;
    timing.lead = lead;
    return timing;
}

VideoInfo video_from(const Json& data) {
    VideoInfo info;
    info.path = platform::path_from_text(data.at("path").get<std::string>());
    info.width = data.at("width");
    info.height = data.at("height");
    info.fps = *test::reference_number(data.at("fps"));
    info.sar = data.at("sar");
    info.pix_fmt = data.at("pix_fmt");
    info.color_primaries = data.at("color_primaries");
    info.color_space = data.at("color_space");
    info.color_transfer = data.at("color_transfer");
    info.color_range = data.at("color_range");
    info.start_offset = *test::reference_number(data.at("start_offset"));
    return info;
}

std::optional<CropBox> crop_from(const Json& data) {
    return data.is_null() ? std::nullopt : std::optional(CropBox{data[0], data[1], data[2], data[3]});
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
        EXPECT_EQ(settings.target_nits(), *test::reference_number(item.at("target_nits"))) << item.at("name");
        colours[item.at("name")] = settings;
    }

    const Json& comparisons = reference.at("comparisons");
    ASSERT_FALSE(comparisons.empty());
    for (const Json& item : comparisons) {
        SCOPED_TRACE(item.at("name").get<std::string>());
        FrameComparison comparison;
        comparison.source_info = video_from(item.at("source"));
        comparison.distorted_info = video_from(item.at("distorted"));
        comparison.source_crop = crop_from(item.at("source_crop"));
        comparison.distorted_crop = crop_from(item.at("distorted_crop"));
        comparison.scale_direction = item.at("scale_direction") == "distorted_to_source"
                                         ? ScaleDirection::distorted_to_source
                                         : ScaleDirection::source_to_distorted;
        comparison.scale_algorithm = item.at("scale_algorithm");
        if (!item.at("resample_width").is_null()) {
            comparison.resample_target = ResampleTarget{item.at("resample_width").get<int>(), "test"};
        }
        comparison.fps = *test::reference_number(item.at("fps"));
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
                std::vector<std::string> wanted = expected.get<std::vector<std::string>>();
                const std::vector<std::string> command =
                    build_frame_command("<ffmpeg>", comparison, side, std::stoll(frame), colours.at("display-aware, unknown"));
#ifndef _WIN32
                // The Python app's paths are Windows paths, which are no
                // absolute paths here: compared as this system completes them.
                const auto input = std::find(wanted.begin(), wanted.end(), "-i") + 1;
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
        EXPECT_EQ(seek_seconds(video_from(item.at("video")), item.at("frame"), *test::reference_number(item.at("fps"))),
                  *test::reference_number(item.at("seconds")))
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

// A video whose keyframes are decoded long before they are shown (VVenC's
// random access in an MP4: 1.2 s) is sought that much earlier, the frames
// before the one asked for trimmed by their times, before any filter that
// numbers them anew; near its start, from the start. A short lead, which
// FFmpeg's own allowance covers, leaves the command as it was.
TEST(FrameExtract, SeeksEarlierWhereKeyframesAreDecodedLongBeforeShown) {
    FrameComparison comparison;
    comparison.source_info.path = "source.mp4";
    comparison.source_info.width = 1920;
    comparison.source_info.height = 1080;
    comparison.distorted_info = comparison.source_info;
    comparison.fps = 30000.0 / 1001.0;
    const auto argument = [](const std::vector<std::string>& command, const std::string& name) {
        return *(std::find(command.begin(), command.end(), name) + 1);
    };
    const std::vector<std::string> plain = build_frame_command("<ffmpeg>", comparison, FrameSide::source, 460);
    const SeekTiming vvenc = with_lead(1.2012);
    EXPECT_EQ(build_frame_command("<ffmpeg>", comparison, FrameSide::source, 460, {}, with_lead(0.08)), plain);
    const std::vector<std::string> early = build_frame_command("<ffmpeg>", comparison, FrameSide::source, 460, {}, vvenc);
    EXPECT_EQ(argument(plain, "-ss"), "15.344495833");
    EXPECT_EQ(argument(early, "-ss"), "14.143295833");
    EXPECT_EQ(argument(early, "-vf"), "trim=start=1.201200000," + argument(plain, "-vf"));
    const std::vector<std::string> start = build_frame_command("<ffmpeg>", comparison, FrameSide::source, 10, {}, vvenc);
    EXPECT_EQ(argument(start, "-ss"), "0.000000000");
    EXPECT_EQ(argument(start, "-vf").substr(0, 23), "trim=start=0.329495833,");
    const std::vector<std::string> playback = build_playback_command(
        "<ffmpeg>", comparison, FrameSide::source, 460, {}, {}, std::nullopt, PlaybackProcessing::cpu, vvenc);
    EXPECT_EQ(argument(playback, "-ss"), "14.143295833");
    EXPECT_NE(argument(playback, "-filter_complex").find("[in0]trim=start=1.201200000,"), std::string::npos);
}

// The lead is read from packets that have both times. A VC-1 stream in
// Matroska lists most of its presentation times as none (the smallest
// 64-bit number), which once overflowed into a lead of ages: a seek an hour
// in then started at 0 and decoded the whole hour. A wrong listing is held
// to 10 s.
TEST(FrameExtract, ReadsTheKeyframeLeadFromPacketsWithBothTimes) {
    EXPECT_EQ(keyframe_lead_from_listing("#tb 0: 1/1000\n"
                                         "0,          0, -9223372036854775808,       42,     9233, 0x99bde5a1\n"
                                         "0,         42, -9223372036854775808,       42,        5, 0x010f0100\n"
                                         "0,         83, -9223372036854775808,       42,     1561, 0xa6d7078b, F=0x0\n"),
              0.0);
    // B-frames: a P-frame shown four frames after it is decoded.
    EXPECT_DOUBLE_EQ(keyframe_lead_from_listing("#tb 0: 1/1000\n"
                                                "0,        -83,          0,       42,    50000, 0x00000001\n"
                                                "0,        -42,        125,       42,     2000, 0x00000002, F=0x0\n"
                                                "0,          0,         42,       42,      900, 0x00000003, F=0x0\n"
                                                "0,         42,         83,       42,      900, 0x00000004, F=0x0\n"),
                     0.167);
    // VVenC's random access: 32 frames at 30000/1001.
    EXPECT_DOUBLE_EQ(keyframe_lead_from_listing("#tb 0: 1/30000\n"
                                                "0,     -36036,          0,     1001,    80000, 0x00000001\n"
                                                "0,     -35035,       1001,     1001,     4000, 0x00000002, F=0x0\n"),
                     36036.0 / 30000.0);
    EXPECT_EQ(keyframe_lead_from_listing("#tb 0: 1/1000\n"
                                         "0, -9223372036854775807, 9223372036854775807, 42, 9, 0x00000001\n"),
              10.0);
    EXPECT_EQ(keyframe_lead_from_listing(""), 0.0);
}

// A VC-1 Blu-ray remux in Matroska has no presentation times: FFmpeg stamps
// each picture with the next packet's decoding time, so its first picture is
// at 0.042 s, not at the 0.000 the container states, and a frame sought from
// 0.000 came out as the one before it. Its frames are sought from its first
// picture; a video whose packets have their times is sought as it was.
TEST(FrameExtract, AVideoWithoutPresentationTimesIsSoughtFromItsFirstPicture) {
    const std::string vc1 = "#tb 0: 1/1000\n"
                            "0,          0, -9223372036854775808,       42,     9233, 0x99bde5a1\n"
                            "0,         42, -9223372036854775808,       42,        5, 0x010f0100\n";
    const std::string b_frames = "#tb 0: 1/1000\n"
                                 "0,        -83,          0,       42,    50000, 0x00000001\n"
                                 "0,        -42,        125,       42,     2000, 0x00000002, F=0x0\n";
    EXPECT_TRUE(packets_lack_pts(vc1));
    EXPECT_FALSE(packets_lack_pts(b_frames));
    EXPECT_FALSE(packets_lack_pts(""));
    EXPECT_DOUBLE_EQ(*first_picture_from_listing("#tb 0: 1/1000\n"
                                                 "0,         42,         42,       42,  3110400, 0xeb53d44d\n"),
                     0.042);
    EXPECT_EQ(first_picture_from_listing(""), std::nullopt);
    EXPECT_EQ(first_picture_from_listing("#tb 0: 1/1000\n0, 0, -9223372036854775808, 42, 5, 0x00000001\n"),
              std::nullopt);

    FrameComparison comparison;
    comparison.source_info.path = "source.mkv";
    comparison.source_info.width = 1920;
    comparison.source_info.height = 1080;
    comparison.distorted_info = comparison.source_info;
    comparison.fps = 24000.0 / 1001.0;
    const auto argument = [](const std::vector<std::string>& command, const std::string& name) {
        return *(std::find(command.begin(), command.end(), name) + 1);
    };
    const std::vector<std::string> stated = build_frame_command("<ffmpeg>", comparison, FrameSide::source, 1000);
    EXPECT_EQ(argument(stated, "-ss"), "41.703119792");
    const SeekTiming late{.first_picture = 0.042};
    EXPECT_EQ(argument(build_frame_command("<ffmpeg>", comparison, FrameSide::source, 1000, {}, late), "-ss"),
              "41.745119792");
    EXPECT_EQ(argument(build_playback_command("<ffmpeg>", comparison, FrameSide::source, 1000, {}, {}, std::nullopt,
                                              PlaybackProcessing::cpu, late),
                       "-ss"),
              "41.745119792");
    // Its first frame: from its first picture, not before it.
    EXPECT_DOUBLE_EQ(seek_seconds(comparison.source_info, 0, comparison.fps, 0.042),
                     0.042 - 0.125 / comparison.fps);
}

// An MPEG-TS's (or MPEG-PS's) seek lands on the packet at the time asked,
// keyframe or not, and decoding starts at the next keyframe: frame 30 of a
// video with a keyframe every 48 frames came out as frame 48, and a frame in
// the last keyframe interval as none. Such a video is sought its longest
// keyframe interval (plus its lead) earlier, the frames before trimmed; other
// containers, which seek to keyframes, as they were. Read from its start, an
// MPEG-TS's frames are timed from its video's first, not from an earlier
// sound's start.
TEST(FrameExtract, AnMpegTsIsSoughtAKeyframeIntervalEarly) {
    // Keyframes (no flags, or odd ones) 3 frames apart, then a part of the
    // next interval 4 frames long, at 90 kHz.
    const std::string listing = "#tb 0: 1/90000\n"
                                "0,      -7508,          0,     3753,    11823, 0x1, S=1, MPEGTS Stream ID, 1, 0xe0\n"
                                "0,      -3754,      11261,     3753,     4000, 0x2, F=0x0, S=1, MPEGTS Stream ID, 1\n"
                                "0,          0,       3754,     3753,     4000, 0x3, F=0x0\n"
                                "0,       3754,       7508,     3753,    11823, 0x4, F=0x5\n"
                                "0,       7508,      26276,     3753,     4000, 0x5, F=0x0\n"
                                "0,      11261,      15015,     3753,     4000, 0x6, F=0x0\n"
                                "0,      15015,      18769,     3753,     4000, 0x7, F=0x0\n"
                                "0,      18769,      22523,     3753,     4000, 0x8, F=0x0\n";
    EXPECT_DOUBLE_EQ(*keyframe_interval_from_listing(listing), 15015.0 / 90000.0);
    EXPECT_EQ(keyframe_interval_from_listing("#tb 0: 1/90000\n0, -7508, 0, 3753, 11823, 0x1\n"
                                             "0, -3754, 11261, 3753, 4000, 0x2, F=0x0\n"),
              std::nullopt);
    EXPECT_EQ(keyframe_interval_from_listing(""), std::nullopt);

    FrameComparison comparison;
    comparison.source_info.path = "source.ts";
    comparison.source_info.format_name = "mpeg";
    EXPECT_TRUE(seeks_to_any_packet(comparison.source_info));
    comparison.source_info.format_name = "matroska,webm";
    EXPECT_FALSE(seeks_to_any_packet(comparison.source_info));
    comparison.source_info.format_name = "mpegts";
    EXPECT_TRUE(seeks_to_any_packet(comparison.source_info));
    comparison.source_info.start_offset = 0.5;  // the sound starts half a second earlier
    comparison.source_info.width = 1920;
    comparison.source_info.height = 1080;
    comparison.distorted_info = comparison.source_info;
    comparison.fps = 24000.0 / 1001.0;
    const auto argument = [](const std::vector<std::string>& command, const std::string& name) {
        return *(std::find(command.begin(), command.end(), name) + 1);
    };
    // 48 frames (2.002 s), a lead of 0.0834 s and a tenth of a second.
    SeekTiming ts = with_lead(0.0834);
    ts.reach = 2.1854;
    const std::vector<std::string> still = build_frame_command("<ffmpeg>", comparison, FrameSide::source, 200, {}, ts);
    EXPECT_EQ(argument(still, "-ss"), "6.651053125");
    EXPECT_EQ(argument(still, "-vf").substr(0, 23), "trim=start=2.185400000,");
    const std::vector<std::string> playback = build_playback_command(
        "<ffmpeg>", comparison, FrameSide::source, 200, {}, {}, std::nullopt, PlaybackProcessing::cpu, ts);
    EXPECT_EQ(argument(playback, "-ss"), "6.651053125");
    EXPECT_NE(argument(playback, "-filter_complex").find("[in0]trim=start=2.185400000,"), std::string::npos);
    // Near the start, or without two keyframes known, from the start, timed from the video's.
    const std::vector<std::string> near = build_frame_command("<ffmpeg>", comparison, FrameSide::source, 30, {}, ts);
    EXPECT_EQ(argument(near, "-ss"), "0.000000000");
    EXPECT_EQ(argument(near, "-vf").substr(0, 23), "trim=start=1.246036458,");
    SeekTiming unknown;
    unknown.reach = std::numeric_limits<double>::infinity();
    const std::vector<std::string> far =
        build_frame_command("<ffmpeg>", comparison, FrameSide::source, 200, {}, unknown);
    EXPECT_EQ(argument(far, "-ss"), "0.000000000");
    EXPECT_EQ(argument(far, "-vf").substr(0, 23), "trim=start=8.336453125,");
    // Cut mid-GOP, its first picture 1.25 s after its first packet: the sound
    // starts with the frames, from that picture.
    EXPECT_EQ(argument(*build_audio_command("ffplay", comparison, 200, 1.75), "-ss"), "10.091666667");
    // Another container read from its start: on the file's clock, as before,
    // its sound too.
    comparison.source_info.format_name = "matroska,webm";
    comparison.distorted_info = comparison.source_info;
    EXPECT_EQ(argument(build_frame_command("<ffmpeg>", comparison, FrameSide::source, 200, {}, unknown), "-vf")
                  .substr(0, 23),
              "trim=start=8.836453125,");
    EXPECT_EQ(argument(*build_audio_command("ffplay", comparison, 200, 1.75), "-ss"), "8.841666667");
}

// A still the user saves is the same picture, compressed: only the PNG's
// settings differ from the tab's own stored one.
TEST(FrameExtract, ASavedStillIsTheSamePictureCompressed) {
    FrameComparison comparison;
    comparison.source_info.path = "source.mkv";
    comparison.source_info.width = 3840;
    comparison.source_info.height = 2160;
    comparison.distorted_info = comparison.source_info;
    comparison.fps = 24;
    const std::vector<std::string> shown = build_frame_command("<ffmpeg>", comparison, FrameSide::source, 100);
    const std::vector<std::string> saved =
        build_frame_command("<ffmpeg>", comparison, FrameSide::source, 100, {}, {}, PngEncoding::compressed);
    const std::vector<std::string> stored = {"-compression_level", "0", "-pred", "none", "pipe:1"};
    const std::vector<std::string> compressed = {"-compression_level", "2", "-pred", "paeth", "pipe:1"};
    ASSERT_GT(shown.size(), stored.size());
    EXPECT_TRUE(std::equal(stored.begin(), stored.end(), shown.end() - 5));
    EXPECT_TRUE(std::equal(compressed.begin(), compressed.end(), saved.end() - 5));
    EXPECT_EQ(std::vector<std::string>(shown.begin(), shown.end() - 5),
              std::vector<std::string>(saved.begin(), saved.end() - 5));
}

// FFmpeg ignores -ss on a raw stream and starts at its first frame, so every
// frame asked for would show that one. It is read at its rate and counted.
TEST(FrameExtract, ARawStreamsFramesAreCountedFromItsStart) {
    FrameComparison comparison;
    comparison.source_info.path = "source.266";
    comparison.source_info.format_name = "vvc";
    comparison.source_info.width = 1920;
    comparison.source_info.height = 1080;
    comparison.source_info.timed_raw = true;
    comparison.source_info.fps = 60;
    comparison.distorted_info = comparison.source_info;
    comparison.fps = 60;
    const auto argument = [](const std::vector<std::string>& command, const std::string& name) {
        return *(std::find(command.begin(), command.end(), name) + 1);
    };
    const std::vector<std::string> still = build_frame_command("<ffmpeg>", comparison, FrameSide::source, 45);
    EXPECT_EQ(std::find(still.begin(), still.end(), "-ss"), still.end());
    EXPECT_EQ(argument(still, "-framerate"), "60.0");
    EXPECT_EQ(argument(still, "-vf").substr(0, 16), "select=gte(n\\,45");
    const std::vector<std::string> playback =
        build_playback_command("<ffmpeg>", comparison, FrameSide::source, 45, {}, {}, std::nullopt, PlaybackProcessing::cpu);
    EXPECT_EQ(std::find(playback.begin(), playback.end(), "-ss"), playback.end());
    EXPECT_EQ(argument(playback, "-framerate"), "60.0");
    EXPECT_NE(argument(playback, "-filter_complex").find("[in0]select=gte(n\\,45)"), std::string::npos);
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
