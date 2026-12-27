// Video Compare's playback commands held to reference/playback.json: each video's decoding command as a decoder worker
// runs it, for pairs with HDR, crops, black bars still to detect and untagged video, both sides and the source as it is
// played, in every processing and colour mode, fitted and at full size; the sizes decoded at; the test videos decoded
// beside the one shown; the soundtrack.
#include "vml/video_playback.h"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <map>
#include <string>
#include <vector>

#include "preview_reference.h"

namespace vml {
namespace {

using Json = nlohmann::json;

TEST(VideoPlayback, SeekAndPresentationAgreeAtHalfFrameTies) {
    EXPECT_EQ(playback_frame_at_ms(2300, 25), 58);
    EXPECT_EQ(playback_frame_at_ns(2'300'000'000, 25), 58);
    EXPECT_EQ(playback_frame_at_ms(2260, 25), 56);
    EXPECT_EQ(playback_frame_at_ns(2'260'000'000, 25), 56);
}

std::optional<std::string> accel_from(const Json& data) {
    return data.is_null() ? std::nullopt : std::optional(data.get<std::string>());
}

TEST(VideoPlayback, DecodesEachVideoAsThePythonAppDoes) {
    const Json reference = test::load_reference("playback.json");
    std::map<std::string, PreviewColorSettings> colours;
    for (const Json& item : reference.at("colours")) {
        colours[item.at("name")] = test::preview_colours(item);
    }
    const std::map<std::string, PlaybackProcessing> modes{{"interop", PlaybackProcessing::interop},
                                                          {"transfer", PlaybackProcessing::transfer},
                                                          {"software", PlaybackProcessing::software},
                                                          {"cpu", PlaybackProcessing::cpu}};
    const Json& commands = reference.at("commands");
    ASSERT_FALSE(commands.empty());
    for (const Json& item : commands) {
        SCOPED_TRACE(item.at("name").get<std::string>());
        // The source as the view plays it: native or scaled down.
        const Json& played = item.at("played");
        auto comparison = test::preview_comparison(item.at("comparison"), test::Preview::playback);
        if (!played.is_null()) comparison = source_playback_comparison(comparison, played == "native");
        const HardwareDecoding plan{accel_from(item.at("plan")[0]), accel_from(item.at("plan")[1])};
        const std::optional<Size> maximum =
            item.at("maximum").is_null() ? std::nullopt : std::optional(Size{item.at("maximum")[0], item.at("maximum")[1]});
        const FrameSide side = item.at("side") == "source" ? FrameSide::source : FrameSide::distorted;
        EXPECT_EQ(build_playback_command("<ffmpeg>", comparison, side, item.at("start_frame"),
                                         colours.at(item.at("colour")), plan, maximum, modes.at(item.at("processing"))),
                  test::preview_command(item.at("command"), frame_input_path(comparison, side)));
        EXPECT_EQ(playback_dimensions(comparison, maximum), (Size{item.at("size")[0], item.at("size")[1]}));
    }

    const Json& audio = reference.at("audio");
    ASSERT_FALSE(audio.empty());
    for (const Json& item : audio) {
        const auto comparison = test::preview_comparison(item.at("comparison"), test::Preview::playback);
        EXPECT_EQ(build_audio_command("C:\\tools\\ffplay.exe", comparison, item.at("frame")),
                  test::preview_command(item.at("command"), frame_input_path(comparison, FrameSide::source)));
    }

    const Json& neighbours = reference.at("neighbours");
    ASSERT_FALSE(neighbours.empty());
    for (const Json& item : neighbours) {
        EXPECT_EQ(neighbour_indices(item.at("count"), item.at("selected"), item.at("width")),
                  item.at("indices").get<std::vector<int>>())
            << item.dump();
    }
}

// The source is scaled down by its decoder only when it plays smaller than
// its crop: native, or beside a test video as large, it plays at its own
// size, whatever its crop (the presenter crops it).
TEST(VideoPlayback, OnlyASourcePlayedSmallerIsScaledByItsDecoder) {
    FrameComparison pair;
    pair.source_info.width = 3840;
    pair.source_info.height = 2160;
    pair.distorted_info = pair.source_info;
    pair.distorted_info.width = 1920;
    pair.distorted_info.height = 1080;
    pair.scale_direction = ScaleDirection::distorted_to_source;
    EXPECT_EQ(source_scaled_size(source_playback_comparison(pair, true)), std::nullopt);
    EXPECT_EQ(source_scaled_size(source_playback_comparison(pair, false)), (Size{1920, 1080}));
    // Letterboxed: cropped first, then scaled to fit the encode's crop.
    pair.source_crop = CropBox{3840, 1608, 0, 276};
    pair.distorted_crop = CropBox{1920, 804, 0, 138};
    EXPECT_EQ(source_scaled_size(source_playback_comparison(pair, false)), (Size{1920, 804}));
    pair.distorted_info = pair.source_info;  // as large as the source
    pair.distorted_crop = pair.source_crop;
    EXPECT_EQ(source_scaled_size(source_playback_comparison(pair, false)), std::nullopt);
}

}  // namespace
}  // namespace vml
