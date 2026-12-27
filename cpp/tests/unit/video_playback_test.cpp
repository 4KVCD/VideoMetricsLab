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

TEST(VideoPlayback, DecodesEachVideoAsThePythonAppDoes) {
    const Json reference = test::load_reference("playback.json");
    std::map<std::string, PreviewColorSettings> colours;
    for (const Json& item : test::rows(reference, "colours", 3)) {
        colours[item.at("name")] = test::preview_colours(item);
    }
    const std::map<std::string, PlaybackProcessing> modes{{"interop", PlaybackProcessing::interop},
                                                          {"transfer", PlaybackProcessing::transfer},
                                                          {"software", PlaybackProcessing::software},
                                                          {"cpu", PlaybackProcessing::cpu}};
    for (const Json& item : test::rows(reference, "commands", 300)) {
        SCOPED_TRACE(item.at("name").get<std::string>());
        // The source as the view plays it: native or scaled down.
        const Json& played = item.at("played");
        auto comparison = test::preview_comparison(item.at("comparison"), test::Preview::playback);
        if (!played.is_null()) comparison = source_playback_comparison(comparison, played == "native");
        const auto& inputs = test::rows(item, "plan", 2);
        const HardwareDecoding plan{test::optional_text(inputs.at(0)), test::optional_text(inputs.at(1))};
        std::optional<Size> maximum;
        if (!item.at("maximum").is_null()) maximum = item.at("maximum").get<Size>();
        const FrameSide side = item.at("side") == "source" ? FrameSide::source : FrameSide::distorted;
        EXPECT_EQ(build_playback_command("<ffmpeg>", comparison, side, item.at("start_frame"),
                                         colours.at(item.at("colour")), plan, maximum, modes.at(item.at("processing"))),
                  test::preview_command(item.at("command"), frame_input_path(comparison, side)));
        EXPECT_EQ(playback_dimensions(comparison, maximum), item.at("size").get<Size>());
    }

    for (const Json& item : test::rows(reference, "audio", 10)) {
        const auto comparison = test::preview_comparison(item.at("comparison"), test::Preview::playback);
        EXPECT_EQ(build_audio_command("C:\\tools\\ffplay.exe", comparison, item.at("frame")),
                  test::preview_command(item.at("command"), frame_input_path(comparison, FrameSide::source)));
    }

    for (const Json& item : test::rows(reference, "neighbours", 64)) {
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
