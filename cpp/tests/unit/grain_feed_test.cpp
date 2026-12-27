#include "vml/grain_feed.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <fstream>
#include <future>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "vml/ffmpeg_run.h"
#include "vml/ffmpeg_tools.h"
#include "vml/platform/pipe.h"
#include "vml/platform/system.h"

namespace vml {
namespace {

using Arguments = std::vector<std::string>;

VideoInfo pq_video(const char* name) {
    VideoInfo info;
    info.path = std::filesystem::path("/") / name;
    info.width = 3840;
    info.height = 2160;
    info.fps = 23.976023976023978;
    info.nominal_fps = 24000.0 / 1001.0;
    info.codec_name = "vvc";
    info.pix_fmt = "yuv420p10le";
    info.color_range = "tv";
    info.color_primaries = "bt2020";
    info.color_transfer = "smpte2084";
    info.color_space = "bt2020nc";
    info.chroma_location = "topleft";
    return info;
}

Arguments with_fed_input(Arguments command, const VideoInfo& video, const Arguments& fed) {
    const Arguments file{as_stored, "-i", input_path(video.path)};
    const auto at = std::search(command.begin(), command.end(), file.begin(), file.end());
    if (at == command.end()) {
        throw std::runtime_error("File input missing from baseline command: " + file.back());
    }
    const auto input = command.erase(at, at + static_cast<std::ptrdiff_t>(file.size()));
    command.insert(input, fed.begin(), fed.end());
    return command;
}

TEST(GrainFeed, FedPicturesAreRawvideoTaggedAsTheFilesFramesAre) {
    EXPECT_EQ(feed_input_options(pq_video("a.mkv")),
              (Arguments{"-f", "rawvideo", "-video_size", "3840x2160", "-pixel_format", "yuv420p10le", "-framerate",
                         "23.976023976023978", "-color_range", "tv", "-color_primaries", "bt2020", "-color_trc",
                         "smpte2084", "-colorspace", "bt2020nc", "-chroma_sample_location", "topleft"}));
    VideoInfo untagged = pq_video("b.mkv");
    untagged.pix_fmt = "yuv420p";
    untagged.nominal_fps = 25;  // r_frame_rate: FFmpeg's rate for the file
    untagged.color_range = "unknown";
    untagged.color_primaries.clear();
    untagged.color_transfer = "unspecified";
    untagged.color_space = "gbr";
    untagged.chroma_location = "unspecified";
    EXPECT_EQ(feed_input_options(untagged), (Arguments{"-f", "rawvideo", "-video_size", "3840x2160", "-pixel_format",
                                                       "yuv420p", "-framerate", "25.0", "-colorspace", "rgb"}));
}

TEST(GrainFeed, UsesTheNominalRateExceptForTimedRawOrAHighClockRate) {
    VideoInfo video = pq_video("clip.mkv");
    video.fps = 50;
    struct Rate {
        int nominal, average;
        bool timed_raw;
        const char* expected;
    };
    const Rate cases[]{
        {24, 24, true, "50.0"}, {0, 60, false, "50.0"}, {240, 60, false, "60.0"}, {200, 24, false, "200.0"},
        {210, 60, false, "210.0"}, {240, 70, false, "240.0"}, {1000, 0, false, "1000.0"},
    };
    for (const auto& rate : cases) {
        video.nominal_fps = rate.nominal;
        video.average_fps = rate.average;
        video.timed_raw = rate.timed_raw;
        SCOPED_TRACE(::testing::Message() << rate.nominal << " / " << rate.average);
        const auto options = feed_input_options(video);
        ASSERT_TRUE(options);
        EXPECT_EQ(options->at(6), "-framerate");
        EXPECT_EQ(options->at(7), rate.expected);
    }
}

TEST(GrainFeed, RefusesUnrepresentablePicturesWithoutBlamingTheGpu) {
    VideoInfo twelve_bits = pq_video("d.mkv");
    twelve_bits.pix_fmt = "yuv422p12le";
    EXPECT_EQ(feed_input_options(twelve_bits), std::nullopt);
    EXPECT_TRUE(feed_refusal(twelve_bits).has_value());
    EXPECT_TRUE(feed_format_refusal(twelve_bits));
    const CancelToken cancel;
    for (const VideoInfo& video : {twelve_bits, pq_video("vvc.mkv")}) {
        try {
            const PictureFeed feed(video, "ffmpeg", "ffprobe", cancel, {}, false, {},
                                   std::string(apple_decoder));
            ADD_FAILURE() << "a GPU feed of " << video.pix_fmt << " " << video.codec_name << " was made";
        } catch (const GpuFeedFailed& error) {
            EXPECT_FALSE(error.gpu_decoder());
        }
    }
    VideoInfo gamut = pq_video("e.mkv");
    gamut.color_primaries = "vgamut";
    EXPECT_EQ(feed_input_options(gamut), std::nullopt);
    EXPECT_TRUE(feed_format_refusal(gamut));
}

TEST(GrainFeed, AFormatChangeAllowsVvcFallbackButRefusesAv2) {
    const CancelToken cancel;
    VideoInfo vvc = pq_video("test.mkv");
    vvc.scaled_to = std::pair(3840, 2160);
    vvc.keeps_its_size = true;  // its bit depth changes, say
    EXPECT_TRUE(feed_refusal(vvc).value_or("").starts_with("its format, such as its bit depth"));
    EXPECT_EQ(PairFeeds(nullptr, &vvc, "", "", cancel, false, {}).distorted(), nullptr);

    VideoInfo source = pq_video("source.webm");
    source.codec_name = "av2";
    source.scaled_to = std::pair(1920, 1080);
    try {
        PairFeeds(&source, &vvc, "", "", cancel, false, {});
        FAIL() << "FFmpeg cannot take over the AV2 source";
    } catch (const FilmGrainRefusal& refusal) {
        EXPECT_TRUE(std::string_view(refusal.what()).starts_with("its size changes")) << refusal.what();
        EXPECT_FALSE(refusal.decode_failed());
        EXPECT_NE(unfed_failure(source, refusal).value_or("").find(refusal.what()), std::string::npos);
    }
}

TEST(GrainFeed, AWindowFeedsThePicturesFfmpegsSeekAndDurationGive) {
    using Take = WindowCut::Take;
    const WindowCut cut(Rational{1, 1000}, 0.5);  // a 1 ms time base, a half-second window
    EXPECT_EQ(cut.take(-1), Take::skip);
    EXPECT_EQ(cut.take(0), Take::feed);
    EXPECT_EQ(cut.take(499), Take::feed);
    EXPECT_EQ(cut.take(500), Take::feed_and_end);
    const WindowCut film(Rational{1001, 24000}, 1.0);  // 23.976 fps frame numbers
    EXPECT_EQ(film.take(23), Take::feed);               // 0.959 s
    EXPECT_EQ(film.take(24), Take::feed_and_end);       // 1.001 s

    // trim reads whole microseconds, then rounds to the nearest tick.
    const WindowCut still(Rational{1, 1000}, 0, 1.2345678);  // 1234567 us: tick 1234.567, rounded to 1235
    EXPECT_EQ(still.take(1234), Take::skip);
    EXPECT_EQ(still.take(1235), Take::feed_and_end);
    const WindowCut cut_not_rounded(Rational{1, 1'000'000}, 0, 0.0000019);  // 1.9 us read as 1
    EXPECT_EQ(cut_not_rounded.take(0), Take::skip);
    EXPECT_EQ(cut_not_rounded.take(1), Take::feed_and_end);
    EXPECT_EQ(WindowCut(Rational{1, 1000}, 0).take(0), Take::feed_and_end);
}

TEST(GrainFeed, ADecodingGoesOnToAWindowOnlyAWholeNumberOfTicksAway) {
    EXPECT_EQ(ticks_between_starts(Rational{1, 1000}, 0.909, 1.818), 909);
    EXPECT_EQ(ticks_between_starts(Rational{1, 90000}, 0.5, 1.25), 67500);
    EXPECT_EQ(ticks_between_starts(Rational{1, 12800}, 0, 0.005), 64);  // 5 ms: 64 ticks
    EXPECT_EQ(ticks_between_starts(Rational{1, 12800}, 0, 0.001), std::nullopt);
    EXPECT_EQ(ticks_between_starts(Rational{1, 1000}, 0, 0.0000019), std::nullopt);  // 1 us
    EXPECT_EQ(ticks_between_starts(Rational{1, 1000}, 1.0, 0.5), -500);
}

TEST(GrainFeed, AFedVideoTakesItsFilesPlaceInEveryCommand) {
    const VideoInfo test = pq_video("test.mkv");
    const VideoInfo source = pq_video("source.mkv");
    const Arguments fed{"-f", "rawvideo", "-i", R"(\\.\pipe\fed)"};
    const HardwareDecoding source_on_gpu{"cuda", std::nullopt};

    const auto combined = [&](const InputOptions& inputs) {
        return build_ffmpeg_command("ffmpeg", test.path, source.path, "[0:v]null[a]", source_on_gpu, inputs);
    };
    InputOptions test_fed;
    test_fed.distorted_fed = fed;
    EXPECT_EQ(combined(test_fed), with_fed_input(combined({}), test, fed));

    const std::pair<std::string, std::string> graphs{"[0:v]null[vmaf_dist]", "[0:v]null[vmaf_ref]"};
    const std::pair<Arguments, Arguments> outputs{{"<test pipe>"}, {"<source pipe>"}};
    InputOptions source_fed;
    source_fed.source_fed = fed;
    const auto separate = [&](const InputOptions& inputs) {
        return build_stream_commands("ffmpeg", test.path, source.path, graphs, {}, outputs, inputs);
    };
    auto streams = separate({});
    ASSERT_EQ(streams.size(), 2u);
    streams[1] = with_fed_input(streams[1], source, fed);
    EXPECT_EQ(separate(source_fed), streams);

    EXPECT_EQ(build_resample_command("ffmpeg", source.path, "[0:v]null", std::nullopt, {}, fed),
              with_fed_input(build_resample_command("ffmpeg", source.path, "[0:v]null", std::nullopt), source, fed));
}

TEST(Pipes, AFailedWriteMeansTheReaderWentTryAgainOrAFailure) {
    using platform::PipeWriteError;
    EXPECT_EQ(platform::pipe_write_error(109), PipeWriteError::reader_gone);   // ERROR_BROKEN_PIPE
    EXPECT_EQ(platform::pipe_write_error(232), PipeWriteError::reader_gone);   // ERROR_NO_DATA
    EXPECT_EQ(platform::pipe_write_error(1450), PipeWriteError::try_again);    // ERROR_NO_SYSTEM_RESOURCES
    EXPECT_EQ(platform::pipe_write_error(1453), PipeWriteError::try_again);    // ERROR_WORKING_SET_QUOTA
    EXPECT_EQ(platform::pipe_write_error(1816), PipeWriteError::try_again);    // ERROR_NOT_ENOUGH_QUOTA
    EXPECT_EQ(platform::pipe_write_error(5), PipeWriteError::failed);          // ERROR_ACCESS_DENIED
}

std::future<std::vector<char>> read_pipe(std::string path) {
    return std::async(std::launch::async, [path] {
        std::ifstream reader(platform::path_from_text(path), std::ios::binary);
        return std::vector<char>(std::istreambuf_iterator<char>(reader), std::istreambuf_iterator<char>());
    });
}

TEST(Pipes, WhatIsWrittenIsReadWholeThenItsEnd) {
    const std::string path = platform::OutboundPipe::unique_path("test");
    platform::OutboundPipe pipe(path, 1 << 20);
    std::vector<char> written(3 * 1024 * 1024 + 17);
    for (std::size_t i = 0; i < written.size(); ++i) {
        written[i] = static_cast<char>(i * 31 + 7);
    }
    auto read = read_pipe(path);
    pipe.connect();
    EXPECT_TRUE(pipe.write(written.data(), 100));
    EXPECT_TRUE(pipe.write(written.data() + 100, written.size() - 100));
    EXPECT_TRUE(pipe.finish());
    EXPECT_EQ(read.get(), written);
}

TEST(Pipes, AReaderThatNeverReadIsGone) {
    const std::string path = platform::OutboundPipe::unique_path("test");
    platform::OutboundPipe pipe(path, 1 << 20);
    platform::OutboundPipe::touch(path);
    pipe.connect();
    const char picture[16] = {};
    EXPECT_FALSE(pipe.write(picture, sizeof(picture)));
}

// A FIFO reader must see EOF even if its writer failed before connecting.
TEST(Pipes, AWriterThatNeverConnectedLeavesNoReaderWaiting) {
    const std::string path = platform::OutboundPipe::unique_path("test");
    std::future<std::vector<char>> read;
    {
        platform::OutboundPipe pipe(path, 1 << 20);
        read = read_pipe(path);
    }
    EXPECT_TRUE(read.get().empty());
}

}  // namespace
}  // namespace vml
