// Pictures the app decodes itself, fed to FFmpeg as a rawvideo input
// (grain_feed.h), and the pipe they go through.
#include "vml/grain_feed.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <fstream>
#include <future>
#include <iterator>
#include <string>
#include <tuple>
#include <vector>

#include "vml/ffmpeg_run.h"
#include "vml/ffmpeg_tools.h"
#include "vml/platform/pipe.h"
#include "vml/platform/system.h"

namespace vml {
namespace {

using Arguments = std::vector<std::string>;

// A video at the root of the drive (input_path of a relative name would look
// through every folder above the tests').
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

// `command` with the file input {as_stored, "-i", the video's path} in it
// replaced by `fed`: what a fed video's command is to be, all else the same.
Arguments with_fed_input(Arguments command, const VideoInfo& video, const Arguments& fed) {
    const Arguments file{as_stored, "-i", input_path(video.path)};
    const auto at = std::search(command.begin(), command.end(), file.begin(), file.end());
    EXPECT_NE(at, command.end());
    const auto index = at - command.begin();
    command.erase(at, at + static_cast<std::ptrdiff_t>(file.size()));
    command.insert(command.begin() + index, fed.begin(), fed.end());
    return command;
}

// The pictures are rawvideo of the video's size, layout and nominal rate,
// tagged as FFmpeg's decoding of the file tags its frames; untagged stays
// untagged, and ffprobe's name of RGB's matrix is the option's "rgb".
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
    VideoInfo raw = pq_video("c.266");
    raw.timed_raw = true;  // read at the rate given for it
    raw.fps = 50;
    EXPECT_EQ(feed_input_options(raw)->at(7), "50.0");
    // As FFmpeg's av_guess_frame_rate: the average where it is below 70 and
    // r_frame_rate above 210.
    VideoInfo rated = pq_video("g.mkv");
    for (const auto& [nominal, average, expected] :
         {std::tuple(240.0, 60.0, "60.0"), std::tuple(200.0, 24.0, "200.0"), std::tuple(1000.0, 0.0, "1000.0")}) {
        rated.nominal_fps = nominal;
        rated.average_fps = average;
        EXPECT_EQ(feed_input_options(rated)->at(7), expected) << nominal << " / " << average;
    }
}

// A layout the decoder would convert, a tag no decoder option names, or a
// size that changes on the way is not fed: the metric is refused instead,
// or, for pictures a GPU's decoder was to give, FFmpeg decodes the file (a
// GpuFeedFailed of a decoding that never started, so the GPU stays trusted).
TEST(GrainFeed, WhatRawvideoCannotCarryAsTheFileIsIsNotFed) {
    VideoInfo four_two_two = pq_video("d.mkv");
    four_two_two.pix_fmt = "yuv422p10le";
    EXPECT_EQ(feed_input_options(four_two_two), std::nullopt);
    EXPECT_TRUE(feed_refusal(four_two_two).has_value());
    // So too where the feeding itself refuses (Apple's decoder takes no VVC), which for the app's own decoder
    // would be final (FilmGrainRefusal).
    for (const VideoInfo& video : {four_two_two, pq_video("vvc.mkv")}) {
        try {
            const PictureFeed feed(video, "ffmpeg", "ffprobe", CancelToken(), {}, false, {},
                                   std::string(apple_decoder));
            ADD_FAILURE() << "a GPU feed of " << video.pix_fmt << " " << video.codec_name << " was made";
        } catch (const GpuFeedFailed& error) {
            EXPECT_FALSE(error.gpu_decoder());
        }
    }
    VideoInfo gamut = pq_video("e.mkv");
    gamut.color_primaries = "vgamut";
    EXPECT_EQ(feed_input_options(gamut), std::nullopt);
    VideoInfo scaled = pq_video("f.mkv");
    scaled.scaled_to = std::pair(1920, 1080);
    EXPECT_TRUE(feed_refusal(scaled).value_or("").starts_with("its size changes"));
    scaled.keeps_its_size = true;  // its bit depth changes, say
    EXPECT_TRUE(feed_refusal(scaled).value_or("").starts_with("its format, such as its bit depth"));
}

// A window's fed pictures are those FFmpeg's -ss and -t give a filter:
// from the window's start (0; the keyframe's pictures before it,
// stamped below 0, skipped) up to and including the first at or past its
// length, which ends it.
TEST(GrainFeed, AWindowFeedsThePicturesFfmpegsSeekAndDurationGive) {
    using Take = WindowCut::Take;
    const WindowCut cut(Rational{1, 1000}, 0.5);  // a 1 ms time base, a half-second window
    EXPECT_EQ(cut.take(-42), Take::skip);
    EXPECT_EQ(cut.take(-1), Take::skip);
    EXPECT_EQ(cut.take(0), Take::feed);
    EXPECT_EQ(cut.take(458), Take::feed);
    EXPECT_EQ(cut.take(499), Take::feed);
    EXPECT_EQ(cut.take(500), Take::feed_and_end);
    const WindowCut film(Rational{1001, 24000}, 1.0);  // 23.976 fps frame numbers
    EXPECT_EQ(film.take(23), Take::feed);               // 0.959 s
    EXPECT_EQ(film.take(24), Take::feed_and_end);       // 1.001 s
}

// A still's window (Frame Compare's, frame_extract.cpp): the pictures before
// its skip left out as trim=start leaves them out (9 decimals given, 6 read,
// the rest cut, then to the nearest tick), and the first one after it alone fed.
TEST(GrainFeed, AStillFeedsTheOnePictureFfmpegsTrimGives) {
    using Take = WindowCut::Take;
    const WindowCut still(Rational{1, 1000}, 0, 1.2345678);  // 1234567 us: tick 1234.567, rounded to 1235
    EXPECT_EQ(still.take(-1), Take::skip);
    EXPECT_EQ(still.take(1234), Take::skip);
    EXPECT_EQ(still.take(1235), Take::feed_and_end);
    const WindowCut cut_not_rounded(Rational{1, 1'000'000}, 0, 0.0000019);  // 1.9 us read as 1
    EXPECT_EQ(cut_not_rounded.take(0), Take::skip);
    EXPECT_EQ(cut_not_rounded.take(1), Take::feed_and_end);
    const WindowCut no_skip(Rational{1, 1000}, 0);
    EXPECT_EQ(no_skip.take(0), Take::feed_and_end);
}

// One decoding goes on to a later window only where the gap between the two
// seeks is whole ticks: Matroska's milliseconds and MP4's 1/90000 from the
// millisecond starts black-bar detection gives, not 1/12800's 12.8 ticks a
// millisecond. Starts read to the microsecond, as -ss reads them.
TEST(GrainFeed, ADecodingGoesOnToAWindowOnlyAWholeNumberOfTicksAway) {
    EXPECT_EQ(ticks_between_starts(Rational{1, 1000}, 0, 0.909), 909);
    EXPECT_EQ(ticks_between_starts(Rational{1, 1000}, 0.909, 1.818), 909);
    EXPECT_EQ(ticks_between_starts(Rational{1, 90000}, 0.5, 1.25), 67500);
    EXPECT_EQ(ticks_between_starts(Rational{1, 12800}, 0, 0.005), 64);  // 5 ms: 64 ticks
    EXPECT_EQ(ticks_between_starts(Rational{1, 12800}, 0, 0.001), std::nullopt);
    EXPECT_EQ(ticks_between_starts(Rational{1, 1000}, 0, 0.0000019), std::nullopt);  // 1 us
    EXPECT_EQ(ticks_between_starts(Rational{1, 1000}, 1.0, 0.5), -500);
}

// Each route's command has a fed video's input in its file's place, and no
// GPU decoding for it; the other video's input and everything after are as
// for the files.
TEST(GrainFeed, AFedVideoTakesItsFilesPlaceInEveryCommand) {
    const VideoInfo test = pq_video("test.mkv");
    const VideoInfo source = pq_video("source.mkv");
    const Arguments fed{"-f", "rawvideo", "-i", R"(\\.\pipe\fed)"};
    const HardwareDecoding source_on_gpu{"cuda", std::nullopt};

    InputOptions files;
    InputOptions test_fed;
    test_fed.distorted_fed = fed;
    EXPECT_EQ(build_ffmpeg_command("ffmpeg", test.path, source.path, "[0:v]null[a]", source_on_gpu, test_fed),
              with_fed_input(build_ffmpeg_command("ffmpeg", test.path, source.path, "[0:v]null[a]", source_on_gpu,
                                                  files),
                             test, fed));

    const std::pair<std::string, std::string> graphs{"[0:v]null[vmaf_dist]", "[0:v]null[vmaf_ref]"};
    const std::pair<Arguments, Arguments> outputs{{"<test pipe>"}, {"<source pipe>"}};
    InputOptions source_fed;
    source_fed.source_fed = fed;
    std::vector<Arguments> streams =
        build_stream_commands("ffmpeg", test.path, source.path, graphs, HardwareDecoding{}, outputs, files);
    streams[1] = with_fed_input(streams[1], source, fed);
    EXPECT_EQ(build_stream_commands("ffmpeg", test.path, source.path, graphs, HardwareDecoding{}, outputs, source_fed),
              streams);

    EXPECT_EQ(build_resample_command("ffmpeg", source.path, "[0:v]null", std::nullopt, {}, fed),
              with_fed_input(build_resample_command("ffmpeg", source.path, "[0:v]null", std::nullopt), source, fed));
}

// A write into a pipe whose reader closed its end ends the feeding without
// an error; one the system refused for want of memory is made again.
TEST(Pipes, AFailedWriteMeansTheReaderWentTryAgainOrAFailure) {
    using platform::PipeWriteError;
    EXPECT_EQ(platform::pipe_write_error(109), PipeWriteError::reader_gone);   // ERROR_BROKEN_PIPE
    EXPECT_EQ(platform::pipe_write_error(232), PipeWriteError::reader_gone);   // ERROR_NO_DATA
    EXPECT_EQ(platform::pipe_write_error(1450), PipeWriteError::try_again);    // ERROR_NO_SYSTEM_RESOURCES
    EXPECT_EQ(platform::pipe_write_error(1453), PipeWriteError::try_again);    // ERROR_WORKING_SET_QUOTA
    EXPECT_EQ(platform::pipe_write_error(1816), PipeWriteError::try_again);    // ERROR_NOT_ENOUGH_QUOTA
    EXPECT_EQ(platform::pipe_write_error(5), PipeWriteError::failed);          // ERROR_ACCESS_DENIED
}

// Everything written, in pieces bigger and smaller than the pipe, is read
// whole before the reader finds the end.
TEST(Pipes, WhatIsWrittenIsReadWholeThenItsEnd) {
    const std::string path = platform::OutboundPipe::unique_path("test");
    platform::OutboundPipe pipe(path, 1 << 20);
    std::vector<char> written(3 * 1024 * 1024 + 17);
    for (std::size_t i = 0; i < written.size(); ++i) {
        written[i] = static_cast<char>(i * 31 + 7);
    }
    std::future<std::vector<char>> read = std::async(std::launch::async, [&path] {
        std::ifstream reader(platform::path_from_text(path), std::ios::binary);
        return std::vector<char>(std::istreambuf_iterator<char>(reader), std::istreambuf_iterator<char>());
    });
    pipe.connect();
    EXPECT_TRUE(pipe.write(written.data(), 100));
    EXPECT_TRUE(pipe.write(written.data() + 100, written.size() - 100));
    EXPECT_TRUE(pipe.finish());
    EXPECT_EQ(read.get(), written);
}

// A reader that never came (touch: an FFmpeg that failed first) lets the
// writer's wait end, and its first write finds it gone.
TEST(Pipes, AReaderThatNeverReadIsGone) {
    const std::string path = platform::OutboundPipe::unique_path("test");
    platform::OutboundPipe pipe(path, 1 << 20);
    platform::OutboundPipe::touch(path);
    pipe.connect();
    const char picture[16] = {};
    EXPECT_FALSE(pipe.write(picture, sizeof(picture)));
}

// A writer that failed before it waited for its reader (the feeding process,
// its decoder refusing the video) leaves no reader waiting: it finds the
// pipe empty, whether it opened it before or after (a FIFO's reader would
// wait in open() for a writer that never came).
TEST(Pipes, AWriterThatNeverConnectedLeavesNoReaderWaiting) {
    const std::string path = platform::OutboundPipe::unique_path("test");
    std::future<std::vector<char>> read;
    {
        platform::OutboundPipe pipe(path, 1 << 20);
        read = std::async(std::launch::async, [&path] {
            std::ifstream reader(platform::path_from_text(path), std::ios::binary);
            return std::vector<char>(std::istreambuf_iterator<char>(reader), std::istreambuf_iterator<char>());
        });
    }
    EXPECT_TRUE(read.get().empty());
}

}  // namespace
}  // namespace vml
