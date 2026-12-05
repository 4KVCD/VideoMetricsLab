// Frame pairs saved as stills at times on the reference's clock (Video
// Compare's Frame pairs at times..., vml-cli stills): which frames, their
// names, the times typed, and the size each is made at.
#include "vml/still_pairs.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace vml {
namespace {

// A pair at 24 fps, the reference 120 frames long, the test video starting
// 48 frames later in its own file than the reference does in its (leads of
// 24 and 72: the reference's frame N is the test's N + 48).
FrameComparison led_pair() {
    FrameComparison comparison;
    comparison.source_info.path = "ref.mkv";
    comparison.source_info.width = 1920;
    comparison.source_info.height = 1080;
    comparison.distorted_info.path = "test.mkv";
    comparison.distorted_info.width = 1280;
    comparison.distorted_info.height = 720;
    comparison.fps = 24.0;
    comparison.frame_count = 120;
    comparison.source_lead = 24;
    comparison.distorted_lead = 72;
    return comparison;
}

// A still's file says its video, its own frame and time, the score that
// listed it and its side, without characters a file name cannot have.
TEST(StillPairs, StillsAreNamedAfterTheirOwnFrame) {
    EXPECT_EQ(still_file_name("enc.mkv", 72, 3.0, "PSNR 50.89", "reference"),
              "enc.mkv - frame 000072 - 0h00m03.000s - PSNR 50.89 - reference.png");
    EXPECT_EQ(still_file_name("a:b", 90061, 3725.5, "", "test"), "a_b - frame 090061 - 1h02m05.500s - test.png");
}

// A time on the reference's clock is the reference's frame there (Video
// Compare's numbering, its lead's frames included) and the test video's own
// by the leads, each with its own time; a time past the frames compared is
// none of the pair's.
TEST(StillPairs, ATimeIsTheReferencesFrameAndTheTestsByTheLeads) {
    const FrameComparison comparison = led_pair();
    const std::optional<StillPair> pair = still_pair_at(comparison, 2.0);
    ASSERT_TRUE(pair);
    EXPECT_EQ(pair->pair_frame, 48);
    EXPECT_EQ(pair->reference_frame, 48);
    EXPECT_EQ(pair->test_frame, 96);
    EXPECT_DOUBLE_EQ(pair->reference_seconds, 2.0);
    EXPECT_DOUBLE_EQ(pair->test_seconds, 4.0);
    EXPECT_EQ(still_pair_at(comparison, 0.0)->test_frame, 48);
    EXPECT_EQ(still_pair_at(comparison, 1.0 / 48)->reference_frame, 0);  // a half frame: to the even one
    EXPECT_EQ(still_pair_at(comparison, 3.0 / 48)->reference_frame, 2);
    EXPECT_TRUE(still_pair_at(comparison, 119.0 / 24));
    EXPECT_FALSE(still_pair_at(comparison, 5.0));  // frame 120: past the frames compared
    // A test video that starts later than the reference: before its first frame, no pair (a pair made of
    // its first frame would not be the same picture); from it on, its own frames.
    FrameComparison later = comparison;
    later.source_lead = 72;
    later.distorted_lead = 0;
    EXPECT_FALSE(still_pair_at(later, 1.0));
    EXPECT_EQ(still_pair_at(later, 4.0)->test_frame, 24);
}

// The times typed or read from a file: seconds, M:SS or H:MM:SS, each with
// decimals, separated by commas, semicolons or lines; the first entry that
// is no time is named.
TEST(StillPairs, TimesAreReadAsAPlayerWritesThem) {
    EXPECT_EQ(parse_time("75.5"), 75.5);
    EXPECT_EQ(parse_time(" 1:15.5 "), 75.5);
    EXPECT_EQ(parse_time("0:12:03"), 723.0);
    EXPECT_EQ(parse_time("1:04:10.250"), 3850.25);
    // As Video Compare's Timestamp box: only the seconds have decimals, and minutes and seconds after a
    // colon are below 60.
    for (const char* bad : {"", "a", "1::2", "-3", "1:2:3:4", "inf", "nan", "1:-2", "1:60", "1:60:00", "1.5:02"}) {
        EXPECT_FALSE(parse_time(bad)) << bad;
    }
    EXPECT_EQ(read_time("1:60").error, TimeError::seconds_too_large);
    EXPECT_EQ(read_time("1.5:02").error, TimeError::not_whole);
    EXPECT_EQ(parse_time_list("0:12:03, 1:04:10\n\n5;6\r\n"), (std::vector<double>{723.0, 3850.0, 5.0, 6.0}));
    EXPECT_EQ(split_time_list(" , \n"), std::vector<std::string>{});
    try {
        parse_time_list("1, 2:x, 3");
        FAIL() << "a bad entry was taken";
    } catch (const std::invalid_argument& error) {
        EXPECT_NE(std::string(error.what()).find("\"2:x\""), std::string::npos) << error.what();
    }
}

// At native resolution each video's still is its own picture, cropped as
// compared but not scaled to the other's; as compared, both share the
// compared size (here the test video's: the reference is scaled to it).
TEST(StillPairs, NativeStillsKeepEachVideosOwnSize) {
    FrameComparison comparison = led_pair();
    comparison.source_crop = CropBox{1920, 800, 0, 140};
    comparison.distorted_crop = CropBox{1280, 534, 0, 93};
    EXPECT_FALSE(still_output_size(comparison, FrameSide::source, StillSize::compared));
    EXPECT_EQ(still_output_size(comparison, FrameSide::source, StillSize::native), (Size{1920, 800}));
    EXPECT_EQ(still_output_size(comparison, FrameSide::distorted, StillSize::native), (Size{1280, 534}));
    const auto command = [&comparison](FrameSide side, StillSize size) {
        std::string joined;
        for (const std::string& part : build_frame_command("ffmpeg", comparison, side, 10, {}, 0.0,
                                                           PngEncoding::stored, size)) {
            joined += part + " ";
        }
        return joined;
    };
    // The reference is scaled to the test video's size to be compared (the default direction), and left
    // at its own for native.
    EXPECT_NE(command(FrameSide::source, StillSize::compared).find("scale=1280:534"), std::string::npos)
        << command(FrameSide::source, StillSize::compared);
    EXPECT_EQ(command(FrameSide::source, StillSize::native).find("scale="), std::string::npos)
        << command(FrameSide::source, StillSize::native);
}

// A time is refused for why it is no pair: before the test video's first
// frame (one that starts later: the reference's frame there has no picture
// of the test's to pair with), past the frames compared, or a time too large
// for a frame number (it must not wrap round to a frame below 0). A time in
// the last half frame is the last frame, as the Timestamp box takes it.
TEST(StillPairs, ATimeWithNoPairIsRefusedForWhy) {
    FrameComparison later = led_pair();
    later.source_lead = 72;  // the test video's first frame is the reference's 72nd: 3 s
    later.distorted_lead = 0;
    later.frame_count = 120;
    EXPECT_DOUBLE_EQ(test_start_seconds(later), 3.0);
    EXPECT_EQ(pair_time_problem(later, 1.0), PairTimeProblem::before_test);
    EXPECT_FALSE(still_pair_at(later, 1.0));
    EXPECT_EQ(pair_time_problem(later, 3.0), PairTimeProblem::none);
    EXPECT_EQ(still_pair_at(later, 3.0)->test_frame, 0);
    EXPECT_EQ(pair_time_problem(later, 5.0), PairTimeProblem::past_end);
    for (const double huge : {1e300, 9.2e18, 1e17}) {
        EXPECT_EQ(pair_time_problem(later, huge), PairTimeProblem::past_end) << huge;
    }
    EXPECT_EQ(still_pair_at(later, 119.6 / 24)->reference_frame, 119);  // the last half frame: the last
    EXPECT_DOUBLE_EQ(test_start_seconds(led_pair()), 0.0);  // a test that starts first: none before it
}

// A pair's two files keep one number where either name is taken, so that
// they stay side by side; a list of times saved by Notepad as "UTF-8 with
// BOM" reads as one without.
TEST(StillPairs, APairsFilesShareOneNumberAndABomIsNoTime) {
    const std::filesystem::path folder =
        std::filesystem::temp_directory_path() / ("vml-still-pairs-" + std::to_string(std::rand()));
    std::filesystem::create_directories(folder);
    const std::vector<std::filesystem::path> wanted{folder / "a - reference.png", folder / "b - test.png"};
    EXPECT_EQ(unused_paths(wanted), wanted);
    std::ofstream(folder / "b - test.png").put('x');
    EXPECT_EQ(unused_paths(wanted),
              (std::vector<std::filesystem::path>{folder / "a - reference (2).png", folder / "b - test (2).png"}));
    std::ofstream(folder / "a - reference (2).png").put('x');
    EXPECT_EQ(unused_paths(wanted)[1], folder / "b - test (3).png");
    std::filesystem::remove_all(folder);
    EXPECT_EQ(parse_time_list("\xEF\xBB\xBF" "1:00\n2"), (std::vector<double>{60.0, 2.0}));
    // A file's BOM is dropped where its text follows other times (stills --at with --at-file, the window's box);
    // UTF-16 is not read.
    const std::optional<std::string> file = times_file_text("\xEF\xBB\xBF" "1.5\n");
    ASSERT_TRUE(file);
    EXPECT_EQ(parse_time_list("1\n" + *file), (std::vector<double>{1.0, 1.5}));
    EXPECT_EQ(times_file_text("2,3"), "2,3");
    EXPECT_EQ(times_file_text(std::string_view("\xFF\xFE" "1\0", 4)), std::nullopt);
    EXPECT_EQ(times_file_text("\xFE\xFF"), std::nullopt);
}

}  // namespace
}  // namespace vml
