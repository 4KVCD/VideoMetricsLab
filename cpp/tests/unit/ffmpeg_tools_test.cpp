#include "vml/ffmpeg_tools.h"

#include <gtest/gtest.h>

#include <filesystem>
#include <string>
#include <vector>

#include "reference.h"
#include "test_scopes.h"
#include "vml/ffmpeg_log.h"
#include "vml/platform/pipe.h"
#include "vml/platform/system.h"
#include "vml/results.h"

namespace vml {
namespace {

// FFmpeg's version is read from what its builds print as the Python app
// reads it, development builds giving none.
TEST(FfmpegTools, ReadsTheVersionAsThePythonAppDoes) {
    const nlohmann::json reference = test::load_reference("versions.json");
    ASSERT_FALSE(reference["cases"].empty());
    for (const nlohmann::json& item : reference["cases"]) {
        const std::string output = item["output"].get<std::string>();
        const std::optional<std::vector<int>> version = parse_version(output);
        EXPECT_EQ(version.has_value(), !item["version"].is_null()) << output;
        if (version) {
            EXPECT_EQ(*version, item["version"].get<std::vector<int>>()) << output;
        }
        EXPECT_EQ(format_version(version), item["text"].get<std::string>()) << output;
    }
}

// The build is the word after "version", as each builder prints it: what
// tells two builds of one version (9.1) apart in the results.
TEST(FfmpegTools, ReadsTheBuildAsFfmpegPrintsIt) {
    EXPECT_EQ(parse_build("ffmpeg version 9.1-full_build-www.gyan.dev Copyright (c) 2000-2026 the FFmpeg developers"),
              "9.1-full_build-www.gyan.dev");
    EXPECT_EQ(parse_build("ffmpeg version n9.1-6-gb2efecda3d-20261128 Copyright (c) 2000-2026 the FFmpeg developers"),
              "n9.1-6-gb2efecda3d-20261128");
    EXPECT_EQ(parse_build("ffprobe version N-129501-g48f73e9288-20261204 Copyright"), "N-129501-g48f73e9288-20261204");
    EXPECT_EQ(parse_build("something else entirely"), "");
    EXPECT_EQ(made_text(current_ffmpeg_provenance("vmaf", "9.1", {}, "9.1-full_build-www.gyan.dev")),
              "ffmpeg/libvmaf ffmpeg 9.1 (9.1-full_build-www.gyan.dev)");
    EXPECT_EQ(made_text(current_ffmpeg_provenance("xpsnr", "9.1")), "ffmpeg/xpsnr ffmpeg 9.1");
}

// An FFmpeg older than 9 cannot be used; one with no version number can.
TEST(FfmpegTools, AnFfmpegOlderThan9IsAProblem) {
    ToolsStatus status;
    status.ffmpeg.name = "ffmpeg";
    status.ffmpeg.runnable = true;
    status.ffmpeg.version = std::vector<int>{8, 1};
    status.ffprobe.name = "ffprobe";
    status.ffprobe.runnable = true;
    ASSERT_EQ(status.problems().size(), 1u);
    EXPECT_EQ(status.problems().front(), "FFmpeg 8.1 is too old -- version 9 or newer is required.");
    status.ffmpeg.version = std::vector<int>{9, 0, 1};
    EXPECT_TRUE(status.ok());
    status.ffmpeg.version.reset();
    EXPECT_TRUE(status.ok());
}

// FFmpeg's zscale filter, which HDR video converted to SDR needs: found in a
// -filters listing by its name, not in another filter's description; its
// absence named instead of FFmpeg's filter error.
TEST(FfmpegTools, AnFfmpegWithoutZscaleIsNamedForWhatItCannotDo) {
    const std::string listing =
        "Filters:\n"
        "  T.. = Timeline support\n"
        "  .S. = Slice threading\n"
        "  A = Audio input/output\n"
        "  | = Source or sink filter\n"
        "  ------\n"
        " .S tonemap           V->V       Conversion to/from different dynamic ranges.\n"
        " .S zscale            V->V       Apply resizing, colorspace and bit depth conversion.\n";
    EXPECT_TRUE(lists_filter(listing, "zscale"));
    EXPECT_TRUE(lists_filter(listing, "tonemap"));
    EXPECT_FALSE(lists_filter(listing, "libplacebo"));
    EXPECT_FALSE(lists_filter(" .. scale  V->V  Scale like zscale does.\n", "zscale"));
    EXPECT_FALSE(lists_filter("", "zscale"));
    // Windows' line ends, and blank lines at the end.
    EXPECT_TRUE(lists_filter(" .S zscale  V->V  Apply.\r\n\r\n\n", "zscale"));

    const std::string refused = "[AVFilterGraph @ 0x7909408000] No such filter: 'zscale'\nError : Filter not found";
    EXPECT_EQ(explain_ffmpeg_error(refused), missing_zscale_text());
    EXPECT_EQ(explain_ffmpeg_error("Invalid data found when processing input"),
              "Invalid data found when processing input");
#ifdef __APPLE__
    EXPECT_NE(missing_zscale_text().find("brew install ffmpeg-full"), std::string::npos);
#else
    EXPECT_EQ(missing_zscale_text(), "FFmpeg has no zscale filter: HDR video cannot be converted to SDR");
#endif
}

#ifdef __APPLE__
// Homebrew's ffmpeg-full (with zscale, not linked into its bin folder) comes
// before the PATH on a Mac, this system's Homebrew's only (an Intel one's
// left by a migration never comes before an Apple silicon PATH's), unless
// the folders are named for a test.
TEST(FfmpegTools, AMacLooksForHomebrewsFfmpegFullFirst) {
    const std::vector<std::filesystem::path> preferred = mac_preferred_ffmpeg_folders();
    if (platform::environment_variable(ffmpeg_folders_variable)) {
        GTEST_SKIP() << "VML_FFMPEG_FOLDERS is set where the test runs";
    }
#if defined(__aarch64__) || defined(__arm64__)
    EXPECT_EQ(preferred, (std::vector<std::filesystem::path>{"/opt/homebrew/opt/ffmpeg-full/bin"}));
#else
    EXPECT_EQ(preferred, (std::vector<std::filesystem::path>{"/usr/local/opt/ffmpeg-full/bin"}));
#endif
    const test::ScopedVariable named(std::string(ffmpeg_folders_variable), "/nowhere");
    EXPECT_TRUE(mac_preferred_ffmpeg_folders().empty());
}
#endif

// FFmpeg's warning, as a video's note gives it: each context keeps its name,
// which says which part of FFmpeg spoke, and loses the address that made two
// runs of one build differ.
TEST(FfmpegLog, AnFfmpegLineLosesItsContextsAddress) {
    EXPECT_EQ(without_log_addresses("[data @ 00000272b96cd040] Application provided invalid, non monotonically "
                                    "increasing dts to muxer in stream 0: 167 >= 167"),
              "[data] Application provided invalid, non monotonically increasing dts to muxer in stream 0: 167 >= 167");
    EXPECT_EQ(without_log_addresses("[vost#0:0/rawvideo @ 0x6000] [enc:rawvideo @ 0x7000] Late"),
              "[vost#0:0/rawvideo] [enc:rawvideo] Late");
    EXPECT_EQ(without_log_addresses("[error] no context"), "[error] no context");
    EXPECT_EQ(without_log_addresses("[h264 @ 0000a] [error] x"), "[h264] [error] x");
    EXPECT_EQ(without_log_addresses("[data @ 00000272b96cd040]"), "[data]");
    // A bracket later in the line is the text's, whatever it holds; so is one whose "address" is none.
    EXPECT_EQ(without_log_addresses("[a @ 1]text [b] more"), "[a @ 1]text [b] more");
    EXPECT_EQ(without_log_addresses("[notctx]x [c @ d] real text"), "[notctx]x [c @ d] real text");
    EXPECT_EQ(without_log_addresses("[c @ notanaddress] text"), "[c @ notanaddress] text");
    EXPECT_EQ(without_log_addresses("Invalid timestamps stream=0"), "Invalid timestamps stream=0");
}

// ffprobe's error for a cut-short MP4, and FFmpeg's about the app's pipe,
// as a video's error gives them: two runs differed in the context's address
// and the pipe's process number and random part.
TEST(FfmpegLog, FfmpegsOutputLosesWhatDiffersFromRunToRun) {
    EXPECT_EQ(repeatable_ffmpeg_text("[mov,mp4,m4a,3gp,3g2,mj2 @ 000002a9809026c0] moov atom not found\n"
                                     "[in#0 @ 000002a980902a00] Error opening input: Invalid data found\n"
                                     "Y:\\clip.mp4: Invalid data found when processing input"),
              "[mov,mp4,m4a,3gp,3g2,mj2] moov atom not found\n[in#0] Error opening input: Invalid data found\n"
              "Y:\\clip.mp4: Invalid data found when processing input");
    EXPECT_EQ(repeatable_ffmpeg_text(R"([out#0 @ 0x1] Error opening output \\.\pipe\vml-vmaf-4242-0a1b2c3d4e5f-ref)"),
              R"([out#0] Error opening output \\.\pipe\vml-vmaf-ref)");
    EXPECT_EQ(platform::without_pipe_ids("Writing into /tmp/vml-feed-77-ffffffffffff-feed failed"),
              "Writing into /tmp/vml-feed-feed failed");
    // Not one of the app's: kept as it is.
    EXPECT_EQ(platform::without_pipe_ids("vml-feed-12-notrandom-x vml-vmaf-"), "vml-feed-12-notrandom-x vml-vmaf-");
    EXPECT_EQ(repeatable_ffmpeg_text(""), "");
    // FFmpeg's last progress line goes (its figures are the run's); the lines' ends stay as they were.
    EXPECT_EQ(
        repeatable_ffmpeg_text("[vist#0:0/h264 @ 0x1] [dec:h264 @ 0x2] Decoding error\n"
                               "frame=   25 fps=0.0 q=-0.0 size=N/A time=00:00:01.00 speed=88.3x elapsed=0:00:00.01\n"
                               "Conversion failed!\n\n"),
        "[vist#0:0/h264] [dec:h264] Decoding error\nConversion failed!\n\n");
}

}  // namespace
}  // namespace vml
