// Two runs' difference (vml/difference.h): paired by frame, or CVVDP's by
// second, summarized, and written as CSV beside export_csv's files.
#include "vml/difference.h"

#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <iterator>
#include <limits>
#include <optional>
#include <ostream>
#include <set>
#include <string>
#include <vector>

#include "test_scopes.h"
#include "vml/build_info.h"
#include "vml/export_csv.h"
#include "vml/platform/system.h"
#include "vml/stored_file.h"
#include "vml/temp_files.h"

namespace vml {
namespace {

const std::string columns = "frame,time_s,vmaf,vmaf_neg,psnr,ssim,xpsnr,vmaf_v1,ssimulacra2,butteraugli";
const std::string with_cvvdp = columns + ",cvvdp_second_jod,cvvdp_video_jod\r\n";

// A CVVDP score without a timeline belongs on row 0 in the whole-video column.
TEST(ExportCsv, ACvvdpScoreWithoutSecondsIsWritten) {
    const test::Folder folder;
    ComparisonResult result;
    result.metric_results.add(SequenceMetricResult{"cvvdp", 8.5, {}, {}, {}, {}});
    const std::filesystem::path out = folder / "run.csv";
    export_csv(result, out);
    EXPECT_EQ(read_stored_text(out).text, with_cvvdp + "0,0.000000,,,,,,,,,,8.5\r\n");
}

// Per-frame scores as JSON: its head (frames-1), the CSV's table, its header
// as "columns" and each row a list on a line of its own, a blank cell null,
// an endless PSNR "inf" as the results write it (Python's Infinity is not
// JSON, and strict readers refuse it).
TEST(ExportCsv, JsonHoldsTheCsvsTable) {
    ComparisonResult result;
    result.source = "r.mkv";
    result.distorted = "t.mkv";
    result.fps = 24.0;
    const FrameMetricResult vmaf{"vmaf", {0, 1}, {0.0, 1 / 24.0}, {95.5F, 80.25F}, {}};
    result.metric_results.add(vmaf);
    result.metric_results.add(FrameMetricResult{"psnr", {0}, {0.0}, {std::numeric_limits<float>::infinity()}, {}});
    EXPECT_EQ(per_frame_texts(result, true, false).csv,
              columns + "\r\n0,0.000000,95.5,,inf,,,,,\r\n1,0.041667,80.25,,,,,,,\r\n");
    EXPECT_EQ(per_frame_json(result),
              std::string("{\n  \"app\": \"VideoMetricsLab\",\n  \"version\": \"") + VML_VERSION +
                  "\",\n  \"commit\": \"" + build_commit() +
                  "\",\n"
              "  \"format\": \"frames-1\",\n"
              "  \"reference\": \"r.mkv\",\n"
              "  \"test\": \"t.mkv\",\n"
              "  \"fps\": 24.0,\n"
              "  \"columns\": [\n"
              "    \"frame\",\n    \"time_s\",\n    \"vmaf\",\n    \"vmaf_neg\",\n    \"psnr\",\n"
              "    \"ssim\",\n    \"xpsnr\",\n    \"vmaf_v1\",\n    \"ssimulacra2\",\n    \"butteraugli\"\n"
              "  ],\n"
              "  \"rows\": [\n"
              "    [0, 0.0, 95.5, null, \"inf\", null, null, null, null, null],\n"
              "    [1, 0.041667, 80.25, null, null, null, null, null, null, null]\n"
              "  ]\n"
              "}\n");
    EXPECT_TRUE(per_frame_json(ComparisonResult{}).ends_with("\"rows\": []\n}\n"));

    result.model_choice = "__builtin:vmaf_v1_3d0h";
    const auto legacy = per_frame_texts(result, true, true);
    EXPECT_EQ(legacy.csv, columns + "\r\n0,0.000000,,,inf,,,95.5,,\r\n1,0.041667,,,,,,80.25,,\r\n");
    EXPECT_EQ(legacy.json, per_frame_json(result));
    result.model_choice.reset();

    // HDR VMAF's column is in the exports that have its scores only, after VMAF v1's.
    result.metric_results.add(FrameMetricResult{"vmaf_hdr", {0, 1}, vmaf.time, {92, 74}, {}});
    EXPECT_EQ(per_frame_texts(result, true, false).csv,
              "frame,time_s,vmaf,vmaf_neg,psnr,ssim,xpsnr,vmaf_v1,vmaf_hdr,ssimulacra2,butteraugli\r\n"
              "0,0.000000,95.5,,inf,,,,92.0,,\r\n1,0.041667,80.25,,,,,,74.0,,\r\n");
}

TEST(ExportCsv, DuplicateFramesKeepFirstKnownTimeAndLastScore) {
    ComparisonResult result;
    result.metric_results.add(FrameMetricResult{"vmaf", {3, 1, 3}, {0.3, NAN, 0.4}, {90, 80, 70}, {}});
    result.metric_results.add(FrameMetricResult{"psnr", {1, 2, 3}, {0.1, 0.2, 0.5}, {41, 42, 43}, {}});
    EXPECT_EQ(per_frame_texts(result, true, false).csv,
              columns + "\r\n1,0.100000,80.0,,41.0,,,,,\r\n2,0.200000,,,42.0,,,,,\r\n"
                        "3,0.300000,70.0,,43.0,,,,,\r\n");
}

// Two labels that name one file on this system, still to be written, get two
// files; and a write that fails leaves the file that was there, and no other.
TEST(ExportCsv, FilesAreKeptApartAndReplacedWhole) {
    const test::Folder folder;
    std::set<std::filesystem::path> reserved;
    const std::filesystem::path first = unique_output_path(folder / "", "Clip", ".csv", reserved);
    const std::filesystem::path second = unique_output_path(folder / "", "clip", ".csv", reserved);
    EXPECT_NE(platform::name_as_compared(platform::path_text(first.filename())),
              platform::name_as_compared(platform::path_text(second.filename())));

    write_file_whole(first, [](std::ostream& file) { file << "kept"; });
    ASSERT_EQ(read_stored_text(first).text, "kept");
    bool wrote_partial = false;
    const auto interrupted = [&](std::ostream& file) {
        file << "partial replacement";
        wrote_partial = file.good();
        file.setstate(std::ios::failbit);
    };
    EXPECT_THROW(write_file_whole(first, interrupted), std::runtime_error);
    EXPECT_TRUE(wrote_partial);  // An unrelated open failure would also leave the old file intact.
    EXPECT_EQ(read_stored_text(first).text, "kept");
    EXPECT_EQ(std::distance(std::filesystem::directory_iterator(first.parent_path()),
                            std::filesystem::directory_iterator()),
              1);
}

constexpr float inf = std::numeric_limits<float>::infinity();
constexpr float nan = std::numeric_limits<float>::quiet_NaN();

// NaN compares unequal to itself: "nan" stands for it here.
std::vector<std::string> spelled(const std::vector<double>& values) {
    std::vector<std::string> out;
    for (const double value : values) {
        out.push_back(std::isnan(value) ? "nan" : std::to_string(value));
    }
    return out;
}

TEST(Difference, PairsFramesByNumber) {
    // Frame 0 has no pair, 2 is XPSNR's infinity in both (no difference),
    // 4 has no score in the second, 5 is infinite in the first alone.
    const std::vector<int> first_frames{0, 1, 2, 4, 5};
    const std::vector<float> first_values{90, 80, inf, 70, inf};
    const std::vector<int> second_frames{1, 2, 3, 4, 5};
    const std::vector<float> second_values{75, inf, 50, nan, 40};
    EXPECT_EQ(spelled(frame_difference(first_frames, first_values, second_frames, second_values)),
              spelled({NAN, 5.0, 0.0, NAN, NAN}));
}

TEST(Difference, PairsSecondsByTheSecondTheyStartIn) {
    // An encode at another frame rate starts its seconds a little later.
    const std::vector<double> first_starts{0.0, 1.0, 2.0};
    const std::vector<float> first_values{8.0f, 9.0f, 7.0f};
    const std::vector<double> second_starts{1.001, 2.002};
    const std::vector<float> second_values{8.5f, 6.0f};
    EXPECT_EQ(spelled(second_difference(first_starts, first_values, second_starts, second_values)),
              spelled({NAN, 0.5, 1.0}));
}

TEST(Difference, SummarizesThePairedPointsOnly) {
    const std::vector<double> differences{NAN, 5.0, 0.0, -2.0};
    const std::optional<DifferenceSummary> summary = summarize_difference(differences);
    ASSERT_TRUE(summary.has_value());
    EXPECT_DOUBLE_EQ(summary->mean, 1.0);
    EXPECT_EQ(summary->minimum, -2.0);
    EXPECT_EQ(summary->maximum, 5.0);
    EXPECT_EQ(summary->paired, 3);
    const std::vector<double> none{NAN, NAN};
    EXPECT_FALSE(summarize_difference(none).has_value());
}

// A name a person reads made a file name: unchanged where every system
// takes it; what Windows refuses made "_", or dropped at the end, where it
// drops it itself; a device's name kept apart from the device.
TEST(FileNames, ANameIsKeptButWhatWindowsRefuses) {
    for (const char* kept : {"Film (x264) - results", "a_b [without film grain]", "caf\xC3\xA9 2.5", "console"}) {
        EXPECT_EQ(file_name_of(kept), kept);
    }
    EXPECT_EQ(file_name_of("VMAF: a/b <c>?"), "VMAF_ a_b _c__");
    EXPECT_EQ(file_name_of("a\tb|\"q\"*"), "a_b__q__");
    EXPECT_EQ(file_name_of("  name. . "), "name");
    EXPECT_EQ(file_name_of("CON"), "CON_");
    EXPECT_EQ(file_name_of("nul.2"), "nul_.2");
    EXPECT_EQ(file_name_of("com7"), "com7_");
    EXPECT_EQ(file_name_of("com0"), "com0");
}

TEST(Difference, LabelCutsEachNameAtACharacter) {
    EXPECT_EQ(difference_label("a", "b"), "a_minus_b");
    EXPECT_EQ(difference_label(std::string(61, 'a'), "b"), std::string(60, 'a') + "_minus_b");
    // "\xC3\xA9" is one character (é) in two bytes: kept whole or not at all.
    EXPECT_EQ(difference_label(std::string(59, 'a') + "\xC3\xA9\xC3\xA9", "b"),
              std::string(59, 'a') + "\xC3\xA9_minus_b");
}

TEST(Difference, CsvHasTheFirstsRowsAndColumnsAndTheDifferenceInThem) {
    ComparisonResult first;
    first.metric_results.add(FrameMetricResult{"vmaf", {0, 1, 2}, {0.0, 0.5, 1.0}, {90, 80, 70}, {}});
    first.metric_results.add(FrameMetricResult{"psnr", {0, 1, 2}, {0.0, 0.5, 1.0}, {40, 41, 42}, {}});
    first.metric_results.add(SequenceMetricResult{"cvvdp", 8.5, {}, {0, 2}, {0.0, 1.0}, {8.0f, 9.0f}});
    ComparisonResult second;  // no PSNR; VMAF from frame 1 on
    second.metric_results.add(FrameMetricResult{"vmaf", {1, 2, 3}, {0.5, 1.0, 1.5}, {75, 72, 60}, {}});
    second.metric_results.add(SequenceMetricResult{"cvvdp", 8.0, {}, {0, 2}, {0.0, 1.0}, {7.5f, 9.5f}});

    test::Folder folder;
    export_csv(first, folder / "first.csv");
    export_difference_csv(first, second, folder / "difference.csv");
    EXPECT_EQ(read_stored_text(folder / "first.csv").text,
              with_cvvdp + "0,0.000000,90.0,,40.0,,,,,,8.0,8.5\r\n"
                           "1,0.500000,80.0,,41.0,,,,,,,\r\n"
                           "2,1.000000,70.0,,42.0,,,,,,9.0,8.5\r\n");
    EXPECT_EQ(read_stored_text(folder / "difference.csv").text,
              with_cvvdp + "0,0.000000,,,,,,,,,0.5,0.5\r\n"
                           "1,0.500000,5.0,,,,,,,,,\r\n"
                           "2,1.000000,-2.0,,,,,,,,-0.5,0.5\r\n");
}

}  // namespace
}  // namespace vml
