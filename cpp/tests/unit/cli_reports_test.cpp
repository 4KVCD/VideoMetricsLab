#include <gtest/gtest.h>

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "compare_reads.h"
#include "saved.h"
#include "saved_scores.h"
#include "stills.h"
#include "test_scopes.h"
#include "vml/metric_cache.h"
#include "vml/speed_history.h"
#include "weak_report.h"

namespace vml::cli {
namespace {

using platform::path_text;

SavedArguments saved_command(const test::SavedScores& scores, const char* action) {
    SavedArguments args;
    args.profile.no_settings = true;
    args.profile.cache_dir = path_text(scores.cache);
    args.action = action;
    args.output.quiet = true;
    args.output.json_path = path_text(scores.folder / "answer.json");
    return args;
}

TEST(CommandLine, SavedShowDeduplicatesIdsAndDeleteOnlyRemovesTheSavedCopy) {
    const test::SavedScores scores;
    const auto stored = scores.save("encode.mp4", "reference.mp4", "Riverside");
    const auto id = path_text(stored.filename());
    const auto output = scores.folder / "answer.json";
    auto args = saved_command(scores, "list");
    args.filter = "  riverside ";
    ASSERT_EQ(saved(args, {}), exit_ok);
    const auto entries = test::read_json(output).at("comparisons");
    ASSERT_EQ(entries.size(), 1U);
    EXPECT_EQ(entries.front().at("id"), id);

    args.action = "show";
    args.filter.reset();
    args.items = {id, id.substr(0, 12)};
    ASSERT_EQ(saved(args, {}), exit_ok);
    const auto videos = test::read_json(output).at("videos");
    ASSERT_EQ(videos.size(), 1U);
    EXPECT_TRUE(videos.front().at("metrics").contains("vmaf"));

    args.action = "delete";
    args.output.json_path.reset();
    args.items = {path_text(scores.folder / "encode.mp4")};
    EXPECT_THROW(saved(args, {}), UsageError);
    EXPECT_TRUE(std::filesystem::exists(stored));
    args.items = {id};
    ASSERT_EQ(saved(args, {}), exit_ok);
    EXPECT_FALSE(std::filesystem::exists(stored));
    EXPECT_EQ(read_whole_file(scores.folder / "encode.mp4"), "encode.mp4");
    EXPECT_EQ(read_whole_file(scores.folder / "reference.mp4"), "reference.mp4");
    EXPECT_EQ(saved(args, {}), exit_input);
}

TEST(CommandLine, SavedRelocationCannotReplacePathsWithMissingTargets) {
    const test::SavedScores scores;
    const auto id = path_text(scores.save("old/test.mp4", "old/source.mp4").filename());
    const auto old = scores.folder / "old";
    const auto next = scores.folder / "next";
    std::filesystem::create_directory(next);
    auto args = saved_command(scores, "rebuild");
    ASSERT_EQ(saved(args, {}), exit_ok);
    args.action = "relocate";
    args.items = {path_text(next), path_text(old)};
    EXPECT_EQ(saved(args, {}), exit_input);
    args.items = {path_text(old), path_text(next)};
    for (const bool preview : {true, false}) {
        SCOPED_TRACE(preview);
        args.dry_run = preview;
        EXPECT_EQ(saved(args, {}), exit_failed);
        const auto report = test::read_json(scores.folder / "answer.json");
        EXPECT_EQ(report.at("dry_run"), preview);
        const auto& rows = report.at("comparisons");
        ASSERT_EQ(rows.size(), 1U);
        EXPECT_EQ(rows.front().at("id"), id);
        EXPECT_EQ(rows.front().at("verified"), false);
        EXPECT_EQ(rows.front().at("rewritten"), false);
        const auto unchanged = read_comparison(id, scores.cache, {});
        EXPECT_EQ(unchanged.source, old / "source.mp4");
        EXPECT_EQ(unchanged.distorted, old / "test.mp4");
        EXPECT_TRUE(unchanged.has_metric("vmaf"));
        EXPECT_TRUE(std::filesystem::is_empty(next));
    }
}

TEST(CommandLine, SavedAuditFiltersBothReportsAndPreservesJsonOnCsvFailure) {
    const test::SavedScores scores;
    const test::ScopedVariable home("VML_HOME", path_text(scores.folder.path()));
    ASSERT_TRUE(load_speed_history(speed_history_file()).empty());
    const auto id = path_text(scores.save("a.mp4", "source.mp4", "Riverside").filename());
    auto args = saved_command(scores, "audit");
    args.metrics = std::vector<std::string>{"vmaf", "ssim"};
    args.report = "both";
    args.filter = "  RIVERSIDE ";
    args.output.csv = path_text(scores.folder.path());
    ASSERT_EQ(saved(args, {}), exit_ok);
    const auto output = scores.folder / "answer.json";
    const auto both = test::read_json(output);
    ASSERT_EQ(both.at("health").size(), 1U);
    ASSERT_EQ(both.at("card").size(), 1U);
    EXPECT_EQ(both.at("health").front().at("id"), id);
    EXPECT_EQ(both.at("card").front().at("id"), id);
    EXPECT_EQ(both.at("card").front().at("missing"), nlohmann::json::array({"ssim"}));
    EXPECT_TRUE(std::filesystem::is_regular_file(scores.folder / "saved-audit-both.csv"));

    args.report = "health";
    args.filter = "unmatched label";
    args.output.csv = args.output.json_path;
    EXPECT_EQ(saved(args, {}), exit_usage);
    EXPECT_EQ(test::read_json(output), both);
    const auto blocker = scores.folder.write("blocked", "keep");
    args.output.csv = path_text(blocker);
    EXPECT_EQ(saved(args, {}), exit_failed);
    const auto filtered = test::read_json(output);
    EXPECT_FALSE(filtered.contains("card"));
    EXPECT_TRUE(filtered.at("health").empty());
    EXPECT_EQ(read_whole_file(blocker), "keep");
}

TEST(CommandLine, MissingRawMetadataStaysWithItsInputPastUnmatchedPatterns) {
    const test::Folder folder;
    Comparisons work;
    auto& first = *work.emplace_back(std::make_unique<Comparison>());
    first.reference = folder / "first.yuv";
    first.tests = {folder / "missing*.yuv", folder / "clip.yuv"};
    auto& second = *work.emplace_back(std::make_unique<Comparison>());
    second.reference = folder / "second.yuv";
    VideoReader reader;
    ComparisonReads reads(reader, work, {}, {}, {});
    reads.wait();
    EXPECT_NE(reads.reference(0).wrong.find("The reference, first.yuv"), std::string::npos);
    EXPECT_NE(reads.reference(1).wrong.find("The reference, second.yuv"), std::string::npos);
    EXPECT_FALSE(reads.test(0, 0).info);
    EXPECT_TRUE(reads.test(0, 0).wrong.empty());
    const auto clip = reads.test(0, 1);
    EXPECT_FALSE(clip.info);
    for (const auto* part : {"clip.yuv", "--fps", "--size", "--pix-fmt"}) {
        EXPECT_NE(clip.wrong.find(part), std::string::npos);
    }
}

TEST(CommandLine, SmallCropWarningExplainsWhichPictureWasScaled) {
    TestVideo video;
    auto& result = video.result.emplace();
    result.source_info.width = result.distorted_info.width = 1920;
    result.source_info.height = 1080;
    result.distorted_info.height = 980;
    EXPECT_FALSE(near_miss_note(video));
    result.source_crop = CropBox{1920, 1000, 0, 40};
    result.scale_direction = ScaleDirection::source_to_distorted;
    const auto down = near_miss_note(video);
    ASSERT_TRUE(down);
    EXPECT_NE(down->find("reference's picture (1920x1000) was scaled to the test video's (1920x980)"), std::string::npos);
    EXPECT_NE(down->find("--source-crop"), std::string::npos);
    EXPECT_NE(down->find("--test-crop"), std::string::npos);
    result.scale_direction = ScaleDirection::distorted_to_source;
    const auto up = near_miss_note(video);
    ASSERT_TRUE(up);
    EXPECT_NE(up->find("test video's picture (1920x980) was scaled to the reference's (1920x1000)"), std::string::npos);
    result.distorted_info.height = 978;
    EXPECT_FALSE(near_miss_note(video));
}

TEST(CommandLine, MissingToolMattersOnlyWhenAStillWasSelected) {
    const test::Folder folder;
    std::vector<TestVideo> videos(2);
    videos[0].path = "absent.mkv";
    videos[1].path = "clip.mkv";
    auto& result = videos[1].result.emplace();
    result.fps = 24;
    result.compared_frame_count = 1;
    result.metric_results.add(FrameMetricResult{"vmaf", {0}, {0}, {60}, {}});
    videos[1].stills.emplace_back();
    std::vector<std::string> errors;
    const Reporter reporter{[](const auto&) { ADD_FAILURE(); },
                            [&](const auto& message) { errors.push_back(message); }};
    ToolStatus missing;
    missing.error = "no tool configured";
    StillsFfmpeg tool(missing);
    SegmentRules rules;
    rules.conditions = {{"vmaf", '<', 40}};
    EXPECT_TRUE(write_stills(videos, tool, "segments", 1, rules, folder.path(), reporter));
    EXPECT_TRUE(videos[1].stills.empty());
    EXPECT_TRUE(errors.empty());
    EXPECT_FALSE(write_stills(videos, tool, "worst", 1, {}, folder.path(), reporter));
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_NE(errors.front().find("no tool configured"), std::string::npos);
    EXPECT_NE(errors.front().find("clip.mkv"), std::string::npos);
    EXPECT_TRUE(std::filesystem::is_empty(folder.path()));
}

TEST(CommandLine, WeakReportLimitsTheTableButWritesEverySegment) {
    const test::Folder folder;
    std::vector<TestVideo> videos(2);
    auto& video = videos.front();
    video.path = "copy.mkv";
    video.metrics = {"vmaf", "psnr"};
    auto& result = video.result.emplace();
    result.source = video.source.path = "master.mkv";
    result.distorted = video.path;
    result.fps = 1;
    result.compared_frame_count = 5;
    result.metric_results.add(FrameMetricResult{"vmaf", {0, 4}, {0, 4}, {95, 55}, {}});
    result.metric_results.add(FrameMetricResult{"psnr", {0, 1, 2, 3, 4}, {0, 1, 2, 3, 4}, {40, 20, 40, 40, 40}, {}});
    SegmentRules rules;
    rules.conditions = {{"vmaf", '<', 80}, {"psnr", '<', 30}};
    rules.all = false;
    rules.merge_frames = 0;
    rules.min_frames = 1;
    const auto table = segments_text(videos, rules, 1);
    EXPECT_NE(table.find("Weak by"), std::string::npos) << table;
    EXPECT_NE(table.find("and 1 more"), std::string::npos) << table;
    const auto dips = worst_text(videos, 1);
    EXPECT_NE(dips.find("0:00:04"), std::string::npos) << dips;
    EXPECT_NE(dips.find("0:00:01"), std::string::npos) << dips;
    const Reporter reporter{[](const auto&) {}, [](const auto& message) { ADD_FAILURE() << message; }};
    ASSERT_TRUE(write_segment_files(videos, rules, folder.path(), reporter));
    ASSERT_EQ(video.segment_files.size(), 2U);
    const auto json = test::read_json(video.segment_files.front());
    EXPECT_EQ(json.at("segment_count"), 2);
    const auto csv = read_whole_file(video.segment_files.back());
    EXPECT_NE(csv.find("\n1,1,"), std::string::npos);
    EXPECT_NE(csv.find("\n4,4,"), std::string::npos);
    EXPECT_TRUE(videos.back().segment_files.empty());
}

}  // namespace
}  // namespace vml::cli
