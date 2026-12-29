#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "benchmark.h"
#include "compare_reads.h"
#include "devices.h"
#include "reference.h"
#include "progress.h"
#include "report.h"
#include "vml/python_text.h"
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

TEST(CommandLine, JsonProgressIsLimitedPerVideoAndStopsOnCancellation) {
    using namespace std::chrono_literals;
    using Json = nlohmann::ordered_json;
    std::chrono::steady_clock::time_point now{};
    std::vector<Json> lines;
    Progress progress(true, true, {[&] { return now; }, [&](const std::string& line) {
        EXPECT_EQ(line.find('\n'), line.size() - 1);
        lines.push_back(Json::parse(line));
    }});
    progress.name_job(0, {{"path", "a.mkv"}});
    progress.name_job(1, {{"path", "b.mkv"}});
    const auto update = [&](std::size_t job, int frame) {
        progress.job_event(job, {{"event", "progress"}, {"tasks", Json::array({Json{{"done", frame}}})}});
    };
    update(0, 1);
    update(1, 2);
    now += 999ms;
    update(0, 3);
    now += 1ms;
    update(0, 4);
    ASSERT_EQ(lines.size(), 3U);
    EXPECT_EQ(lines[0].at("path"), "a.mkv");
    EXPECT_EQ(lines[1].at("job"), 1);
    EXPECT_EQ(lines[1].at("path"), "b.mkv");
    const Json expected{{"event", "progress"}, {"seconds", 1.0}, {"job", 0}, {"path", "a.mkv"},
                        {"tasks", Json::array({Json{{"done", 4}}})}};
    EXPECT_EQ(lines.back(), expected);

    progress.finished(0, "Complete", "done");
    now += 1s;
    update(0, 5);
    ASSERT_EQ(lines.size(), 4U);
    EXPECT_EQ(lines[3].at("event"), "video_done");
    EXPECT_EQ(lines[3].at("job"), 0);
    EXPECT_EQ(lines[3].at("status"), "done");
    progress.canceling();
    update(1, 6);
    ASSERT_EQ(lines.size(), 4U);
    progress.problem("Stopped\nby user");
    progress.finished(1, "Stopped", "cancelled");
    progress.event({{"event", "run_done"}, {"exit_code", 130}, {"cancelled", true}, {"timed_out", false}});
    ASSERT_EQ(lines.size(), 7U);
    EXPECT_EQ(lines[4].at("event"), "problem");
    EXPECT_EQ(lines[4].at("text"), "Stopped\nby user");
    EXPECT_EQ(lines[5].at("event"), "video_done");
    EXPECT_EQ(lines[5].at("path"), "b.mkv");
    EXPECT_EQ(lines[5].at("status"), "cancelled");
    EXPECT_EQ(lines[6].at("event"), "run_done");
    EXPECT_EQ(lines[6].at("cancelled"), true);
}

TEST(CommandLine, BenchmarkSeparatesSharedDecoderAndScoringRates) {
    PassTiming pass;
    pass.metric_keys = {"psnr", "ssim"};
    pass.frames = 90;
    pass.end = "done";
    pass.setup_seconds = 0.25;
    pass.decoder_fps = 60;
    pass.fps = 45;
    VmafOptions options;
    const auto line = [&] { return pass_measurement(pass, options); };
    EXPECT_NE(line().find("(shared)"), std::string::npos);
    EXPECT_NE(line().find("startup 0.250 s"), std::string::npos);
    EXPECT_NE(line().find("decoder output 60.00 fps"), std::string::npos);
    EXPECT_NE(line().find("steady scoring 45.00 fps"), std::string::npos);
    pass.whole_pass_fps = true;
    EXPECT_NE(line().find("steady scoring unavailable"), std::string::npos);
    pass.whole_pass_fps = false;
    pass.paused_seconds = 1;
    EXPECT_EQ(line().find(" fps"), std::string::npos);
    pass.paused_seconds = 0;
    options.n_subsample = 4;
    EXPECT_NE(line().find("decoder output unavailable"), std::string::npos);
}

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
    const auto refusal = test::rejection<UsageError>([&] { saved(args, {}); });
    EXPECT_NE(refusal.find(args.items.front()), std::string::npos) << refusal;
    EXPECT_NE(refusal.find("ID"), std::string::npos) << refusal;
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
    const auto heading = table.find("Weak by");
    ASSERT_NE(heading, std::string::npos) << table;
    const auto rows = table.substr(heading);
    EXPECT_NE(rows.find("0:00:01.000"), std::string::npos) << table;
    EXPECT_NE(rows.find("psnr<30"), std::string::npos) << table;
    EXPECT_EQ(rows.find("0:00:04.000"), std::string::npos) << table;
    EXPECT_NE(rows.find("and 1 more"), std::string::npos) << table;
    const auto dips = worst_text(videos, 1);
    EXPECT_NE(dips.find("0:00:04"), std::string::npos) << dips;
    EXPECT_NE(dips.find("0:00:01"), std::string::npos) << dips;
    const Reporter reporter{[](const auto&) {}, [](const auto& message) { ADD_FAILURE() << message; }};
    ASSERT_TRUE(write_segment_files(videos, rules, folder.path(), reporter));
    ASSERT_EQ(video.segment_files.size(), 2U);
    const auto json = test::read_json(video.segment_files.front());
    EXPECT_EQ(json.at("segment_count"), 2);
    const auto& segments = json.at("segments");
    ASSERT_EQ(segments.size(), 2U);
    const auto expect_segment = [&](std::size_t index, int frame, const char* trigger) {
        SCOPED_TRACE(index);
        const auto& segment = segments.at(index);
        EXPECT_EQ(segment.at("first_frame"), frame);
        EXPECT_EQ(segment.at("last_frame"), frame);
        EXPECT_EQ(segment.at("weak_by"), nlohmann::json::array({trigger}));
    };
    expect_segment(0, 1, "psnr<30");
    expect_segment(1, 4, "vmaf<80");
    EXPECT_EQ(read_whole_file(video.segment_files.back()),
              "first_frame,last_frame,start_time,end_time,frames,"
              "vmaf_min,vmaf_max,vmaf_mean,psnr_min,psnr_max,psnr_mean\r\n"
              "1,1,1.0,2.0,1,,,,20.0,20.0,20.0\r\n"
              "4,4,4.0,5.0,1,55.0,55.0,55.0,40.0,40.0,40.0\r\n");
    EXPECT_TRUE(videos.back().segment_files.empty());
}

TEST(CommandLine, RankAcrossReferencesUsesDisplayedTiesAndPerMetricCacheStatus) {
    Rankings rankings;
    const auto add = [&](const char* reference, const char* path, float vmaf, float loss, bool cached) {
        VideoInfo source;
        source.path = reference;
        std::vector<TestVideo> videos(1);
        auto& video = videos.front();
        video.path = path;
        video.metrics = {"vmaf", "butteraugli"};
        video.result.emplace();
        video.result->metric_results.add(FrameMetricResult{"vmaf", {0}, {0}, {vmaf}, {}});
        video.result->metric_results.add(FrameMetricResult{"butteraugli", {0}, {0}, {loss}, {}});
        if (cached) video.facts.emplace().metrics.emplace_back("vmaf", MetricOutcome{metric_saved, ""});
        if (loss < 0) video.failures.emplace_back("butteraugli", "failed");
        rankings.add(source, videos, summarize(videos));
    };
    add("first.mkv", "a.mkv", 91.001f, 3, true);
    add("second.mkv", "b.mkv", 91, 1, false);
    add("second.mkv", "c.mkv", 88, -1, false);
    nlohmann::ordered_json json;
    std::string text;
    rankings.append_to(&text, &json);
    const auto& groups = json.at("rankings");
    ASSERT_EQ(groups.size(), 2U);
    for (const auto& group : groups) {
        const auto& entries = group.at("entries");
        if (group.at("metric") == "vmaf") {
            ASSERT_EQ(entries.size(), 3U);
            EXPECT_EQ(entries.at(0).at("rank"), 1);
            EXPECT_EQ(entries.at(0).at("cached"), true);
            EXPECT_EQ(entries.at(1).at("rank"), 1);
            EXPECT_EQ(entries.at(1).at("best"), true);
            EXPECT_EQ(entries.at(2).at("rank"), 3);
            EXPECT_EQ(entries.at(2).at("worst"), true);
        } else {
            ASSERT_EQ(group.at("metric"), "butteraugli");
            ASSERT_EQ(entries.size(), 2U);
            EXPECT_EQ(entries.at(0).at("test"), "b.mkv");
            EXPECT_EQ(entries.at(0).at("best"), true);
            EXPECT_EQ(entries.at(1).at("cached"), false);
        }
    }
    EXPECT_NE(text.find("a.mkv / first.mkv (cached)"), std::string::npos);
}

TEST(CommandLine, CompactAndDetailedKeepSequenceScoresAndFailureReasons) {
    VideoInfo reference;
    reference.path = "reference.mkv";
    std::vector<TestVideo> videos(1);
    auto& video = videos.front();
    video.path = "test.mkv";
    video.metrics = {"vmaf", "cvvdp", "psnr"};
    video.failures.emplace_back("psnr", "missing frames");
    video.display = "office";
    video.result.emplace().compared_frame_count = 4;
    MetricProvenance made;
    made.compute_backend = "gpu";
    video.result->metric_results.add(FrameMetricResult{"vmaf", {0, 2}, {0, 1}, {90, 94}, made});
    video.result->metric_results.add(SequenceMetricResult{"cvvdp", 8.5, made, {0}, {0}, {7}});
    const auto summaries = summarize(videos);
    for (const auto style : {TableStyle::compact, TableStyle::detailed}) {
        const auto text = results_table(reference, videos, summaries, false, std::nullopt, style);
        EXPECT_NE(text.find("CVVDP (office)"), std::string::npos);
        EXPECT_NE(text.find("8.500"), std::string::npos);
        EXPECT_NE(text.find("missing frames"), std::string::npos);
        EXPECT_EQ(text.find("Median") != std::string::npos, style == TableStyle::detailed);
        EXPECT_EQ(text.find("Frames") != std::string::npos, style == TableStyle::detailed);
        EXPECT_EQ(text.find("GPU") != std::string::npos, style == TableStyle::detailed);
    }
}

TEST(CommandLine, DeviceDiagnosticsDistinguishFailedChecksFromUserChoices) {
    DeviceFindings found;
    found.chosen_gpu = "absent";
    found.vmaf.check_failed = true;
    found.vmaf.text = "incorrect GPU result";
    found.vships[VshipBuild::fast].second = "no compatible device";
    found.devices.set("psnr", MetricDevice::cpu);
    const auto text = join(device_diagnostics(found, {"Adapter A"}), "\n");
    EXPECT_NE(text.find("incorrect GPU result"), std::string::npos);
    EXPECT_NE(text.find("no compatible device"), std::string::npos);
    EXPECT_NE(text.find("compare --gpu"), std::string::npos);
    EXPECT_NE(text.find("CPU explicitly selected in Settings: PSNR"), std::string::npos);
    EXPECT_NE(text.find("CVVDP needs a working GPU"), std::string::npos);
}

}  // namespace
}  // namespace vml::cli
