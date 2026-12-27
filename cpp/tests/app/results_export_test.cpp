// Export results (results_export.h): CVVDP's further displays are listed in
// the entry of the video they were scored for, not as videos of their own.
#include <gtest/gtest.h>

#include <QTemporaryDir>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "exports.h"
#include "graph_bundle.h"
#include "results_export.h"
#include "vml/bd_rate_report.h"
#include "vml/python_json.h"
#include "vml/run_record.h"
#include "vml/score_summary.h"
#include "vml/cvvdp.h"
#include "vml/export_csv.h"
#include "vml/platform/system.h"
#include "vml/segment_profiles.h"
#include "vml/settings.h"
#include "vml/weak_frames.h"

namespace vml::app {
namespace {

// A result whose CVVDP score of `score` was made for the preset `name`.
std::shared_ptr<const ComparisonResult> cvvdp_on(const std::string& name, double score) {
    const nlohmann::ordered_json parameters = cvvdp_preset_named(name, "")->settings.parameters();
    MetricProvenance made_for;
    for (const auto& [key, value] : parameters.items()) {
        made_for.parameters[key] = value.dump();
    }
    auto result = std::make_shared<ComparisonResult>();
    result->metric_results.add(SequenceMetricResult{"cvvdp", score, made_for, {0}, {0.0}, {static_cast<float>(score)}});
    return result;
}

TEST(ResultsExport, FurtherDisplaysAreListedWithTheirVideo) {
    const std::string sdr(sdr_cvvdp_preset);
    const std::string hdr(hdr_cvvdp_preset);
    const ExportedRun run{cvvdp_on(sdr, 9.5), QStringLiteral("encode"), {}, sdr, {{hdr, cvvdp_on(hdr, 8.25)}}};
    const nlohmann::ordered_json document = export_document(std::nullopt, {run}, {});
    ASSERT_EQ(document.at("videos").size(), 1U);
    const nlohmann::ordered_json& entry = document.at("videos").at(0);
    EXPECT_EQ(entry.at("cvvdp_display"), sdr);
    EXPECT_EQ(entry.at("metrics").at("cvvdp").at("score"), 9.5);
    const nlohmann::ordered_json& displays = entry.at("cvvdp_displays");
    ASSERT_EQ(displays.size(), 2U);
    EXPECT_EQ(displays.at(0).at("display"), sdr);
    EXPECT_EQ(displays.at(0).at("cvvdp"), entry.at("metrics").at("cvvdp"));
    EXPECT_EQ(displays.at(1).at("display"), hdr);
    EXPECT_EQ(displays.at(1).at("cvvdp").at("score"), 8.25);
    EXPECT_EQ(displays.at(1).at("display_parameters"),
              nlohmann::ordered_json(cvvdp_preset_named(hdr, "")->settings.parameters()));

    // Without CVVDP, no list.
    const ExportedRun plain{std::make_shared<ComparisonResult>(), QStringLiteral("plain")};
    EXPECT_FALSE(export_document(std::nullopt, {plain}, {}).at("videos").at(0).contains("cvvdp_displays"));
}

// PR 124's review: BD-rate's import of an exported document takes the
// encodes rate_encode takes, also from runs without facts (loaded from run
// files or Saved Results): not a resolution test (at the reference's
// bitrate), scores of a range, or another row's take on the same file.
TEST(ResultsExport, BdRatesImportTakesWhatRateEncodeTakes) {
    const auto scored = [](const std::string& test, long long rate) {
        auto result = std::make_shared<ComparisonResult>();
        result->source = "Y:/clips/park_joy_1080p.y4m";
        result->distorted = test;
        result->distorted_info.bit_rate = rate;
        result->metric_results.add(FrameMetricResult{"vmaf", {0, 1}, {0.0, 0.04}, {90.0F, 92.0F}, {}});
        return result;
    };
    const auto encode = scored("Y:/encodes/park_q27.mkv", 4000000);
    auto resolution_test = scored("Y:/clips/park_joy_1080p [720p].y4m", 80000000);  // the reference's rate
    resolution_test->resample_target = ResampleTarget{1280, "720p"};
    auto ranged = scored("Y:/encodes/park_q30.mkv", 3000000);
    FrameMetricResult part{"psnr", {0, 1}, {0.0, 0.04}, {40.0F, 41.0F}, {}};
    part.provenance.parameters["range_frames"] = "[0,1000]";
    ranged->metric_results.add(part);
    const auto twin = scored("Y:/encodes/park_q27 [without film grain].mkv", 4000000);
    const std::vector<ExportedRun> runs{
        {encode, QStringLiteral("q27")},
        {resolution_test, QStringLiteral("720p")},
        {ranged, QStringLiteral("q30")},
        {twin, QStringLiteral("q27 without"), {}, {}, {}, {}, {}, std::filesystem::path("Y:/encodes/park_q27.mkv")}};
    const nlohmann::ordered_json document = export_document(std::nullopt, runs, {});
    const nlohmann::ordered_json& videos = document.at("videos");
    for (const nlohmann::ordered_json& video : videos) {
        EXPECT_TRUE(video.at("settings").is_null());  // no facts: as loaded
    }
    EXPECT_EQ(videos.at(0).at("whole_file"), true);
    EXPECT_TRUE(videos.at(0).at("resolution_test").is_null());
    EXPECT_TRUE(videos.at(0).at("variant_of").is_null());
    EXPECT_EQ(videos.at(1).at("resolution_test").at("label"), "720p");
    EXPECT_EQ(videos.at(2).at("whole_file"), false);
    EXPECT_EQ(videos.at(3).at("variant_of"), "Y:/encodes/park_q27.mkv");
    const RateTable table = read_rate_file(python_json_dumps(document), "results.json");
    ASSERT_EQ(table.encodes.size(), 1U);
    EXPECT_EQ(table.encodes[0], *rate_encode(*encode));
}

// Issue #14: the document says which of the window's runs its videos came
// from, as one, and each video how it was made, where that is known.
TEST(ResultsExport, RecordsTheRunsAsOneAndEachVideosFacts) {
    MachineFacts earlier_pc;
    earlier_pc.cpu = "earlier";
    MachineFacts later_pc;
    later_pc.cpu = "later";
    const auto later = std::make_shared<const RunRecord>(RunRecord{
        UserInterface::window, std::nullopt, "2026-11-14T10:00:00Z", "2026-11-14T10:05:00Z", 300.0, 10.0, 1, later_pc});
    const auto earlier = std::make_shared<const RunRecord>(RunRecord{
        UserInterface::window, std::nullopt, "2026-11-14T09:00:00Z", "2026-11-14T09:01:00Z", 60.0, 0.0, 1, earlier_pc});
    auto facts = std::make_shared<RunFacts>();
    facts->settings.metrics = {"psnr"};
    facts->settings.options.crop_mode = CropMode::none;
    facts->started_utc = "2026-11-14T10:00:01Z";
    facts->passes = {
        PassTiming{TaskKind::ffmpeg, {"psnr"}, Device::cpu, 4.0, 0.0, 1.0, 48, 16.0, "done", std::nullopt, {}}};
    facts->metrics = {{"psnr", MetricOutcome{metric_calculated, ""}}};
    const auto result = std::make_shared<const ComparisonResult>();
    // Two videos of the later run, one of the earlier (a saved run loaded:
    // no facts).
    const std::vector<ExportedRun> runs{{result, QStringLiteral("a"), {}, {}, {}, facts, later},
                                        {result, QStringLiteral("b"), {}, {}, {}, facts, later},
                                        {result, QStringLiteral("c"), {}, {}, {}, nullptr, earlier}};
    const nlohmann::ordered_json document = export_document(std::nullopt, runs, {});
    const nlohmann::ordered_json& run = document.at("run");
    EXPECT_EQ(run.at("runs"), 2);
    EXPECT_EQ(run.at("started_utc"), "2026-11-14T09:00:00Z");
    EXPECT_EQ(run.at("finished_utc"), "2026-11-14T10:05:00Z");
    EXPECT_EQ(run.at("wall_seconds"), 360.0);
    EXPECT_EQ(run.at("paused_seconds"), 10.0);
    EXPECT_EQ(document.at("machine").at("cpu"), "later");

    const nlohmann::ordered_json& made = document.at("videos").at(0);
    EXPECT_EQ(made.at("metric_status").at("psnr").at("status"), "calculated");
    EXPECT_TRUE(made.at("settings").at("vmaf_model").is_null());  // VMAF not asked
    EXPECT_EQ(made.at("timings").at("passes").at(0).at("fps"), 16.0);
    EXPECT_TRUE(document.at("videos").at(2).at("settings").is_null());

    // While a run is still going, the runs have no end yet.
    RunRecord unfinished;
    unfinished.user_interface = UserInterface::window;
    unfinished.started_utc = "2026-11-14T11:00:00Z";
    const auto running = std::make_shared<const RunRecord>(unfinished);
    const nlohmann::ordered_json going =
        export_document(std::nullopt, {{result, QStringLiteral("d"), {}, {}, {}, facts, running}}, earlier_pc);
    EXPECT_TRUE(going.at("run").at("finished_utc").is_null());
    EXPECT_TRUE(going.at("run").at("wall_seconds").is_null());
    EXPECT_EQ(going.at("machine").at("cpu"), "earlier");  // none finished: the machine given
}

// An export's files besides its graphs: results and weak segments in each
// format ticked, and only those (CSV unticked, no weak segments CSV); with
// no format, none; weak segments of several videos, one report; per-frame
// scores, a file for each video.
TEST(ResultsExport, FilesAreWrittenInTheFormatsTicked) {
    auto result = std::make_shared<ComparisonResult>();
    FrameMetricResult vmaf;
    vmaf.key = "vmaf";
    vmaf.frame = {0, 1, 2};
    vmaf.time = {0.0, 1 / 24.0, 2 / 24.0};
    vmaf.values = {95.0F, 60.0F, 95.0F};
    result->metric_results.add(vmaf);
    const std::vector<BundleVideo> one{{result, QStringLiteral("a"), "a.mkv"}};
    const nlohmann::ordered_json document{{"videos", nlohmann::ordered_json::array()}};
    Settings settings;
    settings.weak_segment_conditions = {"vmaf<90"};
    const SegmentRules rules = segment_profile_in_use(settings).rules;
    ASSERT_FALSE(rules.conditions.empty());
    std::vector<FrameFiles> frames;
    const auto names = [&](const std::vector<BundleVideo>& videos, bool several) {
        std::optional<WeakCondition> taken;
        std::vector<std::string> found;
        for (const BundleFile& file : export_files(settings, videos, "r.mkv", [&document] { return document; }, rules,
                                                   several, QStringLiteral("a"), frames, taken)) {
            found.push_back(file.first);
        }
        EXPECT_FALSE(taken);
        return found;
    };
    using Names = std::vector<std::string>;
    const std::string suffix = segments_file_suffix(rules);
    settings.export_formats = {"json"};
    EXPECT_EQ(names(one, false), (Names{"a - results.json", "a - worst frames.json", "a." + suffix + ".json"}));
    settings.export_formats = {"csv"};
    EXPECT_EQ(names(one, false), (Names{"a - results.csv", "a - worst frames.csv", "a." + suffix + ".csv"}));
    settings.export_formats = {"json", "csv"};
    settings.export_items = {"weak_segments"};
    EXPECT_EQ(names({one[0], {result, QStringLiteral("b"), "b.mkv"}}, true),
              (Names{"a - weak segments." + suffix + ".json", "a - weak segments." + suffix + ".csv"}));
    // Per-frame scores: a file for each video, named as its graphs are. Issue
    // #140: made only as they are written (made_files, in the file-write
    // job), not on the window's thread as the export is planned.
    settings.export_items = {"frames"};
    EXPECT_EQ(names({one[0], {result, QStringLiteral("b"), "b.mkv"}}, true), Names{});
    ASSERT_EQ(frames.size(), 2U);
    const std::vector<BundleFile> made = made_files({{"x.json", "x"}}, frames);
    Names made_names;
    for (const BundleFile& file : made) {
        made_names.push_back(file.first);
    }
    EXPECT_EQ(made_names, (Names{"x.json", "a - frames.json", "a - frames.csv", "b - frames.json", "b - frames.csv"}));
    EXPECT_EQ(made[1].second, per_frame_json(*result));
    EXPECT_EQ(made[2].second, per_frame_texts(*result, true, false).csv);
    // Worst frames: a file for each video, every metric's. Listed where
    // they are among the files, but made only as they are written, as the
    // per-frame scores are: a 2-hour video's took a tenth of a second on
    // the window's thread, before the save dialog.
    settings.export_items = {"results", "worst_frames"};
    std::optional<WeakCondition> taken;
    const std::vector<BundleFile> listed =
        export_files(settings, {one[0], {result, QStringLiteral("b"), "b.mkv"}}, "r.mkv",
                     [&document] { return document; }, rules, true, QStringLiteral("a"), frames, taken);
    Names listed_names;
    for (const BundleFile& file : listed) {
        listed_names.push_back(file.first);
    }
    EXPECT_EQ(listed_names, (Names{"a - results.json", "a - results.csv", "a - worst frames.json",
                                   "a - worst frames.csv", "b - worst frames.json", "b - worst frames.csv"}));
    for (std::size_t i = 2; i < listed.size(); ++i) {
        EXPECT_TRUE(listed[i].second.empty()) << listed[i].first;
    }
    ASSERT_EQ(frames.size(), 2U);
    const std::vector<BundleFile> worst = made_files(listed, frames);
    ASSERT_EQ(worst.size(), listed.size());  // made in place, in the same order
    const auto dips = static_cast<std::size_t>(std::max(settings.graph_worst_frames, 1));
    const auto [report, worst_csv] = worst_frames_reports(result->metric_results, dips, true, true);
    const std::string worst_json = python_json_dumps(report) + "\n";
    for (std::size_t i = 0; i < worst.size(); ++i) {
        EXPECT_EQ(worst[i].first, listed_names[i]);
    }
    EXPECT_EQ(worst[0].second, listed[0].second);  // the results, as they were
    for (const std::size_t i : {2U, 4U}) {
        EXPECT_EQ(worst[i].second, worst_json) << worst[i].first;
        EXPECT_EQ(worst[i + 1].second, worst_csv) << worst[i + 1].first;
    }
    EXPECT_NE(worst_csv.find("vmaf,1,1,"), std::string::npos) << worst_csv;  // frame 1, the dip
    settings.export_items = export_item_keys();
    settings.export_formats.clear();
    EXPECT_EQ(names(one, false), Names{});
    EXPECT_EQ(exported_items(settings), Names{"graphs"});
}

// Saved Results exports comparisons of different references together where
// nothing needs one reference (no graphs, no weak segments): a score summary
// for each reference, named after it and naming it, as the command line's
// `saved show A B --score-summary` writes them (its CSV names no reference),
// not one of them all named after the first. Two references of one name
// are numbered; the files stay with the archive's, out of the videos'
// folders. One reference: one file, named after the export.
TEST(ResultsExport, AScoreSummaryForEachReference) {
    const auto scored = [](const char* source) {
        auto result = std::make_shared<ComparisonResult>();
        result->source = source;
        FrameMetricResult vmaf;
        vmaf.key = "vmaf";
        vmaf.frame = {0, 1};
        vmaf.time = {0.0, 1 / 24.0};
        vmaf.values = {95.0F, 90.0F};
        result->metric_results.add(vmaf);
        return result;
    };
    Settings settings;
    settings.export_items = {"score_summary"};
    settings.export_formats = {"json", "csv"};
    std::vector<FrameFiles> frames;
    std::optional<WeakCondition> taken;
    const nlohmann::ordered_json document;
    const std::vector<BundleVideo> videos{{scored("Y:/x/refA.mkv"), QStringLiteral("a"), "a.mkv"},
                                          {scored("Y:/x/ref.B.mkv"), QStringLiteral("b"), "b.mkv"},
                                          {scored(""), QStringLiteral("c"), "c.mkv"},
                                          {scored("Y:/y/refA.mkv"), QStringLiteral("d"), "d.mkv"}};
    const QString name = QStringLiteral("Saved Results");
    std::vector<SummaryBitrates> rates(videos.size());
    rates[2] = {BitrateStats{1.0, 1, 42}, BitrateStats{1.0, 1, 84}};
    const std::vector<BundleFile> files = export_files(settings, videos, "Y:/x/refA.mkv",
                                                       [&document] { return document; }, SegmentRules{}, true, name,
                                                       frames, taken, rates);
    std::vector<std::string> names;
    for (const BundleFile& file : files) {
        names.push_back(file.first);
    }
    EXPECT_EQ(names, (std::vector<std::string>{"refA - score summary.json", "refA - score summary.csv",
                                               "ref.B - score summary.json", "ref.B - score summary.csv",
                                               "refA (2) - score summary.json", "refA (2) - score summary.csv"}));
    const auto group = nlohmann::json::parse(files.at(0).second).at("comparisons");
    EXPECT_TRUE(group.at(0).at("bitrate").at("test").is_null());
    EXPECT_EQ(group.at(1).at("bitrate").at("test").at("bytes"), 42);
    EXPECT_EQ(group.at(1).at("bitrate").at("reference").at("bytes"), 84);
    const auto references = [&files](std::size_t at) {
        std::vector<std::string> found;
        const nlohmann::json json = nlohmann::json::parse(files.at(at).second);
        for (const auto& comparison : json["comparisons"]) {
            found.push_back(comparison["reference"].get<std::string>() + " " + comparison["label"].get<std::string>());
        }
        return found;
    };
    const std::string a = platform::path_text("Y:/x/refA.mkv");
    EXPECT_EQ(references(0), (std::vector<std::string>{a + " a", a + " c"}));
    EXPECT_EQ(references(2), (std::vector<std::string>{platform::path_text("Y:/x/ref.B.mkv") + " b"}));
    EXPECT_EQ(references(4), (std::vector<std::string>{platform::path_text("Y:/y/refA.mkv") + " d"}));
    EXPECT_NE(files[1].second.find("\r\na,"), std::string::npos);  // the CSV: refA's two
    EXPECT_NE(files[1].second.find("\r\nc,"), std::string::npos);
    EXPECT_EQ(files[1].second.find("\r\nb,"), std::string::npos);
    // In a folder for each video, they stay at the archive's top.
    const std::vector<BundleFile> placed =
        in_video_folders(files, {QStringLiteral("refA"), QStringLiteral("refA (2)"), QStringLiteral("ref.B")},
                         shared_stems(name, score_summary_files(videos, "Y:/x/refA.mkv", name)));
    for (const BundleFile& file : placed) {
        EXPECT_EQ(file.first.find('/'), std::string::npos) << file.first;
    }
    // One reference: one file of them all, named after the export.
    const std::vector<BundleFile> one = export_files(settings, {videos[0], videos[2]}, "Y:/x/refA.mkv",
                                                     [&document] { return document; }, SegmentRules{}, true,
                                                     QStringLiteral("refA"), frames, taken);
    ASSERT_EQ(one.size(), 2U);
    EXPECT_EQ(one[0].first, "refA - score summary.json");
    EXPECT_EQ(nlohmann::json::parse(one[0].second)["comparisons"].size(), 2U);
}

// A video whose run scored VMAF and PSNR while HDR VMAF, ticked too, failed
// is exported with the scores it has (the Export menu, and Settings'
// after-run export); one with a metric ticked since the run, never
// calculated, waits for it; one whose every ticked metric failed has
// nothing to export.
TEST(ResultsExport, AMetricThatFailedHoldsNoExportBack) {
    const std::vector<std::string> ticked{"vmaf", "psnr", "vmaf_hdr"};
    const std::vector<std::string> scored{"vmaf", "psnr"};
    EXPECT_TRUE(settled_for_export(ticked, scored, {"vmaf_hdr"}));
    EXPECT_FALSE(settled_for_export(ticked, scored, {}));
    EXPECT_TRUE(settled_for_export(scored, scored, {}));
    EXPECT_FALSE(settled_for_export({"vmaf_hdr"}, {}, {"vmaf_hdr"}));
    EXPECT_FALSE(settled_for_export({}, scored, {}));
}

// A profile with no condition on the video's metrics (HDR's cvvdp<9 on an
// SDR video scored with VMAF only): its weak segments by one condition on
// the metric Metric Graphs shows, as the Worst Frames tab and the command
// line's --segments saved find them, the profile's said left out; not an
// empty file named after the profile's metric.
TEST(ResultsExport, WeakSegmentsOfAProfileOnNoneOfTheVideosMetrics) {
    auto result = std::make_shared<ComparisonResult>();
    result->fps = 24.0;
    FrameMetricResult vmaf;
    vmaf.key = "vmaf";
    vmaf.frame = {0, 1, 2, 3};
    vmaf.time = {0.0, 1 / 24.0, 2 / 24.0, 3 / 24.0};
    vmaf.values = {95.0F, 40.0F, 40.0F, 95.0F};
    result->metric_results.add(vmaf);
    Settings settings;
    settings.export_items = {"weak_segments"};
    settings.export_formats = {"json"};
    SegmentRules rules;
    rules.conditions = {*parse_weak_condition("cvvdp<9")};
    rules.min_frames = 1;
    std::vector<FrameFiles> frames;
    std::optional<WeakCondition> taken;
    const nlohmann::ordered_json document;
    const std::vector<BundleFile> files =
        export_files(settings, {{result, QStringLiteral("a"), "a.mkv"}}, "r.mkv", [&document] { return document; },
                     rules, false, QStringLiteral("a"), frames, taken);
    ASSERT_TRUE(taken);  // said by the caller
    EXPECT_EQ(taken->text(), "vmaf<85");
    ASSERT_EQ(files.size(), 1U);
    EXPECT_EQ(files[0].first, "a.vmaf.segments.json");
    const nlohmann::json json = nlohmann::json::parse(files[0].second);
    ASSERT_EQ(json["segments"].size(), 1U);
    EXPECT_EQ(json["segments"][0]["first_frame"], 1);
    EXPECT_EQ(json["left_out"], nlohmann::json::array({"cvvdp<9"}));

    // Several videos' report: one starting condition for them all, as the
    // command line's report takes it, not a report of no segments (#221's
    // review).
    const std::vector<BundleFile> report =
        export_files(settings, {{result, QStringLiteral("a"), "a.mkv"}, {result, QStringLiteral("b"), "b.mkv"}},
                     "r.mkv", [&document] { return document; }, rules, true, QStringLiteral("both"), frames, taken);
    ASSERT_EQ(report.size(), 1U);
    EXPECT_EQ(report[0].first, "both - weak segments.vmaf.segments.json");
    const nlohmann::json reported = nlohmann::json::parse(report[0].second);
    EXPECT_NE(reported.dump().find("\"first_frame\":1"), std::string::npos) << reported.dump();
}

// Issue #131: the after-run export names its files after the test video's
// file name, which another test video's may share (x265\movie.mkv and
// svt\movie.mkv, or clip.mkv and clip.mp4): the second replaced the first's
// files. Now an export replaces none, and its files are numbered alike.
TEST(ResultsExport, AnExportIntoAFolderReplacesNoneOfAnothersFiles) {
    QTemporaryDir temporary;
    ASSERT_TRUE(temporary.isValid());
    const std::filesystem::path folder = platform::path_from_text(temporary.path().toStdString());
    const auto read = [](const std::filesystem::path& path) {
        std::ifstream file(path, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
    };
    const std::vector<BundleFile> first{{"movie - results.json", "x265"}, {"movie - VMAF.png", "x265 graph"}};
    EXPECT_EQ(write_loose_export(folder, first),
              (std::vector<std::filesystem::path>{folder / "movie - results.json", folder / "movie - VMAF.png"}));
    // Only one of the second's names is taken: both are numbered.
    const std::vector<BundleFile> second{{"movie - results.json", "svt"}, {"movie - frames.csv", "svt frames"}};
    EXPECT_EQ(write_loose_export(folder, second),
              (std::vector<std::filesystem::path>{folder / "movie - results_2.json", folder / "movie - frames_2.csv"}));
    EXPECT_EQ(read(folder / "movie - results.json"), "x265");
    EXPECT_EQ(read(folder / "movie - results_2.json"), "svt");
    EXPECT_FALSE(std::filesystem::exists(folder / "movie - frames.csv"));
}

// Several videos' export: each video's own files in a folder of its name,
// the files of all of them together beside those; a video named as another
// with more after it keeps its own, and one named as the reference (whose
// name the results and the weak segments report take) leaves them be.
// Written loose, the folders are made, and a second export into the same
// place is numbered within them.
TEST(ResultsExport, SeveralVideosFilesGoInAFolderEach) {
    const std::vector<BundleFile> files{{"a - VMAF.png", "1"},
                                        {"a - b - VMAF.png", "2"},
                                        {"All test videos - VMAF.png", "3"},
                                        {"a - results.json", "4"},
                                        {"a - frames.csv", "5"},
                                        {"a - weak segments.vmaf.segments.csv", "6"},
                                        {"a - score summary.csv", "7"}};
    const std::vector<BundleFile> foldered =
        in_video_folders(files, {QStringLiteral("a"), QStringLiteral("a - b")},
                         shared_stems(QStringLiteral("a"), score_summary_files({}, {}, QStringLiteral("a"))));
    std::vector<std::string> names;
    for (const BundleFile& file : foldered) {
        names.push_back(file.first);
    }
    EXPECT_EQ(names, (std::vector<std::string>{"a/a - VMAF.png", "a - b/a - b - VMAF.png", "All test videos - VMAF.png",
                                               "a - results.json", "a/a - frames.csv",
                                               "a - weak segments.vmaf.segments.csv", "a - score summary.csv"}));
    EXPECT_EQ(in_video_folders(files, {}, {}), files);  // one video: as they are
    // Names whose file name drops or adds at the end keep their files.
    const std::vector<BundleFile> odd = in_video_folders({{"v2. - frames.csv", ""}, {"CON - frames.csv", ""}},
                                                         {QStringLiteral("v2."), QStringLiteral("CON")}, {});
    EXPECT_EQ(odd[0].first, "v2/v2. - frames.csv");
    EXPECT_EQ(odd[1].first, "CON_/CON - frames.csv");

    QTemporaryDir temporary;
    ASSERT_TRUE(temporary.isValid());
    const std::filesystem::path folder = platform::path_from_text(temporary.path().toStdString());
    const std::vector<std::filesystem::path> first = write_loose_export(folder, foldered);
    EXPECT_EQ(first.front(), folder / "a" / "a - VMAF.png");
    EXPECT_TRUE(std::filesystem::exists(folder / "a - b" / "a - b - VMAF.png"));
    const std::vector<std::filesystem::path> second = write_loose_export(folder, foldered);
    EXPECT_EQ(second.front(), folder / "a" / "a - VMAF_2.png");
    EXPECT_EQ(second[2], folder / "All test videos - VMAF_2.png");
}

// Issue #132: a profile where every condition must hold, one on a metric the
// video was not scored with. The export leaves that one out, as the Weak
// segments dialog and vml-cli --segments saved do, and says so; it found no
// segment at all before.
TEST(ResultsExport, WeakSegmentsLeaveOutAMetricNotScored) {
    auto result = std::make_shared<ComparisonResult>();
    FrameMetricResult vmaf;
    vmaf.key = "vmaf";
    vmaf.frame = {0, 1, 2};
    vmaf.time = {0.0, 1 / 24.0, 2 / 24.0};
    vmaf.values = {95.0F, 60.0F, 95.0F};
    result->metric_results.add(vmaf);
    Settings settings;
    settings.export_items = {"weak_segments"};
    settings.export_formats = {"json"};
    SegmentRules rules{{{"vmaf", '<', 90.0}, {"cvvdp", '<', 9.0}}};
    rules.all = true;
    std::optional<WeakCondition> taken;
    std::vector<FrameFiles> frames;
    const std::vector<BundleFile> files =
        export_files(settings, {{result, QStringLiteral("a"), "a.mkv"}}, "r.mkv",
                     [] { return nlohmann::ordered_json::object(); }, rules, false, QStringLiteral("a"), frames, taken);
    EXPECT_FALSE(taken);
    ASSERT_EQ(files.size(), 1U);
    EXPECT_EQ(files[0].first, "a.vmaf.segments.json");  // as the dialog names it
    const nlohmann::ordered_json json = nlohmann::ordered_json::parse(files[0].second);
    EXPECT_EQ(json["conditions"], nlohmann::ordered_json::array({"vmaf<90"}));
    EXPECT_EQ(json["left_out"], nlohmann::ordered_json::array({"cvvdp<9"}));
    ASSERT_EQ(json["segments"].size(), 1U);
    EXPECT_EQ(json["segments"][0]["first_frame"], 1);
}

// The writer must not call the GUI for bitrate data, even when a companion
// row shares the original filename with an earlier saved comparison.
TEST(ResultsExport, DocumentsAndSummariesKeepTheirOwnBitrateReadings) {
    const auto compared = [](const char* test) {
        auto result = std::make_shared<ComparisonResult>();
        result->source = "Y:/x/ref.mkv";
        result->distorted = test;
        return result;
    };
    std::vector<ExportedRun> runs(2);
    runs[0] = {compared("Y:/x/a.mkv"), QStringLiteral("a")};
    runs[0].saved_folder = "Y:/saved/a";
    runs[1] = {compared("Y:/x/a cvvdp.mkv"), QStringLiteral("b")};
    runs[1].variant_of = "Y:/x/a.mkv";
    std::optional<VideoInfo> reference(std::in_place);
#ifdef _WIN32
    reference->path = "Y:/x/REF.mkv";  // Same reference with a different spelling.
#else
    reference->path = runs.front().result->source;
#endif
    int calls = 0;
    const BitrateLookup live = [&](const std::filesystem::path& file, bool is_reference, const ComparisonResult& result,
                                   const std::optional<std::filesystem::path>& folder) {
        ++calls;
        if (calls == 3) {
            EXPECT_EQ(&result, runs.front().result.get());
        }
        EXPECT_EQ(folder, &result == runs[0].result.get() ? runs[0].saved_folder : std::nullopt);
        EXPECT_EQ(file, is_reference ? (calls == 3 ? reference->path : result.source) : runs[0].result->distorted);
        return std::optional<BitrateStats>(BitrateStats{1.0, 1, calls});
    };
    const auto document = document_preparer(reference, runs, [] { return MachineFacts{}; }, live)({});
    EXPECT_EQ(calls, 3);
    const auto made = document();
    EXPECT_EQ(calls, 3);
    EXPECT_EQ(made.at("videos").at(0).at("bitrate").at("bytes"), 1);
    EXPECT_EQ(made.at("videos").at(1).at("bitrate").at("bytes"), 2);
    EXPECT_EQ(made.at("reference").at("bitrate").at("bytes"), 3);

    std::vector<ExportItem> items;
    for (const ExportedRun& run : runs) {
        items.push_back({{run.result, run.label, run.variant_of.value_or(run.result->distorted), {}, {},
                          run.saved_folder},
                         run.result->source});
    }
    // In a combined export the document can reuse the readings for these precise rows.
    const std::vector<BundleVideo> videos{items[0].video, items[1].video};
    const auto summary = summary_maker(std::move(items), Settings{}, live);
    EXPECT_EQ(calls, 7);
    const auto entries = summary();
    EXPECT_EQ(calls, 7);
    ASSERT_EQ(entries.size(), 2U);
    EXPECT_EQ(entries[0].test_bitrate, (BitrateStats{1.0, 1, 4}));
    EXPECT_EQ(entries[0].reference_bitrate, (BitrateStats{1.0, 1, 5}));
    EXPECT_EQ(entries[1].test_bitrate, (BitrateStats{1.0, 1, 6}));
    EXPECT_EQ(entries[1].reference_bitrate, (BitrateStats{1.0, 1, 7}));

    reference->path = runs.front().result->source;
    const auto prepare = document_preparer(reference, runs, [] { return MachineFacts{}; }, live);
    const std::vector<SummaryBitrates> rates{{entries[0].test_bitrate, entries[0].reference_bitrate},
                                             {entries[1].test_bitrate, entries[1].reference_bitrate}};
    const auto combined = prepare({videos, rates})();
    EXPECT_EQ(calls, 7);
    EXPECT_EQ(combined.at("videos").at(0).at("bitrate").at("bytes"), 4);
    EXPECT_EQ(combined.at("videos").at(1).at("bitrate").at("bytes"), 6);
    EXPECT_EQ(combined.at("reference").at("bitrate").at("bytes"), 5);
}

}  // namespace
}  // namespace vml::app
