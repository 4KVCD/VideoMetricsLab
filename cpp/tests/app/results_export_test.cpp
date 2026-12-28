// Export results (results_export.h): CVVDP's further displays are listed in
// the entry of the video they were scored for, not as videos of their own.
#include <gtest/gtest.h>

#include <QTemporaryDir>

#include <algorithm>
#include <cstddef>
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
    EXPECT_EQ(rate_encode(*encode).encode, table.encodes[0]);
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

using Names = std::vector<std::string>;
using Json = nlohmann::json;

Names file_names(const std::vector<BundleFile>& files) {
    Names names;
    for (const auto& file : files) names.push_back(file.first);
    return names;
}

BundleVideo scored_video(const std::string& label, std::vector<float> scores, const char* reference = "r.mkv") {
    auto result = std::make_shared<ComparisonResult>();
    result->source = reference;
    result->distorted = label + ".mkv";
    result->fps = 4;
    result->compared_frame_count = 4;
    result->metric_results.add(FrameMetricResult{"vmaf", {0, 1, 2, 3}, {0, 0.25, 0.5, 0.75}, std::move(scores), {}});
    return {result, QString::fromStdString(label), result->distorted};
}

// The dip moves between videos. Frame 3 of a is weak at 90 but passes the default 85.
struct ExportBatch {
    const BundleVideo a = scored_video("a", {95, 60, 80, 88});
    const BundleVideo b = scored_video("b", {97, 94, 50, 92});
    Settings settings;
    // Reusing output arguments must not carry an earlier job into this export.
    std::vector<FrameFiles> deferred{{b.result, "stale", true, true}};
    std::optional<WeakCondition> fallback = WeakCondition{"psnr", '<', 42};
    int documents = 0;

    std::vector<BundleFile> plan(const std::vector<BundleVideo>& videos, const SegmentRules& rules) {
        const bool several = videos.size() > 1;
        const auto document = [&] {
            ++documents;
            nlohmann::ordered_json rows = nlohmann::ordered_json::array();
            for (const auto& video : videos) rows.push_back({{"label", video.label.toStdString()}});
            return nlohmann::ordered_json{{"videos", std::move(rows)}};
        };
        return export_files(settings, videos, "r.mkv", document, rules, several, several ? "both" : "a",
                            deferred, fallback);
    }
};

TEST(ResultsExport, FilesAreWrittenInTheFormatsTicked) {
    const auto single = [](const std::string& format) {
        SCOPED_TRACE(format);
        ExportBatch batch;
        batch.settings.export_formats = {format};
        batch.settings.weak_segment_conditions = {"vmaf<90"};
        const auto rules = segment_profile_in_use(batch.settings).rules;
        ASSERT_FALSE(rules.conditions.empty());
        const auto files = batch.plan({batch.a}, rules);
        ASSERT_EQ(file_names(files), (Names{"a - results." + format, "a - worst frames." + format,
                                             "a.vmaf.segments." + format}));
        EXPECT_FALSE(batch.fallback);
        EXPECT_TRUE(files[1].second.empty());
        ASSERT_EQ(batch.deferred.size(), 1U);
        const auto made = made_files(files, batch.deferred);
        EXPECT_EQ(file_names(made), file_names(files));
        for (const auto& file : made) EXPECT_FALSE(file.second.empty()) << file.first;
    };
    single("json");
    single("csv");
    ExportBatch none;
    none.settings.export_formats.clear();
    none.settings.export_items = export_item_keys();
    EXPECT_EQ(exported_items(none.settings), Names{"graphs"});
    EXPECT_TRUE(none.plan({none.a}, {}).empty());
    EXPECT_TRUE(none.deferred.empty());
    EXPECT_FALSE(none.fallback);
    EXPECT_EQ(none.documents, 0);
}

// #140. Worst-frame reports fill reserved slots. Per-frame tables are appended only on write.
TEST(ResultsExport, DeferredFilesKeepTheirVideosAndOrder) {
    ExportBatch batch;
    batch.settings.export_items = {"results", "worst_frames", "frames"};
    const auto listed = batch.plan({batch.a, batch.b}, {});
    Names names{"both - results.json", "both - results.csv", "a - worst frames.json", "a - worst frames.csv",
                "b - worst frames.json", "b - worst frames.csv"};
    ASSERT_EQ(file_names(listed), names);
    for (std::size_t i = 2; i < listed.size(); ++i) EXPECT_TRUE(listed[i].second.empty()) << names[i];
    ASSERT_EQ(batch.deferred.size(), 4U);
    EXPECT_EQ(batch.documents, 1);
    EXPECT_FALSE(batch.fallback);

    const auto made = made_files(listed, batch.deferred);
    names.insert(names.end(), {"a - frames.json", "a - frames.csv", "b - frames.json", "b - frames.csv"});
    ASSERT_EQ(file_names(made), names);
    EXPECT_EQ(made[0], listed[0]);
    EXPECT_EQ(made[1], listed[1]);
    EXPECT_EQ(Json::parse(made[0].second).at("videos"), Json::parse(R"([{"label":"a"},{"label":"b"}])"));
    EXPECT_EQ(made[1].second, "\xEF\xBB\xBF" "label\r\na\r\nb\r\n");

    const auto check = [&](const BundleVideo& video, std::size_t worst_at, std::size_t frames_at,
                           int frame, double time, int score, const std::string& csv_row) {
        SCOPED_TRACE(video.label.toStdString());
        const auto& result = *video.result;
        const auto dips = static_cast<std::size_t>(batch.settings.graph_worst_frames);
        const auto worst = worst_frames_reports(result.metric_results, dips, true, true);
        EXPECT_EQ(made[worst_at].second, python_json_dumps(worst.json) + "\n");
        EXPECT_EQ(made[worst_at + 1].second, worst.csv);
        EXPECT_EQ(made[worst_at + 1].second, "metric,rank,frame,time,vmaf\r\n" + csv_row + "\r\n");
        EXPECT_EQ(made[frames_at].second, per_frame_json(result));
        EXPECT_EQ(made[frames_at + 1].second, per_frame_texts(result, true, false).csv);
        const auto table = Json::parse(made[frames_at].second);
        EXPECT_EQ(table.at("test"), video.label.toStdString() + ".mkv");
        ASSERT_EQ(table.at("rows").size(), 4U);
        const auto& row = table.at("rows").at(static_cast<std::size_t>(frame));
        EXPECT_EQ(row.at(0), frame);
        EXPECT_EQ(row.at(1), time);
        EXPECT_EQ(row.at(2), score);
    };
    check(batch.a, 2, 6, 1, 0.25, 60, "vmaf,1,1,0.25,60.0");
    check(batch.b, 4, 8, 2, 0.50, 50, "vmaf,1,2,0.5,50.0");

    batch.settings.export_items = {"frames"};
    EXPECT_TRUE(batch.plan({batch.a, batch.b}, {}).empty());
    EXPECT_EQ(batch.documents, 1);
    ASSERT_EQ(batch.deferred.size(), 2U);
    EXPECT_EQ(made_files({}, batch.deferred), std::vector<BundleFile>(made.begin() + 6, made.end()));
}

// #132 and #221. Drop an unscored metric even under AND. Fall back only when none applies.
TEST(ResultsExport, WeakSegmentsUseScoredConditionsOrOneSharedDefault) {
    const WeakCondition vmaf{"vmaf", '<', 90}, missing{"cvvdp", '<', 9};
    const auto check = [&](const char* name, SegmentRules rules, bool several, bool fallback) {
        SCOPED_TRACE(name);
        ExportBatch batch;
        batch.settings.export_items = {"weak_segments"};
        std::vector<BundleVideo> videos{batch.a};
        if (several) videos.push_back(batch.b);
        const auto files = batch.plan(videos, rules);
        EXPECT_EQ(batch.documents, 0);
        EXPECT_TRUE(batch.deferred.empty());
        EXPECT_EQ(batch.fallback ? batch.fallback->text() : "", fallback ? "vmaf<85" : "");
        const std::string stem = several ? "both - weak segments.vmaf.segments" : "a.vmaf.segments";
        ASSERT_EQ(file_names(files), (Names{stem + ".json", stem + ".csv"}));
        const auto report = Json::parse(files[0].second);
        EXPECT_EQ(report.at("conditions"), Json::array({fallback ? "vmaf<85" : "vmaf<90"}));
        const auto& first = several ? report.at("videos").at(0) : report;
        ASSERT_EQ(first.at("segments").size(), 1U);
        const auto& segment = first.at("segments").at(0);
        EXPECT_EQ(segment.at("first_frame"), 1);
        EXPECT_EQ(segment.at("last_frame"), fallback ? 2 : 3);
        EXPECT_EQ(segment.at("start_time"), 0.25);
        EXPECT_EQ(segment.at("end_time"), fallback ? 0.75 : 1.0);
        EXPECT_EQ(segment.at("metrics").at("vmaf").at("min"), 60);
        const std::string csv_a =
            fallback ? "1,2,0.25,0.75,2,60.0,80.0,70.0\r\n" : "1,3,0.25,1.0,3,60.0,88.0,76.0\r\n";
        if (!several) {
            EXPECT_TRUE(files[1].second.ends_with("\r\n" + csv_a));
            EXPECT_EQ(report.at("left_out"), Json::array({"cvvdp<9"}));
            return;
        }
        ASSERT_EQ(report.at("videos").size(), 2U);
        EXPECT_EQ(first.at("name"), "a");
        const auto& second = report.at("videos").at(1);
        EXPECT_EQ(second.at("name"), "b");
        ASSERT_EQ(second.at("segments").size(), 1U);
        EXPECT_EQ(second.at("segments").at(0).at("first_frame"), 2);
        EXPECT_EQ(second.at("segments").at(0).at("last_frame"), 2);
        EXPECT_TRUE(files[1].second.ends_with("\r\na,r.mkv," + csv_a + "b,r.mkv,2,2,0.5,0.75,1,50.0,50.0,50.0\r\n"));
    };
    check("partially scored AND", {{vmaf, missing}, true}, false, false);
    check("single fallback", {{missing}}, false, true);
    check("shared condition", {{vmaf}}, true, false);
    check("shared fallback", {{missing}}, true, true);
}

// Different references with the same basename need separate archive-level reports.
// A saved comparison with no source takes the supplied reference, retaining its own bitrate.
TEST(ResultsExport, AScoreSummaryForEachReference) {
    const char* ref = "Y:/x/refA.mkv";
    const std::vector<BundleVideo> videos{scored_video("a", {91, 92, 93, 94}, ref),
                                          scored_video("b", {81, 82, 83, 84}, "Y:/x/ref.B.mkv"),
                                          scored_video("c", {71, 72, 73, 74}, ""),
                                          scored_video("d", {61, 62, 63, 64}, "Y:/y/refA.mkv")};
    Settings settings;
    settings.export_items = {"score_summary"};
    std::vector<FrameFiles> frames;
    std::optional<WeakCondition> taken;
    const QString name = QStringLiteral("Saved Results");
    std::vector<SummaryBitrates> rates(videos.size());
    rates[2] = {BitrateStats{1.0, 1, 42}, BitrateStats{1.0, 1, 84}};
    const auto files = export_files(settings, videos, ref, {}, {}, true, name, frames, taken, rates);
    ASSERT_EQ(file_names(files), (Names{"refA - score summary.json", "refA - score summary.csv",
                                        "ref.B - score summary.json", "ref.B - score summary.csv",
                                        "refA (2) - score summary.json", "refA (2) - score summary.csv"}));
    const auto group = Json::parse(files[0].second).at("comparisons");
    EXPECT_TRUE(group.at(0).at("bitrate").at("test").is_null());
    EXPECT_EQ(group.at(1).at("bitrate").at("test").at("bytes"), 42);
    EXPECT_EQ(group.at(1).at("bitrate").at("reference").at("bytes"), 84);
    const auto check = [&](std::size_t index, const char* source, const Names& labels) {
        SCOPED_TRACE(files[index].first);
        Names found;
        const auto document = Json::parse(files[index].second);
        for (const auto& row : document.at("comparisons")) {
            EXPECT_EQ(row.at("reference"), platform::path_text(source));
            found.push_back(row.at("label").get<std::string>());
        }
        EXPECT_EQ(found, labels);
        const auto& csv = files[index + 1].second;
        EXPECT_EQ(std::count(csv.begin(), csv.end(), '\n'), static_cast<std::ptrdiff_t>(labels.size()) + 1);
        for (const auto& label : labels) EXPECT_NE(csv.find("\r\n" + label + ","), std::string::npos);
    };
    check(0, ref, {"a", "c"});
    check(2, "Y:/x/ref.B.mkv", {"b"});
    check(4, "Y:/y/refA.mkv", {"d"});
    EXPECT_EQ(in_video_folders(files, {"refA", "refA (2)", "ref.B"},
                               shared_stems(name, score_summary_files(videos, ref, name))), files);

    const auto one = export_files(settings, {videos[0], videos[2]}, ref, {}, {}, true, name, frames, taken);
    ASSERT_EQ(file_names(one), (Names{"Saved Results - score summary.json", "Saved Results - score summary.csv"}));
    EXPECT_EQ(Json::parse(one[0].second).at("comparisons").size(), 2U);
}

// Only unattempted selections hold up an export with at least one score.
TEST(ResultsExport, AMetricThatFailedHoldsNoExportBack) {
    const std::vector<std::string> ticked{"vmaf", "psnr", "vmaf_hdr"};
    const std::vector<std::string> scored{"vmaf", "psnr"};
    EXPECT_TRUE(settled_for_export(ticked, scored, {"vmaf_hdr"}));
    EXPECT_FALSE(settled_for_export(ticked, scored, {}));
    EXPECT_TRUE(settled_for_export(scored, scored, {}));
    EXPECT_FALSE(settled_for_export({"vmaf_hdr"}, {}, {"vmaf_hdr"}));
    EXPECT_FALSE(settled_for_export({}, scored, {}));
}

// #131. One collision numbers the whole batch and preserves the first export.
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
    EXPECT_EQ(read(folder / "movie - VMAF.png"), "x265 graph");
    EXPECT_EQ(read(folder / "movie - frames_2.csv"), "svt frames");
    EXPECT_FALSE(std::filesystem::exists(folder / "movie - frames.csv"));
}

// Longest label wins unless the file is a shared report.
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
    EXPECT_EQ(file_names(foldered), (Names{"a/a - VMAF.png", "a - b/a - b - VMAF.png", "All test videos - VMAF.png",
                                          "a - results.json", "a/a - frames.csv", "a - weak segments.vmaf.segments.csv",
                                          "a - score summary.csv"}));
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
