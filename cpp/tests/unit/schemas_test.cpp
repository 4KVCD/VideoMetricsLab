// Compare CLI and window exports against the public JSON schemas.
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "align.h"
#include "bitrate.h"
#include "common.h"
#include "describe.h"
#include "devices.h"
#include "inspect.h"
#include "loop.h"
#include "reference.h"
#include "report.h"
#include "saved.h"
#include "test_data.h"
#include "test_scopes.h"
#include "weak_report.h"
#include "vml/bd_rate_report.h"
#include "vml/comparison_list.h"
#include "vml/comparison_list_file.h"
#include "vml/cvvdp.h"
#include "vml/export_csv.h"
#include "vml/metrics.h"
#include "vml/platform/system.h"
#include "vml/results_summary.h"
#include "vml/run_file.h"
#include "vml/run_record.h"
#include "vml/saved_audit.h"
#include "vml/saved_relocation.h"
#include "vml/score_summary.h"
#include "vml/weak_frames.h"

namespace vml::cli {
namespace {

using Json = nlohmann::json;
using Document = nlohmann::ordered_json;
using Errors = std::vector<std::string>;

// Also inspect branches the fixtures do not exercise, so new constraints cannot go unchecked.
void unknown_keywords(const Json& schema, const std::string& at, Errors& errors) {
    static const std::set<std::string> leaves{"$schema", "$id", "title", "description", "$ref", "type",
                                               "const", "enum", "minimum", "required", "minItems", "uniqueItems"};
    if (!schema.is_object()) return;
    for (const auto& [key, rule] : schema.items()) {
        const auto path = at + "/" + key;
        if (key == "properties" || key == "$defs" || key == "anyOf") {
            for (const auto& [name, part] : rule.items()) unknown_keywords(part, path + "/" + name, errors);
        } else if (key == "items" || key == "additionalProperties") {
            unknown_keywords(rule, path, errors);
        } else if (!leaves.contains(key)) {
            errors.push_back("unsupported keyword at " + path);
        }
    }
}

bool has_type(const Json& type, const Json& value) {
    if (type.is_array()) {
        return std::ranges::any_of(type, [&](const auto& option) { return has_type(option, value); });
    }
    return type == "integer" ? value.is_number_integer() : type == value.type_name();
}

struct Validator {
    const Json& root;
    Errors& errors;

    void check(const Json& schema, const Json& value, const std::string& path) const {
        const auto fail = [&](const std::string& reason) {
            errors.push_back(path + ": " + reason + " (" + value.dump().substr(0, 80) + ")");
        };
        if (schema.is_boolean()) {
            if (!schema.get<bool>()) fail("not allowed");
            return;
        }
        if (schema.contains("$ref")) {
            const std::string ref = schema.at("$ref");
            check(root.at(Json::json_pointer(ref.substr(1))), value, path);
        }
        if (schema.contains("type") && !has_type(schema.at("type"), value)) {
            return fail("expected " + schema.at("type").dump());
        }
        if (schema.contains("const") && schema.at("const") != value) fail("expected " + schema.at("const").dump());
        if (schema.contains("enum") && std::ranges::count(schema.at("enum"), value) == 0) fail("outside enum");
        if (value.is_number() && schema.contains("minimum") && value < schema.at("minimum")) fail("below minimum");
        if (schema.contains("anyOf")) {
            const auto matches = [&](const Json& option) {
                Errors failures;
                Validator{root, failures}.check(option, value, path);
                return failures.empty();
            };
            if (!std::ranges::any_of(schema.at("anyOf"), matches)) fail("no matching alternative");
        }
        if (value.is_object()) {
            for (const auto& key : schema.value("required", Json::array())) {
                if (!value.contains(key.get<std::string>())) fail("missing " + key.dump());
            }
            for (const auto& [key, item] : value.items()) {
                if (schema.contains("properties") && schema.at("properties").contains(key)) {
                    check(schema.at("properties").at(key), item, path + "/" + key);
                } else if (schema.contains("additionalProperties")) {
                    const auto& extra = schema.at("additionalProperties");
                    check(extra, item, path + "/" + key);
                }
            }
        }
        if (value.is_array() && value.size() < schema.value("minItems", std::size_t{0})) fail("too few items");
        if (value.is_array() && schema.value("uniqueItems", false) &&
            std::set<Json>(value.begin(), value.end()).size() != value.size()) {
            fail("duplicate item");
        }
        if (value.is_array() && schema.contains("items")) {
            for (const auto& [index, item] : value.items()) check(schema.at("items"), item, path + "/" + index);
        }
    }
};

struct Schema {
    explicit Schema(const std::string& name) {
        std::ifstream file(std::filesystem::path(VML_SCHEMA_DIR) / (name + ".schema.json"));
        root = Json::parse(file);
        unknown_keywords(root, "", problems);
    }
    Json root;
    Errors problems;
};

const Json& schema_for(const std::string& name) {
    static std::map<std::string, Schema> schemas;
    const auto& schema = schemas.try_emplace(name, name).first->second;
    EXPECT_EQ(schema.problems, Errors{}) << name;
    return schema.root;
}

Errors schema_errors(const std::string& name, const Document& document) {
    const auto& root = schema_for(name);
    Errors errors;
    Validator{root, errors}.check(root, Json::parse(document.dump()), "");
    return errors;
}

void expect_errors(const Errors& actual, const Errors& expected) {
    // Keep the offending values in failure diagnostics, outside the expected messages.
    ASSERT_EQ(actual.size(), expected.size()) << testing::PrintToString(actual);
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_TRUE(actual[i].starts_with(expected[i] + " (")) << expected[i] << " vs " << actual[i];
    }
}

Document checked_json(const std::string& name, Document document) {
    EXPECT_EQ(schema_errors(name, document), Errors{}) << name;
    return document;
}

TestVideo scored_video() {
    TestVideo video;
    video.path = "a.mkv";
    video.metrics = {"vmaf", "psnr", "cvvdp"};
    ComparisonResult& result = video.result.emplace();
    result.source = "r.mkv";
    result.distorted = video.path;
    result.fps = 24.0;
    result.compared_frame_count = 3;
    result.metric_results.add(FrameMetricResult{"vmaf", {0, 1, 2}, {0.0, 1 / 24.0, 2 / 24.0}, {95, 80, 70}, {}});
    result.metric_results.add(FrameMetricResult{
        "psnr", {0, 1, 2}, {0.0, 1 / 24.0, 2 / 24.0}, {std::numeric_limits<float>::infinity(), 40, 38}, {}});
    result.metric_results.add(SequenceMetricResult{"cvvdp", 8.5, {}, {0, 2}, {0.0, 1.0}, {8.0F, 9.0F}});
    auto& facts = video.facts.emplace();
    facts.settings.metrics = video.metrics;
    facts.metrics = {{"vmaf", {metric_calculated, ""}},
                     {"psnr", {metric_calculated, ""}},
                     {"cvvdp", {metric_failed, "the GPU ran out of memory"}}};
    video.notes = {"the reference has no colour tags"};
    return video;
}

void check_summary(const ComparisonResult& result) {
    const auto saved = std::chrono::system_clock::from_time_t(1764079331);  // 2025-11-25T14:02:11Z
    const std::vector<ScoreSummaryEntry> entries{{"a", "a.mkv", "r.mkv",
                                                  score_summary(result, "", {{"vmaf", saved}}),
                                                  BitrateStats{3.0, 72, 1500000, 3999.96, 2500.0, 5600.04}}};
    const std::vector<std::string> columns{"saved", "max", "bands", "no_such_column", "min"};
    const auto json = checked_json("score-summary", score_summary_json(entries, columns));
    EXPECT_EQ(json.at("url"), "https://github.com/4KVCD/VideoMetricsLab");
    EXPECT_EQ(json.at("columns"), Document::array({"min", "max", "bands", "saved"}));
    const auto& comparison = json.at("comparisons").at(0);
    const auto& scores = comparison.at("scores");
    ASSERT_EQ(scores.size(), 3U);
    EXPECT_EQ(scores[0].at("metric"), "vmaf");
    EXPECT_EQ(scores[0].at("min"), 70.0);
    EXPECT_EQ(scores[0].at("max"), 95.0);
    EXPECT_EQ(scores[0].at("saved"), "2025-11-25T14:02:11Z");
    EXPECT_FALSE(scores[0].at("bands").empty());
    EXPECT_FALSE(scores[0].contains("median"));  // not asked for
    EXPECT_EQ(scores[1].at("metric"), "psnr");
    EXPECT_EQ(scores[1].at("max"), "inf");
    EXPECT_TRUE(scores[1].at("saved").is_null());
    EXPECT_EQ(scores[2].at("metric"), "cvvdp");
    EXPECT_EQ(comparison.at("bitrate").at("test").at("average_kbps"), 4000.0);
    EXPECT_TRUE(comparison.at("bitrate").at("reference").is_null());  // not read
    const std::string bitrate_columns =
        "Test duration (s),Test frames,Test average (kb/s),Test minimum (kb/s),Test maximum (kb/s)\r\n";
    const std::string rates = ",3.000,72,4000.0,2500.0,5600.0\r\n";
    EXPECT_EQ(score_summary_csv(entries, columns),
              "\xEF\xBB\xBF" "Comparison,Metric,Score,Min,Max,Score bands,Saved," + bitrate_columns +
              "a,VMAF v0.6.1,81.67,70.00,95.00,> 95: 0.0%; > 90: 33.3%; < 85: 66.7%; "
              "< 80: 33.3%; < 70: 0.0%,2025-11-25T14:02:11Z" + rates +
              "a,PSNR,∞,38.00,∞,> 41: 33.3%; > 38: 66.7%; < 35: 0.0%; < 34: 0.0%; < 32: 0.0%," +
              rates + "a,CVVDP,8.500,8.000,9.000,> 9.5: 0.0%; < 9: 50.0%; < 8.5: 50.0%; < 8: 0.0%; < 7: 0.0%," + rates);
    ScoreSummaryRow vmaf;
    vmaf.key = "vmaf";
    const std::vector<ScoreSummaryEntry> unscored{{"", "a.mkv", "r.mkv", {vmaf}}};
    EXPECT_EQ(score_summary_csv(unscored, {"min"}),
              "\xEF\xBB\xBF" "Comparison,Metric,Score,Min," + bitrate_columns + ",VMAF v0.6.1,,,,,,,\r\n");
}

void check_segment_stills(const ComparisonResult& result) {
    const SegmentRules rules{{WeakCondition{"vmaf", '<', 85.0}, WeakCondition{"psnr", '<', 39.0}}};
    const std::vector<StillFrame> segments = still_frames(result, "segments", 5, rules);
    ASSERT_EQ(segments.size(), 1U);  // frames 1-2, worst by VMAF, the first condition
    EXPECT_EQ(segments[0].frame, 2);
    EXPECT_EQ(segments[0].metrics, std::vector<std::string>{"vmaf"});
    EXPECT_EQ(segments[0].segment, 0);
    EXPECT_EQ(segments[0].score, 70.0);
    EXPECT_TRUE(still_frames(result, "segments", 5, SegmentRules{{WeakCondition{"vmaf", '<', 50.0}}}).empty());

    // A tie across a one-frame gap, an isolated dip and the worst frame at EOF.
    ComparisonResult clip;
    clip.fps = 1;
    clip.compared_frame_count = 10;
    clip.metric_results.add(FrameMetricResult{
        "vmaf", {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9},
        {50, std::numeric_limits<float>::quiet_NaN(), 50, 90, 90, 62, 90, 90, 60, 40}, {}});
    const SegmentRules merged{{{"vmaf", '<', 70}}, false, 1, 1};
    const auto all = still_frames(clip, "segments", 3, merged);
    ASSERT_EQ(all.size(), 3U);
    EXPECT_EQ(all[0].frame, 0);
    EXPECT_EQ(all[1].frame, 5);
    EXPECT_EQ(all[2].frame, 9);
    const auto worst = still_frames(clip, "segments", 1, merged);
    ASSERT_EQ(worst.size(), 1U);
    EXPECT_EQ(worst[0].segment, 2);
    EXPECT_EQ(worst[0].score, 40);
}

TEST(Schemas, ScoredAndUnreadVideoExports) {
    std::vector<TestVideo> videos{scored_video(), TestVideo{}};
    videos[1].path = "missing.mkv";
    videos[1].error = "it could not be read";
    auto& result = *videos[0].result;
    check_summary(result);
    check_segment_stills(result);
    result.distorted_bitrate = BitrateStats{3.0, 72, 1500000, 4000.0, 2500.0, 5600.0};
    result.source_bitrate = BitrateStats{3.0, 72, 3000000, 8000.0, 7000.0, 9000.0};
    const std::vector<StillFrame> worst = still_frames(result, "worst", 1, SegmentRules{});
    ASSERT_EQ(worst.size(), 2U);  // in frame order: CVVDP's worst second, at frame 0
    EXPECT_EQ(worst[0].frame, 0);
    EXPECT_EQ(worst[0].metrics, std::vector<std::string>{"cvvdp"});
    EXPECT_EQ(worst[1].frame, 2);  // VMAF's 70 and PSNR's 38, both frame 2: one still
    EXPECT_EQ(worst[1].metrics, (std::vector<std::string>{"vmaf", "psnr"}));
    EXPECT_EQ(worst[1].from, "worst");
    videos[0].stills = {VideoStill{worst[1], "s/ref.png", "s/test.png", "s/both.png"}};

    const SegmentRules rules{{WeakCondition{"vmaf", '<', 85.0}, WeakCondition{"ssimulacra2", '<', 70.0}}};
    Document results = results_document(VideoInfo{}, videos, summarize(videos), false);
    const std::string text = segments_text(videos, rules, 10, &results);
    checked_json("results", results);
    const auto& listed = results.at("videos");
    ASSERT_EQ(listed.size(), 2U);
    const auto& weak = listed[0].at("weak_segments");
    EXPECT_EQ(weak.at("conditions"), Document::array({"vmaf<85"}));
    EXPECT_EQ(weak.at("left_out"), Document::array({"ssimulacra2<70"}));
    EXPECT_NE(text.find("where vmaf<85"), std::string::npos) << text;
    EXPECT_EQ(text.find("ssimulacra2<70: no frame"), std::string::npos) << text;
    EXPECT_NE(text.find("ssimulacra2<70: left out, as it has no scores of its metric"), std::string::npos) << text;
    const SegmentRules none{{WeakCondition{"ssimulacra2", '<', 70.0}}};
    EXPECT_NE(segments_text(videos, none, 10).find("weak segments not evaluated: no scored frames"),
              std::string::npos);
    EXPECT_EQ(listed[0].at("stills").at(0).at("metrics"), Document::array({"vmaf", "psnr"}));
    EXPECT_EQ(results.at("reference").at("bitrate").at("average_kbps"), 8000.0);
    EXPECT_EQ(listed[0].at("bitrate").at("frames"), 72);
    EXPECT_TRUE(listed[1].at("bitrate").is_null());
    const std::string table = results_csv(results);
    const std::string headings = table.substr(0, table.find('\r'));
    EXPECT_NE(headings.find(",bitrate.average_kbps,"), std::string::npos) << headings;
    EXPECT_EQ(headings.find(",bitrate,"), std::string::npos) << headings;
    EXPECT_EQ(results.at("url"), "https://github.com/4KVCD/VideoMetricsLab");
    checked_json("results", {{"batch", {results, {{"reference", "gone.mkv"}, {"error", videos[1].error}}}}});
    EXPECT_TRUE(listed[0].at("settings").at("vmaf_model").contains("id"));

    const SegmentRules measured{{rules.conditions.front()}};
    const auto segments = weak_segments(result, measured);
    ASSERT_EQ(segments.size(), 1u);
    auto single = checked_json("segments", Document::parse(video_segments_file(result, measured, true, false).json));
    // Older exports predate the three coverage fields.
    auto legacy = single;
    for (const char* key : {"conditions_attempted", "conditions_evaluated", "frames_evaluated"}) {
        EXPECT_EQ(legacy.erase(key), 1u);
    }
    checked_json("segments", legacy);
    single.at("frames_evaluated") = "3";
    expect_errors(schema_errors("segments", single), {"/frames_evaluated: expected \"integer\""});
    auto combined = checked_json("segments-report",
                                 weak_segment_reports({{"a.mkv", "a.mkv", "r.mkv", &result}}, measured, true, false).json);
    combined.at("videos").at(0).at("conditions_evaluated") = -1;
    expect_errors(schema_errors("segments-report", combined), {"/videos/0/conditions_evaluated: below minimum"});
    const MetricResultSet& scores = result.metric_results;
    const std::optional<ScoreSamples> vmaf = score_samples(scores, "vmaf");
    ASSERT_TRUE(vmaf);
    const std::vector<WorstFrame> dips = worst_frames(*vmaf, MetricDirection::higher_is_better, 10);
    ASSERT_FALSE(dips.empty());
    checked_json("worst-frames", worst_frames_json(scores, "vmaf", dips, 10, {}));
    checked_json("worst-frames-report", worst_frames_reports(scores, 10, true, false).json);
    const auto frames = checked_json("frames", Document::parse(per_frame_json(result)));
    const auto& rows = frames.at("rows");
    ASSERT_EQ(rows.size(), 3U);
    EXPECT_EQ(rows[0].at(4), "inf");  // PSNR of the identical frame
    EXPECT_EQ(rows[2], Document::array({2, 0.083333, 70, nullptr, 38, nullptr, nullptr, nullptr, nullptr,
                                        nullptr, 9, 8.5}));

    checked_json("bitrate", bitrate_json({{videos[1].path, {}, {}, videos[1].error}}));
}

TEST(Schemas, DisplayScoresAndGateChecksKeepTheirTypes) {
    // Recreate the five-frame partial hit: CVVDP saved for an HDR monitor, PSNR freshly calculated.
    std::vector<TestVideo> videos(1);
    auto& video = videos.front();
    video.path = "test.mkv";
    video.display = std::string(hdr_cvvdp_preset);
    video.metrics = {"psnr", "cvvdp"};
    auto& facts = video.facts.emplace();
    facts.settings.metrics = video.metrics;
    facts.metrics = {{"psnr", {metric_calculated, ""}}, {"cvvdp", {metric_saved, ""}}};
    const auto preset = cvvdp_preset_named(video.display, "");
    ASSERT_TRUE(preset);
    MetricProvenance made;
    made.compute_backend = "gpu";
    const auto parameters = preset->settings.parameters();
    for (const auto& [name, value] : parameters.items()) made.parameters[name] = value.dump();
    auto& result = video.result.emplace();
    result.source = "ref.mkv";
    result.distorted = video.path;
    result.fps = 30;
    result.compared_frame_count = 5;
    result.metric_results.add(FrameMetricResult{"psnr", {0, 1, 2, 3, 4}, {0, .033, .067, .1, .133},
                                                {41, 40, 39, 40, 41}, {}});
    result.metric_results.add(SequenceMetricResult{"cvvdp", 9.453356742858887, made, {0}, {0.0}, {9.453357F}});
    const auto summaries = summarize(videos);
    auto single = results_document(VideoInfo{}, videos, summaries, false);
    auto& first = single.at("videos").at(0);
    EXPECT_EQ(first.at("from_saved_scores"), false);
    EXPECT_EQ(first.at("cvvdp_displays").at(0).at("from_saved_scores"), true);
    // Retained format-2 gate from before condition counts. A new optional key must also be accepted.
    first["gate"] = Document::parse(R"({"passed":true,"checks":[{"rule":"no weak segments","value":0.0,"passed":true}]})");
    first.at("cvvdp_displays").at(0)["future_field"] = 1;
    const std::string schema_name = "results";
    checked_json(schema_name, single);

    auto& other = video.other_displays.emplace_back();
    other.display = std::string(sdr_cvvdp_preset);
    other.for_display_only = true;
    other.error = "Display unavailable";
    other.error_code = "no_gpu";
    video.not_applicable = {{"vmaf_hdr", {metric_not_applicable, "HDR VMAF requires PQ", ""}}};
    const auto evaluation = evaluate_segments(result, SegmentRules{{{"vmaf_hdr", '<', 95}}});
    video.checks = gate_checks(gate_video(video), summaries.front(), read_gate_rules("cvvdp>=10,vmaf_hdr>=95"),
                               &evaluation);
    ASSERT_EQ(video.checks.size(), 3U);
    video.checks.front().display = video.display;
    const auto multi = checked_json(schema_name, results_document(VideoInfo{}, videos, summaries, false));
    const auto& entry = multi.at("videos").at(0);
    EXPECT_EQ(entry.at("status"), "partial");
    EXPECT_TRUE(entry.at("cvvdp_displays").at(1).at("score").is_null());
    const auto& checks = entry.at("gate").at("checks");
    ASSERT_EQ(checks.size(), 3U);
    EXPECT_EQ(checks.at(0).at("passed"), false);
    EXPECT_TRUE(checks.at(1).at("passed").is_null());
    EXPECT_TRUE(checks.at(2).at("passed").is_null());

    // Change one known field at a time in the valid export. at() also requires it to be present.
    const auto& schema = schema_for(schema_name);
    const auto original = Json::parse(multi.dump());
    const auto reject = [&](const char* path, const Json& replacement) {
        SCOPED_TRACE(path);
        auto wrong = original;
        wrong.at("videos").at(0).at(Json::json_pointer(path)) = replacement;
        Errors errors;
        Validator{schema, errors}.check(schema, wrong, "");
        expect_errors(errors, {": no matching alternative"});
    };
    reject("/cvvdp_display", 1);
    reject("/cvvdp_displays/0/from_saved_scores", "true");
    reject("/cvvdp_displays/0/display_parameters/display/hdr", "yes");
    reject("/cvvdp_displays/0/cvvdp/per_second/min", "9.45");
    reject("/cvvdp_displays/1/score", false);
    reject("/cvvdp_displays/1/error_code", 5);
    reject("/gate/passed", nullptr);
    reject("/gate/checks/0/display", false);
    reject("/gate/checks/0/value", "ten");
    reject("/gate/checks/1/passed", "skipped");
    reject("/gate/checks/2/conditions_attempted", -1);
    reject("/gate/checks/2/left_out/0", 1);

    other.error.clear();
    const auto cancelled = checked_json(schema_name, results_document(VideoInfo{}, videos, summaries, true));
    EXPECT_EQ(cancelled.at("videos").at(0).at("status"), "cancelled");
}

TEST(Schemas, DeviceRoutesAndInspectionResults) {
    auto description = describe_json();
    checked_json("describe", description);
    auto& group = description.at("metric_groups").at("fast");
    group = Document::array({"psnr", "psnr"});
    expect_errors(schema_errors("describe", description), {"/metric_groups/fast: duplicate item"});
    group.clear();
    expect_errors(schema_errors("describe", description), {"/metric_groups/fast: too few items"});
    auto missing = checked_json("devices", devices_json(DeviceFindings{}, {"NVIDIA GeForce RTX 5090"}));
    EXPECT_TRUE(missing.at("metrics").at("cvvdp").at("on").is_null());
    missing["format"] = "devices-2";
    missing["metrics"].erase("vmaf");
    expect_errors(schema_errors("devices", missing), {"/format: expected \"devices-1\"", "/metrics: missing \"vmaf\""});

    DeviceFindings found;
    found.cpu_metrics_in_app = true;
    found.libvmaf_fast_version = "1.2.3";
    found.vmaf.device = 1;
    ASSERT_FALSE(metrics().empty());
    for (const GpuApi api : {GpuApi::vulkan, GpuApi::cuda, GpuApi::none}) {
        SCOPED_TRACE(static_cast<int>(api));
        found.vmaf.backend = api;
        const auto json = checked_json("devices", devices_json(found, {}));
        const auto& routes = json.at("metrics");
        for (const auto& metric : metrics()) {
            EXPECT_EQ(routes.contains(std::string(metric.key)), !metric.is_plane()) << metric.key;
        }
        for (const char* key : {"vmaf_hdr", "psnr", "ssim", "xpsnr", "psnr_yuv", "psnr_yuv_mse", "ssim_yuv",
                                "ms_ssim", "ms_ssim_yuv", "psnr_hvs", "cambi", "ciede2000", "vmaf_yuv"}) {
            EXPECT_EQ(routes.at(key).at("on"), api == GpuApi::vulkan ? "gpu" : "cpu") << key;
        }
        const std::vector<std::string> lines = device_lines(found);
        const std::string on_the_engine =
            "HDR VMAF, PSNR YUV avg. dB, PSNR YUV, SSIM YUV, MS-SSIM, MS-SSIM YUV, PSNR-HVS-M, "
            "CAMBI (CPU with some of its options), CIEDE2000, "
            "VMAF YUV (its U and V on the CPU above 10 bits or with a model file): GPU (Vulkan, GPU 1)";
        EXPECT_EQ(std::ranges::count(lines, on_the_engine), api == GpuApi::vulkan ? 1 : 0);
        const auto mentions_xpsnr = [](const auto& line) { return line.find("XPSNR") != std::string::npos; };
        EXPECT_EQ(std::ranges::count_if(lines, mentions_xpsnr), 1);
    }
    found.vmaf.backend = GpuApi::vulkan;
    found.cpu_metrics_in_app = false;
    const auto json = checked_json("devices", devices_json(found, {}));
    for (const char* key : {"psnr", "ssim", "xpsnr"}) {
        const auto& route = json.at("metrics").at(key);
        EXPECT_EQ(route.at("on"), "cpu") << key;
        EXPECT_EQ(route.at("detail"), "FFmpeg") << key;
    }
    EXPECT_TRUE(json.at("metrics").at("ms_ssim").at("on").is_null());

    VideoInfo info;
    info.codec_name = "hevc";
    info.field_order = "tt";
    info.color_transfer = "smpte2084";
    const std::vector<ListedKeyframe> keys{{0.0, "idr"}, {std::nullopt, "cra"}};
    auto facts = checked_json("inspect", inspect_json({
        {"a.mkv", info, true, keys, {}, {}},
        {"missing.mkv", {}, {}, {}, "it could not be read", "unreadable"},
        {"a.264", VideoInfo{}, {}, {}, {}, {}},
    }));
    auto& inspected = facts.at("videos");
    ASSERT_EQ(inspected.size(), 3U);
    EXPECT_EQ(inspected[0].at("interlaced"), true);
    EXPECT_EQ(inspected[0].at("hdr"), "pq");
    EXPECT_EQ(Json(inspected[0].at("keyframes")),
              Json::array({{{"time", 0}, {"kind", "idr"}}, {{"time", nullptr}, {"kind", "cra"}}}));
    EXPECT_TRUE(inspected[2].at("keyframes").is_null());
    inspected[2] = {{"path", "a.264"}};
    expect_errors(schema_errors("inspect", facts), {"/videos/2: no matching alternative"});
}

TEST(Schemas, RateComparisonsAndTargets) {
    const RateTable anchor = read_rate_table("sequence,kbps,vmaf\ns,1000,80\ns,2000,85\ns,4000,90\ns,8000,94\n", "a");
    const RateTable test = read_rate_table("sequence,kbps,vmaf\ns,900,80\ns,1800,85\ns,3600,90\ns,7200,94\n", "t");
    checked_json("bdrate", bd_rate_json(bd_rate_report(anchor, test, BdRateOptions{}), "a", "t", "a", "t"));
    const auto table = read_rate_table("sequence,kbps,vmaf,crf\npark,1000,90,30\npark,2000,94,26\n"
                                       "park,4000,97,22\npark,3000,,24\ntree,900,91,x\n", "x264.csv");
    TargetArguments arguments;
    arguments.scores = {"x264.csv"};
    arguments.metric = "vmaf";
    arguments.value = 95;
    const TargetAnswers rate = target_answers(arguments, table);
    EXPECT_EQ(rate.sequences, 2U);
    EXPECT_FALSE(rate.all_answered);  // tree has one encode
    const auto& sequences = rate.document.at("sequences");
    ASSERT_EQ(sequences.size(), 2U);
    EXPECT_EQ(sequences[0].at("encodes"), 3);  // the one without a score left out, with a warning
    const auto kbps = sequences[0].at("setting").get<double>();
    EXPECT_GT(kbps, 2000);
    EXPECT_LT(kbps, 4000);
    EXPECT_EQ(sequences[1].at("why_code"), "too_few_encodes");
    EXPECT_EQ(rate.warnings.size(), 1U);
    checked_json("target", rate.document);

    arguments.by = "crf";
    arguments.sequence = "park";
    const TargetAnswers crf = target_answers(arguments, table);
    EXPECT_EQ(crf.sequences, 1U);
    EXPECT_TRUE(crf.all_answered);
    const double setting = crf.document.at("sequences").at(0).at("setting").get<double>();
    EXPECT_GT(setting, 22);
    EXPECT_LT(setting, 26);
    checked_json("target", crf.document);
}

Document written_answer(const std::string& command, const std::filesystem::path& path) {
    return checked_json(command, Document::parse(read_whole_file(path)));
}

TEST(Schemas, TargetCombinesFilesAndReportsIncompleteSequences) {
    using platform::path_text;
    const test::Folder folder;
    // Neither file alone brackets 95. Halfway between the scores means the
    // geometric mean of the bitrates and the arithmetic mean of the CRFs.
    const auto low = path_text(folder.write("low.csv", "sequence,kbps,vmaf,crf\npark,1000,90,30\ntree,800,91,31\n"));
    const std::string high_csv = "sequence,kbps,vmaf,crf\npark,4000,100,20\n";
    const auto high = path_text(folder.write("high.csv", high_csv));
    const auto run = [&](const std::string& second, const std::string& output, std::vector<std::string> options) {
        std::vector<std::string> args{"target", "--scores", low, "--scores", second, "--value", "95",
                                      "--json", path_text(folder / output)};
        args.insert(args.end(), options.begin(), options.end());
        return target(parse_arguments(args).target);
    };
    ASSERT_EQ(run(high, "both.json", {"--metric", "vmaf"}), exit_failed);
    const auto both = written_answer("target", folder / "both.json").at("sequences");
    ASSERT_EQ(both.size(), 2U);
    EXPECT_EQ(both.at(0).at("sequence"), "park");
    EXPECT_NEAR(both.at(0).at("setting").get<double>(), 2000.0, 1e-8);
    EXPECT_EQ(both.at(1).at("sequence"), "tree");
    EXPECT_EQ(both.at(1).at("why_code"), "too_few_encodes");

    ASSERT_EQ(run(high, "crf.json", {"--metric", "vmaf", "--sequence", "park", "--by", "crf"}), exit_ok);
    const auto park = written_answer("target", folder / "crf.json").at("sequences");
    ASSERT_EQ(park.size(), 1U);
    EXPECT_DOUBLE_EQ(park.at(0).at("setting").get<double>(), 25.0);

    ASSERT_EQ(run(path_text(folder / "missing.csv"), "missing.json", {"--metric", "vmaf"}), exit_input);
    const auto missing = written_answer("target", folder / "missing.json");
    EXPECT_EQ(missing.at("error_code"), "rates_unreadable");
    EXPECT_NE(missing.at("error").get<std::string>().find("missing.csv"), std::string::npos);
    ASSERT_EQ(run(high, "metric.json", {"--metric", "psnr"}), exit_input);
    EXPECT_EQ(written_answer("target", folder / "metric.json").at("error_code"), "no_metric_scores");
    ASSERT_EQ(run(high, "sequence.json", {"--metric", "vmaf", "--sequence", "absent"}), exit_input);
    EXPECT_EQ(written_answer("target", folder / "sequence.json").at("error_code"), "no_sequence");
    EXPECT_EQ(run(high, "unknown.json", {"--metric", "vmaf", "--by", "absent"}), exit_usage);
    EXPECT_FALSE(std::filesystem::exists(folder / "unknown.json"));
    EXPECT_EQ(run(high, "high.csv", {"--metric", "vmaf"}), exit_usage);
    EXPECT_EQ(read_whole_file(folder / "high.csv"), high_csv);
}

TEST(Schemas, ComparisonListsAndAlignment) {
    auto reference = test::video(1920, 1080, "r.mkv");
    ComparisonEntry entry;
    entry.path = "a.mkv";
    entry.metrics = {"psnr", "cvvdp"};
    entry.with_film_grain = false;
    ComparisonList list{reference.path, std::nullopt, true, {entry}};
    CvvdpDisplay tv;
    tv.diagonal_inches = 65;
    list.entries.push_back(cvvdp_display_entry(entry, "TV", tv).value());
    ComparisonEntry base = entry;
    base.path = reference.path;
    list.entries.push_back(resolution_test_entry(base, reference, 1280, "lanczos").entry);
    auto& frames = list.entries.emplace_back(entry);
    frames.path = "b.mkv";
    frames.options.leads.test = 36;
    auto& seconds = list.entries.emplace_back(entry);
    seconds.path = "c.mkv";
    seconds.options.source_lead_near = 480.5;
    const auto document = checked_json("comparison-list", comparison_list_json(list));
    const auto& entries = document.at("entries");
    ASSERT_EQ(entries.size(), 5U);
    EXPECT_EQ(entries.at(3).at("video"), "b.mkv");
    EXPECT_EQ(entries.at(3).at("start_offset_frames").at("test"), 36);
    EXPECT_EQ(entries.at(4).at("video"), "c.mkv");
    EXPECT_EQ(entries.at(4).at("start_offset_seconds").at("source"), 480.5);

    Alignment alignment;
    alignment.outcome = Alignment::Outcome::aligned;
    alignment.fps = 24;
    alignment.reference_frames = 1872;
    alignment.test_frames = 1848;
    alignment.reference_counted = alignment.test_counted = true;
    alignment.common_frames = 1848;
    alignment.windows = {{"start", 0, 480, 0, 1200, -720, 720, WindowMatch::Verdict::trusted, 0, 1.0}};
    alignment.checks = {{"start", 0, 216, 48, 39.5, 24.4, std::nullopt, true}};
    reference.fps = 24;
    reference.duration = 78;
    VideoInfo test = reference;
    test.path = "a.mkv";
    test.duration = 77;
    PairAlignment found{alignment, true, ComparedRange{0, 1848, RangeUnit::frames}, alignment_message(alignment),
                        Leads{}};
    const auto lined_up = checked_json("align", align_document(reference, test, CropMode::automatic, found));
    EXPECT_EQ(lined_up.at("common_range_frames"), Document::array({0, 1848}));
    EXPECT_EQ(lined_up.at("alignment").at("from_saved"), true);
    alignment.outcome = Alignment::Outcome::drift;
    alignment.end_offset = -12;
    alignment.drift_between = std::pair(672LL, 1272LL);
    alignment.common_frames = 0;
    const PairAlignment drifting{alignment, false, std::nullopt, "", Leads{}};
    const auto drift = checked_json("align", align_document(reference, test, CropMode::none, drifting));
    EXPECT_TRUE(drift.at("common_range_frames").is_null());

    std::vector<TestVideo> videos{scored_video()};
    videos[0].alignment = alignment_json(found.alignment);
    videos[0].alignment["from_saved"] = false;
    const auto results = checked_json("results", results_document(reference, videos, summarize(videos), false));
    EXPECT_EQ(results.at("videos").at(0).at("alignment").at("outcome"), "aligned");
}

void check_saved_presets() {
    std::vector<std::string> notes;
    const auto message = [&notes](const std::string& text) { notes.push_back(text); };
    OutputArguments wrong;
    wrong.segments_saved = true;
    wrong.segments_preset = "no-such-preset";
    EXPECT_THROW(take_saved_segments_of_scores(wrong, Settings{}, {"vmaf"}, message), UsageError);

    Settings settings;
    settings.weak_segment_conditions = {"ssimulacra2<70"};
    OutputArguments output;
    output.segments_saved = true;
    take_saved_segments_of_scores(output, settings, {"vmaf"}, message);
    ASSERT_EQ(output.segments.size(), 1U);
    EXPECT_EQ(output.segments[0].key, "vmaf");
    ASSERT_EQ(notes.size(), 2U);
    EXPECT_NE(notes[0].find("ssimulacra2<70 is left out"), std::string::npos) << notes[0];
    EXPECT_NE(notes[1].find("weak segments use vmaf<85, Worst Frames' default: the profile has no condition on the "
                            "metrics scored"),
              std::string::npos)
        << notes[1];
}

TEST(Schemas, DiffReadsBothRunsInOrderAndProtectsItsInputs) {
    using platform::path_text;
    check_saved_presets();
    const test::Folder folder;
    const auto before = *scored_video().result;
    auto after = before;
    after.distorted = "b.mkv";
    after.metric_results.remove("cvvdp");
    after.metric_results.add(FrameMetricResult{"ssim", {0}, {0.0}, {0.9F}, {}});
    after.metric_results.add(FrameMetricResult{"vmaf", {0, 1, 2}, {0.0, 1 / 24.0, 2 / 24.0}, {75, 90, 90}, {}});
    const auto old_file = folder / "a.metrics.json";
    const auto new_file = folder / "b.metrics.json";
    save_run(before, old_file, "a");
    save_run(after, new_file, "b");
    const auto run = [&](const std::filesystem::path& newer, const std::filesystem::path& output,
                         const std::string& segments = "vmaf<85") {
        const auto args = parse_arguments({"diff", path_text(old_file), path_text(newer), "--segments", segments,
                                           "--json", path_text(output), "--no-settings", "-q"});
        return diff(args.saved, Settings{});
    };

    ASSERT_EQ(run(new_file, folder / "diff.json"), exit_ok);
    const auto document = written_answer("diff", folder / "diff.json");
    EXPECT_EQ(document.at("only_old"), Document::array({"cvvdp"}));
    EXPECT_EQ(document.at("only_new"), Document::array({"ssim"}));
    const auto& median = document.at("metrics").at("vmaf").at("stats").at("median");
    EXPECT_EQ(median.at("old"), 80);
    EXPECT_EQ(median.at("new"), 90);
    EXPECT_EQ(median.at("change"), 10);
    const auto& segments = document.at("segments");
    EXPECT_EQ(segments.at("fixed"), Document::array({0}));
    EXPECT_EQ(segments.at("appeared"), Document::array({0}));
    const auto& fixed = segments.at("old").at("segments").at(0);
    EXPECT_EQ(fixed.at("first_frame"), 1);
    EXPECT_EQ(fixed.at("last_frame"), 2);
    const auto& appeared = segments.at("new").at("segments").at(0);
    EXPECT_EQ(appeared.at("first_frame"), 0);
    EXPECT_EQ(appeared.at("last_frame"), 0);

    ASSERT_EQ(run(folder / "missing.metrics.json", folder / "missing.json"), exit_input);
    const auto missing = written_answer("diff", folder / "missing.json");
    EXPECT_EQ(missing.at("error_code"), "run_unreadable");
    EXPECT_NE(missing.at("error").get<std::string>().find("missing.metrics.json"), std::string::npos);
    const auto refused = [&](const char* condition, const char* output, const char* why) {
        const auto error = test::rejection<UsageError>([&] { run(new_file, folder / output, condition); });
        EXPECT_NE(error.find(why), std::string::npos) << error;
        EXPECT_FALSE(std::filesystem::exists(folder / output));
    };
    refused("preset:no-such-preset", "preset.json", "preset:no-such-preset");
    refused("xpsnr<30", "unscored.json", "xpsnr is not one of the metrics compared");
    const auto original = read_whole_file(new_file);
    EXPECT_EQ(run(new_file, new_file), exit_usage);
    EXPECT_EQ(read_whole_file(new_file), original);
}

TEST(Schemas, DiffsDistinguishFixedFromUnverifiedSegments) {
    const auto segment = [](int first, int last) { return WeakSegment{first, last, 0, 0, {}, {}}; };
    const SegmentMatch match = match_segments({segment(0, 3), segment(10, 12), segment(20, 22)},
                                              {segment(2, 11), segment(30, 31), segment(12, 14)});
    EXPECT_EQ(match.fixed, std::vector<std::size_t>{2});
    ASSERT_EQ(match.remaining.size(), 1U);
    EXPECT_EQ(match.remaining[0].old_segments, (std::vector<std::size_t>{0, 1}));
    EXPECT_EQ(match.remaining[0].new_segments, (std::vector<std::size_t>{0, 2}));
    EXPECT_EQ(match.appeared, std::vector<std::size_t>{1});

    const ComparisonResult before = *scored_video().result;
    ComparisonResult after = before;
    const SegmentRules rules{{WeakCondition{"vmaf", '<', 85.0}}};
    const auto compare = [&] {
        return checked_json("diff", diff_json(before, "a.metrics.json", after, "3fa9c1", rules));
    };
    after.distorted = "b.mkv";
    after.metric_results.add(FrameMetricResult{"vmaf", {0, 1, 2}, {0.0, 1 / 24.0, 2 / 24.0}, {95, 90, 70}, {}});
    const auto document = compare();
    const auto& stats = document.at("metrics").at("vmaf").at("stats");
    EXPECT_DOUBLE_EQ(stats.at("min").at("change").get<double>(), 0.0);
    EXPECT_DOUBLE_EQ(stats.at("median").at("change").get<double>(), 10.0);
    EXPECT_TRUE(document.at("metrics").at("psnr").at("stats").at("max").at("change").is_null());  // inf to inf
    EXPECT_EQ(document.at("segments").at("remaining").at(0).at("old"), Document::array({0}));
    EXPECT_EQ(document.at("segments").at("new").at("segments").at(0).at("first_frame"), 2);
    EXPECT_TRUE(checked_json("diff", diff_json(before, "a", after, "b", {})).at("segments").is_null());

    after.metric_results.add(FrameMetricResult{"vmaf", {3, 4}, {3 / 24.0, 4 / 24.0}, {70, 95}, {}});
    const auto disjoint = compare();
    const Json samples = disjoint.at("metrics").at("vmaf").at("samples");
    EXPECT_EQ(samples, Json({{"old", 3}, {"new", 2}, {"shared", 0}}));
    const auto& segments = disjoint.at("segments");
    EXPECT_TRUE(segments.at("fixed").empty());
    EXPECT_TRUE(segments.at("appeared").empty());
    EXPECT_EQ(segments.at("unverified_old"), Document::array({0}));
    EXPECT_EQ(segments.at("unverified_new"), Document::array({0}));
    after.metric_results.add(FrameMetricResult{"vmaf", {0, 2}, {0.0, 2 / 24.0}, {95, 95}, {}});
    const auto sparse = compare();
    EXPECT_TRUE(sparse.at("segments").at("fixed").empty());
    EXPECT_EQ(sparse.at("segments").at("unverified_old"), Document::array({0}));
    EXPECT_EQ(sparse.at("metrics").at("vmaf").at("samples").at("shared"), 2);
}

void check_relocations() {
    using enum RelocationCheck;
    std::vector<PlannedRelocation> plan;
    for (auto check : {same_file, not_found, different_file, not_recorded, written_since, follows_reference}) {
        auto& item = plan.emplace_back();
        item.folder = std::filesystem::path("cache/v2") / std::string(64, 'a');
        item.label = "t.mkv";
        item.test = {true, "Y:/old/t.mkv", "Y:/new/t.mkv", check, ""};
        if (check != follows_reference) item.reference = {true, "Y:/old/r.mkv", "Y:/new/r.mkv", check, ""};
    }
    EXPECT_STREQ(relocation_check_text(static_cast<RelocationCheck>(plan.size())), "");  // first unknown check
    std::vector<RelocationResult> results(plan.size(), RelocationResult::not_verified);
    results.front() = RelocationResult::rewritten;
    results.back() = RelocationResult::not_written;
    const auto report = checked_json("saved-relocate", saved_relocate_json("Y:/old", "Y:/new", false, plan, results));
    const auto& rows = report.at("comparisons");
    ASSERT_EQ(rows.size(), 6U);
    auto labels = Document::array();
    for (const auto& row : rows) labels.push_back(row.at("test").at("check"));
    EXPECT_EQ(labels, Document::array({"same file", "not found", "another file", "not recorded", "written since",
                                       "follows the reference"}));
    EXPECT_EQ(rows[0].at("rewritten"), true);
    EXPECT_EQ(rows[1].at("rewritten"), false);
    EXPECT_TRUE(rows.back().at("reference").is_null());
    EXPECT_EQ(rows.back().at("verified"), true);  // verification passed, writing failed
    EXPECT_EQ(rows.back().at("rewritten"), false);
}

void check_audit() {
    const SavedArguments read =
        parse_arguments({"saved", "audit", "--report", "card", "-m", "vmaf,psnr", "--csv", "out"}).saved;
    EXPECT_EQ(read.action, "audit");
    EXPECT_EQ(read.report, "card");
    EXPECT_EQ(read.metrics, (std::vector<std::string>{"vmaf", "psnr"}));

    SavedAudit audit;
    auto& health = audit.health.emplace_back();
    health.id = std::string(64, 'a');
    health.test = "Y:/vml-test/clips/crf30.mkv";
    health.reference = "Y:/vml-test/clips/reference.mkv";
    health.format_version = 2;
    health.older_format = {"psnr"};
    health.test_file = AuditFile::stale;
    health.duplicates = {std::string(64, 'b')};
    health.builds = {"3.1 (0123456789ab)"};
    health.partial = "range 0-30 s";
    health.rescore = AuditEstimate{12.5, {"ssimulacra2"}};
    auto& card = audit.card.emplace_back();
    card.id = health.id;
    card.scores = {{"vmaf", 93.5, 81.25}, {"cvvdp", 9.1, std::nullopt}};
    card.weak_segments = 2;
    card.weak_frames = 40;
    card.weak_rules = "vmaf<85";
    card.missing = {"ssim"};
    const auto both = checked_json("saved-audit", saved_audit_json(audit, AuditReport::both));
    EXPECT_EQ(both.at("health").at(0).at("rescore").at("seconds"), 12.5);
    EXPECT_TRUE(both.at("card").at(0).at("fill").at("seconds").is_null());
    const auto check_section = [&](AuditReport report, const char* included, const char* omitted) {
        SCOPED_TRACE(included);
        const auto section = checked_json("saved-audit", saved_audit_json(audit, report));
        EXPECT_EQ(section.at(included), both.at(included));
        EXPECT_FALSE(section.contains(omitted));
    };
    check_section(AuditReport::health, "health", "card");
    check_section(AuditReport::card, "card", "health");
    const std::string csv = saved_audit_csv(audit, AuditReport::both);
    EXPECT_NE(csv.find("Health Report\r\nID,"), std::string::npos);
    EXPECT_NE(csv.find("\r\n\r\nReport Card\r\nID,"), std::string::npos);
    EXPECT_NE(csv.find("0:00:13 + unknown (SSIMULACRA2)"), std::string::npos);
    EXPECT_NE(csv.find("2, 40 frames (vmaf<85)"), std::string::npos);
    EXPECT_EQ(saved_audit_csv(audit, AuditReport::card).find("Health Report"), std::string::npos);
}

TEST(Schemas, SavedListLookupRelocationAndAudit) {
#ifdef _WIN32
    const std::string clips = "Y:/clips/";
    const std::string other_case = "Y:/clips/A.mkv";
#else
    const std::string clips = "/clips/";
    const std::string other_case = "/clips/a.mkv";
#endif
    const auto comparison = [&clips](const std::string& id, const std::string& test) {
        SavedComparison saved;
        saved.folder = std::filesystem::path(clips + "cache/v2") / id;
        saved.source = clips + "reference.mkv";
        saved.distorted = clips + test;
        saved.bytes = 4096;
        saved.scores = {SavedScoreFile{saved.folder / "vmaf_1.npz", "vmaf", {}, 4096}};
        return saved;
    };
    const std::vector<SavedComparison> all{comparison(std::string(64, 'a'), "a.mkv"),
                                           comparison("ab" + std::string(62, 'c'), "b.mkv"),
                                           comparison(std::string(64, 'd'), "a.mkv")};
    EXPECT_EQ(saved_named(all, "AAAAAA", 6), std::vector<const SavedComparison*>{&all[0]});  // any case
    EXPECT_EQ(saved_named(all, "abcccc", 6), std::vector<const SavedComparison*>{&all[1]});
    EXPECT_TRUE(saved_named(all, "eeeeee", 6).empty());
    EXPECT_THROW(saved_named(all, "aaa", 6), UsageError);          // too short, and no path
    EXPECT_THROW(saved_named(all, "aaaaaaaaa", 12), UsageError);   // delete's 12
    EXPECT_EQ(saved_named(all, other_case, 6),                     // every comparison of that video
              (std::vector<const SavedComparison*>{&all[0], &all[2]}));
    EXPECT_THROW(saved_named(all, other_case, 12, true), UsageError);  // delete takes IDs only

    const auto listed = checked_json("saved-list", saved_list_json({&all[0], &all[1]}));
    const auto& rows = listed.at("comparisons");
    ASSERT_EQ(rows.size(), 2U);
    EXPECT_EQ(rows[1].at("id"), all[1].folder.filename().string());
    EXPECT_EQ(rows[0].at("metrics"), Document::array({"vmaf"}));
    SavedComparison newer = comparison(std::string(64, 'e'), "e.mkv");
    newer.scores.push_back(SavedScoreFile{newer.folder / "futuremetric_1.npz", "futuremetric", {}, 4096});
    const auto text = saved_list_text({&all[0], &newer});
    EXPECT_NE(text.find("futuremetric"), std::string::npos) << text;
    check_relocations();
    check_audit();
}

}  // namespace
}  // namespace vml::cli
