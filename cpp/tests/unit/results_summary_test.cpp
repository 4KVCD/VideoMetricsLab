// The results' summary (issue #8): the share of frames in each of a
// metric's bands, CVVDP's seconds' statistics, and the CSV's columns, one
// for each value any video has, in the order they first come.
#include "vml/results_summary.h"

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "vml/csv_rows.h"
#include "vml/metrics.h"
#include "vml/results_document.h"

namespace vml {
namespace {

TEST(ResultsSummary, ReplacingASeriesLeavesThePreviousGraphsScoresIntact) {
    MetricResultSet live;
    EXPECT_FALSE(live.summary("vmaf").score);
    live.add(FrameMetricResult{"vmaf", {0, 1}, {0.0, 0.1}, {90, 94}, {}});
    live.add(SequenceMetricResult{"cvvdp", 8.5, {}, {0, 1}, {0.0, 1.0}, {7, 8}});
    EXPECT_EQ(live.summary("vmaf").score, 92.0);
    const auto graph = live;
    live.add(FrameMetricResult{"vmaf", {0}, {0.0}, {70}, {}});
    live.remove("cvvdp");
    EXPECT_FALSE(live.summary("cvvdp").score);
    EXPECT_EQ(live.summary("vmaf").score, 70.0);
    EXPECT_EQ(graph.summary("vmaf").score, 92.0);
    EXPECT_EQ(graph.summary("cvvdp").score, 8.5);
}

TEST(ResultsSummary, HasTheBandsAndSecondsAndCsvColumnsOfEveryVideo) {
    ComparisonResult result;
    result.compared_frame_count = 4;
    result.metric_results.add(FrameMetricResult{"vmaf", {0, 1, 2, 3}, {0.0, 0.1, 0.2, 0.3}, {96, 92, 80, 60}, {}});
    result.metric_results.add(SequenceMetricResult{"cvvdp", 8.5, {}, {0, 2}, {0.0, 1.0}, {8.0f, 9.0f}});

    const nlohmann::ordered_json vmaf = *metric_summary(result, "vmaf");
    EXPECT_EQ(vmaf.at("score"), 82.0);
    EXPECT_EQ(vmaf.at("frames"), 4);
    EXPECT_EQ(vmaf.at("percent_of_frames"),
              (nlohmann::ordered_json{{"> 95", 25.0}, {"> 90", 50.0}, {"> 85", 50.0},
                                      {"< 85", 50.0}, {"< 80", 25.0}, {"< 70", 25.0}}));
    const nlohmann::ordered_json cvvdp = *metric_summary(result, "cvvdp");
    EXPECT_EQ(cvvdp.at("score"), 8.5);
    EXPECT_EQ(cvvdp.at("per_second").at("seconds"), 2);
    EXPECT_EQ(cvvdp.at("per_second").at("min"), 8.0);
    EXPECT_FALSE(metric_summary(result, "psnr").has_value());

    const nlohmann::ordered_json document{
        {"videos",
         {{{"path", "a,b.mkv"}, {"metrics", {{"vmaf", {{"score", 82.0}}}}}},
          {{"path", "c.mkv"},
           {"label", "say \"hi\""},
           {"reference_crop", nullptr},
           {"notes", {"x"}},
           {"cvvdp_displays", {{{"score", 9.0}}, {{"score", 8.0}}}}}}}};
    EXPECT_EQ(results_csv(document),
              "\xEF\xBB\xBFpath,metrics.vmaf.score,label,reference_crop,notes,cvvdp_displays.0.score,"
              "cvvdp_displays.1.score\r\n"
              "\"a,b.mkv\",82.0,,,,,\r\n"
              "c.mkv,,\"say \"\"hi\"\"\",,\"[\"\"x\"\"]\",9.0,8.0\r\n");
}

// A line reads back as the cells it was made of: an empty first cell keeps
// its comma, and a comma, a quote or a line break in a cell is no end of it.
TEST(CsvRows, ALineReadsBackAsItsCells) {
    EXPECT_EQ(csv_line({"", "vmaf", "95.0"}), ",vmaf,95.0\r\n");
    EXPECT_EQ(csv_line({"two\nlines", "b"}), "\"two\nlines\",b\r\n");
    const std::vector<std::string> cells{"", "a,b", "say \"hi\"", "two\r\nlines", "\r", "plain"};
    const std::vector<CsvRow> read = csv_rows(utf8_bom + csv_line(cells));
    ASSERT_EQ(read.size(), 1U);
    EXPECT_EQ(read[0].fields, cells);
}

// The results document's builder, which both programs' entries go through:
// each key where the entry has it, in one order, the metrics in the app's;
// failure codes only where every one is known (the window knows none).
TEST(ResultsDocument, WritesWhatAnEntryHasInOneOrder) {
    ComparisonResult result;
    result.compared_frame_count = 2;
    result.metric_results.add(FrameMetricResult{"vmaf", {0, 1}, {0.0, 0.1}, {90, 80}, {}});
    result.metric_results.add(FrameMetricResult{"psnr", {0, 1}, {0.0, 0.1}, {40, 30}, {}});
    const MetricSummaries summaries{{"psnr", *metric_summary(result, "psnr")},
                                    {"vmaf", *metric_summary(result, "vmaf")}};
    ResultsEntry full{"t.mkv", "r.mkv", "t [without film grain]", "partial"};
    full.notes = {"a note"};
    full.note_codes = {"a_code"};
    full.csv = "t.csv";
    full.failures = {{"cvvdp", "no GPU", "no_gpu"}};
    full.result = &result;
    full.from_saved_scores = false;
    full.summaries = &summaries;
    full.variant_of = "t.mkv";
    ResultsDisplay display{"standard_4k"};
    display.error = "no GPU";
    display.error_code = "no_gpu";
    full.displays = {display};
    full.gate = {{"passed", true}};
    full.bitrate = BitrateStats{3.0, 72, 1500000, 3999.96, 2500.0, 5600.04};
    const nlohmann::ordered_json entry = results_entry(full);
    EXPECT_EQ(entry.at("bitrate"), nlohmann::ordered_json({{"duration_s", 3.0},
                                                           {"frames", 72},
                                                           {"bytes", 1500000},
                                                           {"average_kbps", 4000.0},
                                                           {"minimum_kbps", 2500.0},
                                                           {"maximum_kbps", 5600.0}}));
    std::vector<std::string> keys;
    for (const auto& item : entry.items()) {
        keys.push_back(item.key());
    }
    const std::vector<std::string> first{"path",
                                         "reference",
                                         "label",
                                         "status",
                                         "bitrate",
                                         "notes",
                                         "note_codes",
                                         "csv",
                                         "failed_metrics",
                                         "failed_metric_codes",
                                         "from_saved_scores",
                                         "compared_frames",
                                         "frame_sync",
                                         "vmaf_model",
                                         "reference_crop",
                                         "test_crop",
                                         "metrics",
                                         "variant_of",
                                         "cvvdp_displays"};
    ASSERT_GE(keys.size(), first.size());
    EXPECT_EQ(std::vector<std::string>(keys.begin(), keys.begin() + first.size()), first);
    EXPECT_EQ(keys.back(), "gate");
    std::vector<std::string> in_app_order;
    for (const MetricDefinition& metric : metrics()) {
        if (summaries.contains(std::string(metric.key))) {
            in_app_order.emplace_back(metric.key);
        }
    }
    std::vector<std::string> listed;
    for (const auto& item : entry.at("metrics").items()) {
        listed.push_back(item.key());
    }
    EXPECT_EQ(listed, in_app_order);
    EXPECT_EQ(entry.at("variant_of"), "t.mkv");
    const nlohmann::ordered_json& shown = entry.at("cvvdp_displays").at(0);
    EXPECT_EQ(shown.at("error_code"), "no_gpu");
    EXPECT_FALSE(shown.contains("from_saved_scores"));  // no result
    EXPECT_FALSE(shown.contains("timings"));            // the video's are its

    ResultsEntry bare{"u.mkv", "r.mkv", "u", "failed"};
    bare.failures = {{"vmaf", "it failed", ""}};
    const nlohmann::ordered_json plain = results_entry(bare);
    EXPECT_TRUE(plain.contains("failed_metrics"));
    EXPECT_TRUE(plain.at("bitrate").is_null());  // there, but not known
    for (const char* key :
         {"failed_metric_codes", "metrics", "from_saved_scores", "cvvdp_displays", "gate", "notes", "csv", "stills"}) {
        EXPECT_FALSE(plain.contains(key)) << key;
    }
    EXPECT_TRUE(plain.at("variant_of").is_null());

    EXPECT_EQ(results_status(true, true, false, false), "ok");
    EXPECT_EQ(results_status(true, true, true, false), "partial");
    EXPECT_EQ(results_status(false, false, false, true), "cancelled");
    EXPECT_EQ(results_status(false, false, true, true), "failed");
    EXPECT_EQ(results_status(false, true, false, false), "partial");
}

}  // namespace
}  // namespace vml
