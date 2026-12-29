// BD-rate as the VVenC test scripts calculate it (fasteval.py's bd_rate,
// scipy's PchipInterpolator): the expected values were printed by that
// function itself (scipy 1.17.1).
#include "vml/bd_rate.h"
#include "vml/bd_rate_report.h"
#include "vml/platform/system.h"
#include "vml/run_file.h"
#include "vml/run_record.h"

#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <optional>
#include <string>
#include <stdexcept>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "reference.h"

namespace vml {
namespace {

using Curve = std::vector<RatePoint>;

double percent(const Curve& anchor, const Curve& test) {
    const BdRateResult result = bd_rate(anchor, test);
    EXPECT_EQ(result.gap, BdRateGap::none);
    return result.percent.value();
}

// Four QPs, unsorted points with a flat secant, a line and a slope-limited endpoint.
TEST(BdRate, GivesTheVvencScriptsNumbers) {
    EXPECT_NEAR(percent(Curve{{1000, 80.0}, {1800, 86.5}, {3200, 91.0}, {6000, 94.8}},
                        Curve{{950, 80.4}, {1700, 86.9}, {3100, 91.3}, {5900, 95.0}}),
                -8.354292889192227, 1e-9);
    EXPECT_NEAR(percent(Curve{{4000, 90.0}, {900, 70.0}, {2000, 82.0}, {2000, 85.0}, {7000, 95.0}},
                        Curve{{1200, 78.0}, {3000, 89.0}, {6500, 94.0}, {800, 69.0}, {2200, 83.5}}),
                -14.843652285311403, 1e-9);
    EXPECT_NEAR(percent(Curve{{1000, 30.0}, {4000, 36.0}}, Curve{{1100, 30.5}, {4200, 36.5}}), -4.06852237532116,
                1e-9);
    EXPECT_NEAR(percent(Curve{{1000, 30.0}, {1100, 35.0}, {5000, 36.0}},
                        Curve{{1000, 31.0}, {3000, 32.0}, {3100, 37.0}}),
                135.67590820297738, 1e-9);
    const Curve anchor{{1000, 30}, {2000, 33}, {4000, 36}};
    EXPECT_NEAR(percent(anchor, Curve{{500, 30}, {1000, 33}, {2000, 36}}), -50.0, 1e-9);
    EXPECT_EQ(percent(anchor, anchor), 0.0);
}

TEST(BdRate, NegatesScoresWhereLowerIsBetter) {
    const BdRateResult result =
        bd_rate(Curve{{1000, 3.0}, {2000, 2.0}, {4000, 1.0}}, Curve{{1000, 2.5}, {2000, 1.5}, {4000, 0.5}}, true);
    ASSERT_TRUE(result.percent);
    EXPECT_NEAR(*result.percent, -29.289321881345245, 1e-9);  // half a doubling less rate
}

TEST(BdRate, SaysWhyThereIsNone) {
    const Curve anchor{{1000, 30}, {2000, 33}, {4000, 36}};
    const auto tie = bd_rate(anchor, Curve{{1000, 30}, {2000, 33}, {4000, 33}});
    EXPECT_EQ(tie.gap, BdRateGap::tied_scores);
    EXPECT_FALSE(tie.percent);
    EXPECT_EQ(bd_rate(anchor, Curve{{1000, 30}}).gap, BdRateGap::too_few_points);
    EXPECT_EQ(bd_rate(anchor, Curve{{1000, 40}, {2000, 45}}).gap, BdRateGap::no_overlap);
    EXPECT_EQ(bd_rate(anchor, Curve{{0, 30}, {2000, 36}}).gap, BdRateGap::bad_number);
}

// Only the BD-rate tab collapses duplicate encodes. Different rates at the same score still tie.
TEST(BdRate, CountsTheSameEncodeOnceWhereAsked) {
    const Curve anchor{{1000, 30}, {2000, 33}, {4000, 36}};
    const Curve test{{900, 30}, {1800, 33}, {3600, 36}};
    const Curve copied{{900, 30}, {1800, 33}, {1800, 33}, {3600, 36}};
    const BdRateResult once = bd_rate(anchor, test);
    const BdRateResult twice = bd_rate(anchor, copied, false, true);
    ASSERT_TRUE(once.percent);
    ASSERT_TRUE(twice.percent) << bd_rate_gap_text(twice.gap);
    EXPECT_DOUBLE_EQ(*twice.percent, *once.percent);
    EXPECT_EQ(bd_rate(anchor, copied).gap, BdRateGap::tied_scores);  // fasteval's answer
    EXPECT_FALSE(pchip_curve(copied, false, 8, true).empty());
    EXPECT_TRUE(pchip_curve(copied, false, 8).empty());
    EXPECT_EQ(bd_rate(anchor, Curve{{1000, 30}, {1000, 30}}, false, true).gap, BdRateGap::too_few_points);
    EXPECT_EQ(bd_rate(anchor, Curve{{1000, 30}, {1800, 33}, {1900, 33}}, false, true).gap, BdRateGap::tied_scores);
}

// Check the sampled PCHIP curve against scipy, including the lower-is-better direction.
TEST(BdRate, DrawsTheCurveItIntegrates) {
    const Curve line = pchip_curve(Curve{{1000, 80.0}, {1800, 86.5}, {3200, 91.0}, {6000, 94.8}}, false, 3);
    ASSERT_EQ(line.size(), 3u);
    EXPECT_NEAR(line[0].kbps, 1000, 1e-9);
    EXPECT_NEAR(line[1].kbps, 1990.605200701846, 1e-9);
    EXPECT_NEAR(line[1].score, 87.4, 1e-12);
    EXPECT_NEAR(line[2].kbps, 6000, 1e-9);
    const Curve lower = pchip_curve(Curve{{1000, 3.0}, {2000, 2.0}, {4000, 1.0}}, true, 5);
    ASSERT_EQ(lower.size(), 5u);
    EXPECT_EQ(lower[0].score, 3.0);
    EXPECT_NEAR(lower[1].kbps, 1414.2135623730949, 1e-9);
    EXPECT_NEAR(lower[1].score, 2.5, 1e-12);
    EXPECT_TRUE(pchip_curve(Curve{{1000, 30}, {2000, 30}}, false, 5).empty());
}

// Shared metadata for a scored test video. Frame windows below are in reference coordinates.
ComparisonResult scored_video(long long frames = 390, double fps = 10) {
    ComparisonResult result;
    result.source = "Y:/clips/reference.mkv";
    result.distorted = "Y:/clips/crf20.mkv";
    result.fps = result.distorted_info.fps = fps;
    result.distorted_info.nb_frames = frames;
    result.distorted_info.duration = static_cast<double>(frames) / fps;
    result.distorted_info.bit_rate = 2'000'000;
    result.source_info = result.distorted_info;
    return result;
}

FrameMetricResult psnr(const std::string& range = {}) {
    FrameMetricResult score{"psnr", {0, 1}, {0.0, 0.1}, {40.0F, 41.0F}, {}};
    if (!range.empty()) score.provenance.parameters["range_frames"] = range;
    return score;
}

SequenceMetricResult cvvdp(const std::string& range = {}) {
    SequenceMetricResult score{"cvvdp", 9.67, {}, {}, {}, {}};
    if (!range.empty()) score.provenance.parameters["range_frames"] = range;
    return score;
}

TEST(BdRate, TakesFrameAndSequenceScoresFromTheVideoAndItsRunFile) {
    auto result = scored_video(250, 25);
    result.distorted_info.bit_rate = 6551340;
    result.distorted_info.bit_rate_whole_file = true;
    result.metric_results.add(FrameMetricResult{"vmaf", {0, 1}, {0.0, 0.04}, {87.0F, 89.0F}, {}});
    result.metric_results.add(FrameMetricResult{"psnr_yuv_u", {0}, {0.0}, {NAN}, {}});
    result.metric_results.add(SequenceMetricResult{"cvvdp", 9.67, {}, {0, 25}, {0.0, 1.0}, {7, 8}});
    const auto [direct, refusal] = rate_encode(result);
    EXPECT_EQ(refusal, RateRefusal::none);
    ASSERT_TRUE(direct);
    const auto text = run_file_text(result, "crf20");
    const auto run = read_rate_file(text, "crf20.metrics.json");
    ASSERT_EQ(run.encodes.size(), 1U);
    const auto reference = std::filesystem::path("Y:/clips/reference.mkv").make_preferred();
    for (const auto* encode : {&*direct, &run.encodes.front()}) {
        EXPECT_EQ(encode->sequence, "reference");
        EXPECT_EQ(platform::path_from_text(encode->reference).make_preferred(), reference);
        EXPECT_DOUBLE_EQ(encode->kbps, 6551.34);
        EXPECT_EQ(encode->scores.at("vmaf"), 88.0);
        EXPECT_EQ(encode->scores.at("cvvdp"), 9.67);
        EXPECT_FALSE(encode->scores.at("psnr_yuv_u"));
        EXPECT_FALSE(encode->scores.contains("psnr"));
        EXPECT_EQ(encode->whole_file_video, "crf20.mkv");
    }
    const auto lowest = read_rate_file(text, "crf20.metrics.json", "min");
    EXPECT_EQ(lowest.encodes.at(0).scores.at("vmaf"), 87.0);
    EXPECT_FALSE(lowest.encodes.at(0).scores.at("cvvdp"));
}

TEST(BdRate, APartNeedsItsOwnBitrateAndAResolutionTestHasNone) {
    auto result = scored_video();
    result.metric_results.add(psnr("[100,200]"));
    EXPECT_EQ(scored_test_frames(result), std::pair(100LL, 200LL));
    const auto missing = rate_encode(result);
    EXPECT_EQ(missing.refusal, RateRefusal::range);
    EXPECT_FALSE(missing.encode);
    EXPECT_EQ(scored_rate(result).bits_per_second, 0);
    const auto partial = run_file_text(result, "crf20");
    EXPECT_EQ(test::rejection<std::runtime_error>([&] { read_rate_file(partial, "crf20.metrics.json"); }),
              "crf20.metrics.json: crf20.mkv not used: it was scored over part of its "
              "length, and that part's bitrate has not been read");
    result.scored_bit_rate = 1'500'000;
    const auto [encode, refusal] = rate_encode(result);
    EXPECT_EQ(refusal, RateRefusal::none);
    EXPECT_EQ(rate_refusal_reason(RateRefusal::none), "");
    EXPECT_EQ(scored_rate(result).bits_per_second, 1'500'000);
    ASSERT_TRUE(encode);
    EXPECT_DOUBLE_EQ(encode->kbps, 1500.0);

    result.resample_target = ResampleTarget{1280, "720p"};
    const auto resized = rate_encode(result);
    EXPECT_EQ(resized.refusal, RateRefusal::resolution_test);
    EXPECT_EQ(rate_refusal_reason(RateRefusal::resolution_test),
              "it is a resolution test, the reference resized, with no bitrate of its own");
    EXPECT_FALSE(resized.encode);
    EXPECT_FALSE(scored_test_frames(result));
    nlohmann::ordered_json entry;
    add_video_record(entry, nullptr, &result, {});
    EXPECT_EQ(entry["whole_file"], false);
    EXPECT_FALSE(entry.contains("scored_bit_rate"));
}

TEST(BdRate, FileBitrateRequiresTheWholeTestWithinTwoFrames) {
    auto result = scored_video();
    for (const auto* whole : {"[0,390]", "[0,388]", "[0,null]"}) {
        result.metric_results.add(psnr(whole));
        EXPECT_TRUE(scores_cover_whole_test(result)) << whole;
        EXPECT_EQ(scored_rate(result).bits_per_second, 2'000'000);
    }
    for (const auto* part : {"[0,387]", "[0,300]", "[10,390]"}) {
        result.metric_results.add(psnr(part));
        EXPECT_FALSE(scores_cover_whole_test(result)) << part;
        EXPECT_EQ(scored_rate(result).refusal, RateRefusal::range);
    }
    result.metric_results.add(psnr());
    result.leads = {0, 36};
    EXPECT_EQ(scored_test_frames(result), std::pair(36LL, 390LL));
    result.metric_results.add(psnr("[100,200]"));
    EXPECT_EQ(scored_test_frames(result), std::pair(136LL, 236LL));
    result.metric_results.add(psnr());
    result.leads = {48, 0};
    EXPECT_FALSE(scored_test_frames(result));
    EXPECT_EQ(scored_rate(result).bits_per_second, 2'000'000);
    result.distorted_info.bit_rate = 0;
    const auto unknown = rate_encode(result);
    EXPECT_EQ(unknown.refusal, RateRefusal::no_bitrate);
    EXPECT_EQ(rate_refusal_reason(RateRefusal::no_bitrate), "its bitrate is not known");
    EXPECT_FALSE(unknown.encode);
}

TEST(BdRate, CvvdpRoundsOnTheReferenceTimelineButFrameMetricsSetTheRatedPart) {
    auto aligned = scored_video(1930, 24);
    aligned.source_info.nb_frames = 2400;
    aligned.metric_results.add(psnr("[0,1930]"));
    aligned.metric_results.add(cvvdp("[0,1920]"));  // nearest whole second at 24 fps
    EXPECT_TRUE(scores_cover_whole_test(aligned));
    EXPECT_EQ(scored_rate(aligned).refusal, RateRefusal::none);
    aligned.metric_results.add(cvvdp("[0,1800]"));
    EXPECT_FALSE(metric_covers_whole_test(aligned, "cvvdp"));
    EXPECT_EQ(scored_rate(aligned).refusal, RateRefusal::range);

    // With just a sequence score, use its seconds. A frame score takes precedence in either order.
    auto part = scored_video(240, 24);
    part.source_info.nb_frames = 1000;
    part.leads = {100, 0};
    part.metric_results.add(cvvdp("[144,312]"));
    EXPECT_EQ(scored_test_frames(part), std::pair(44LL, 212LL));
    part.metric_results.add(psnr("[142,314]"));
    EXPECT_EQ(scored_test_frames(part), std::pair(42LL, 214LL));

    struct Sample {
        long long source, test;
        Leads leads;
        const char* range;
        bool whole;
    };
    const Sample samples[] = {
        {1000, 240, {100, 0}, "[100,336]", true},
        {1000, 240, {110, 0}, "[120,350]", true},
        {1000, 240, {100, 0}, "[100,312]", false},
        {1000, 240, {100, 0}, "[144,336]", false},
        {1000, 240, {100, 12}, "[100,328]", false},
        {1440, 2000, {240, 0}, "[240,1440]", false},
        {1008, 2000, {0, 0}, "[0,1008]", false},
    };
    for (const auto& row : samples) {
        auto video = scored_video(row.test, 24);
        video.source_info.nb_frames = row.source;
        video.leads = row.leads;
        video.metric_results.add(cvvdp(row.range));
        EXPECT_EQ(metric_covers_whole_test(video, "cvvdp"), row.whole) << row.range;
    }
}

TEST(BdRate, PacketRatesExcludeHiddenFramesAndRespectStreamBoundaries) {
    // The bits of frames [first, end) over their durations: 1000 bytes a frame at 10 fps is 80 kb/s.
    const BitrateData data = bitrate_data("Y:/clips/q27.mkv", {0.0, 0.1, 0.2, 0.3}, {0.1, 0.1, 0.1, 0.1},
                                          {5000, 1000, 1000, 3000}, {true, false, false, false});
    EXPECT_EQ(part_bit_rate(data, 1, 3), 80000);
    EXPECT_EQ(part_bit_rate(data, 0, 10), 200000);  // cut at the stream's end
    EXPECT_FALSE(part_bit_rate(data, 4, 6));
    // By the packets' times: those a file hides before its first frame (an MP4 cut by stream copy) are not its
    // frames, and a read of only some packets counts from the first frame's time given.
    const BitrateData cut = bitrate_data("Y:/clips/cut.mp4", {-0.2, -0.1, 0.0, 0.1, 0.2, 0.3},
                                         {0.1, 0.1, 0.1, 0.1, 0.1, 0.1}, {9000, 9000, 1000, 1000, 2000, 3000},
                                         {true, false, false, false, false, false});
    EXPECT_DOUBLE_EQ(first_frame_time(cut), 0.0);
    EXPECT_EQ(part_bit_rate(cut, 0, 2, 10.0), 80000);
    EXPECT_EQ(part_bit_rate(cut, 0, 2), 80000);  // by place, past the hidden ones
    // Decode order differs from display order. Equal timestamps retain packet order.
    const auto reordered = bitrate_data("reordered.mkv", {0, 0.2, 0.1, 0.1}, {0.1, 0.1, 0.1, 0.1},
                                        {100, 400, 200, 300}, {true, false, false, false});
    EXPECT_EQ(part_bit_rate(reordered, 2, 3, 10.0), 24000);
    // Rounded Matroska durations would understate this one-second rate.
    BitrateData rounded;
    for (int frame = 0; frame < 24; ++frame) {
        rounded.times.push_back(frame / 24.0);
        rounded.durations.push_back(0.042);
        rounded.sizes.push_back(1000);
        rounded.keyframes.push_back(frame == 0);
    }
    EXPECT_EQ(part_bit_rate(rounded, 0, 24, 24.0), 192000);  // 24,000 bytes in one second
    const BitrateData some = bitrate_data("Y:/clips/q27.mkv", {10.2, 10.3}, {0.1, 0.1}, {1000, 3000}, {true, false});
    EXPECT_EQ(part_bit_rate(some, 102, 103, 10.0, 0.0), 80000);
}

TEST(BdRate, AVariableFrameRatesPartIsRatedByItsOwnFramesAndTimes) {
    BitrateData stream;
    double time = 0;
    for (int frame = 0; frame < 240; ++frame) {
        stream.times.push_back(std::round(time * 1000) / 1000);  // Matroska's milliseconds
        stream.durations.push_back(0.042);
        stream.sizes.push_back(1000);
        stream.keyframes.push_back(frame == 0);
        // 24 fps for 120 frames, then four frames each 5/24 s (every fifth dropped): 19.2 fps.
        time += frame < 120 ? 1.0 / 24 : 1.25 / 24;
    }
    // 96 frames of the slow stretch last 5 s: 96,000 bytes in 5 s.
    EXPECT_EQ(part_bit_rate(stream, 120, 216, 24.0), 153600);
    // At 24 fps: 24,000 bytes in 1 s.
    EXPECT_EQ(part_bit_rate(stream, 24, 48, 24.0), 192000);
    // A read of some packets: their times hold where the rate does, not where frames were dropped.
    EXPECT_EQ(frames_at_times(stream, 24, 48, 24.0, 0.0), 24);
    EXPECT_NE(frames_at_times(stream, 144, 168, 24.0, 0.0), 24);
}

TEST(BdRate, ResultsJsonSkipsVariantsAndUnratedRanges) {
    const nlohmann::json video = {
        {"path", "Y:/encodes/park_q27.mkv"}, {"reference", "Y:/clips/park_joy_1080p.y4m"}, {"status", "ok"},
        {"bit_rate", 4250500}, {"metrics", {{"vmaf", {{"score", 91.5}}}, {"psnr", {{"score", "inf"}}}}}};
    const auto changed = [&](const nlohmann::json& edits) {
        auto row = video;
        row.update(edits);
        return row;
    };
    const auto failed = changed({{"status", "failed"}});
    const auto ranged = changed({{"settings", {{"range", {{"whole", false}}}}}});
    const auto whole = changed({{"settings", {{"range", {{"whole", true}}}}}, {"bit_rate_of", "file"}});
    const auto part = changed({{"status", "partial"}, {"whole_file", false}, {"scored_bit_rate", 3000000},
                               {"bit_rate_of", "file"}});
    auto no_rate = video;
    no_rate.erase("bit_rate");
    const nlohmann::json rows = {
        video, failed, ranged, whole, no_rate, part, changed({{"whole_file", false}}),
        changed({{"variant_of", 0}}), changed({{"resolution_test", "720p"}}),
        changed({{"settings", {{"scaling", {{"resolution_test", "720p"}}}}}})};
    const nlohmann::json document = {{"format", 2}, {"videos", rows}};
    const RateTable table = read_rate_file(" \n" + document.dump(), "results.json");
    ASSERT_EQ(table.encodes.size(), 3U);
    EXPECT_EQ(table.encodes[0].sequence, "park_joy_1080p");
    EXPECT_EQ(table.encodes[0].reference, "Y:/clips/park_joy_1080p.y4m");
    EXPECT_DOUBLE_EQ(table.encodes[0].kbps, 4250.5);
    EXPECT_DOUBLE_EQ(table.encodes[0].scores.at("vmaf").value(), 91.5);
    EXPECT_TRUE(std::isinf(table.encodes[0].scores.at("psnr").value()));
    EXPECT_EQ(table.metric_keys, (std::vector<std::string>{"vmaf", "psnr"}));
    EXPECT_EQ(table.columns, (std::vector<std::string>{"sequence", "kbps", "vmaf", "psnr"}));
    EXPECT_TRUE(table.encodes[0].whole_file_video.empty());
    EXPECT_EQ(table.encodes[1].whole_file_video, "park_q27.mkv");
    EXPECT_DOUBLE_EQ(table.encodes[2].kbps, 3000.0);
    EXPECT_TRUE(table.encodes[2].whole_file_video.empty());  // only the part's packets
    EXPECT_EQ(whole_file_rate_warnings(table),
              std::vector<std::string>{"park_q27.mkv: its bitrate is the whole file's, soundtrack included"});
    // --batch: each reference's document, one that could not be read too.
    const nlohmann::json batch = {
        {"batch", {document, {{"reference", "Y:/clips/gone.y4m"}, {"error", "not found"}}, document}}};
    EXPECT_EQ(read_rate_file("\xEF\xBB\xBF" + batch.dump(), "batch.json").encodes.size(), 6U);
    EXPECT_FALSE(read_rate_file(document.dump(), "results.json", "min").encodes.at(0).scores.at("vmaf"));
    const auto csv = "sequence,kbps,vmaf\nclip,100,90\n";
    ASSERT_EQ(read_rate_file(csv, "a.csv").encodes.size(), 1U);
    const auto unsupported = test::rejection<std::runtime_error>([&] { read_rate_file(csv, "a.csv", "min"); });
    EXPECT_NE(unsupported.find("min"), std::string::npos) << unsupported;
    EXPECT_NE(unsupported.find("CSV"), std::string::npos) << unsupported;
    const auto empty = nlohmann::json{{"videos", {failed}}}.dump();
    const auto message = test::rejection<std::runtime_error>([&] { read_rate_file(empty, "empty.json"); });
    EXPECT_TRUE(message.starts_with("empty.json: ")) << message;
    const auto broken = test::rejection<std::runtime_error>([] { read_rate_file("{not json", "broken.json"); });
    EXPECT_TRUE(broken.starts_with("broken.json: ")) << broken;
    EXPECT_NE(broken.find("JSON"), std::string::npos) << broken;
}

TEST(BdRate, FindsTheSettingForAScore) {
    const std::vector<SettingPoint> rates{{2000, 94}, {1000, 90}, {8000, 98.5}, {4000, 97}};  // in any order
    const TargetResult between = setting_for_score(rates, 95, true);
    ASSERT_TRUE(between.setting);
    EXPECT_FALSE(between.extrapolated);
    EXPECT_EQ(between.bracket, (std::pair<std::size_t, std::size_t>{0, 3}));
    // Between 94 and 97, the PCHIP end slopes in log2(kbps) are 21/73 and 6/13.
    EXPECT_NEAR(*between.setting, 2436.058937576637, 1e-9);

    const TargetResult exact = setting_for_score(rates, 94, true);
    EXPECT_NEAR(exact.setting.value(), 2000, 1e-9);
    EXPECT_EQ(exact.bracket, (std::pair<std::size_t, std::size_t>{0, 0}));

    const TargetResult past = setting_for_score(rates, 99.25, true);
    EXPECT_TRUE(past.extrapolated);
    EXPECT_EQ(past.bracket, (std::pair<std::size_t, std::size_t>{3, 2}));
    EXPECT_NEAR(past.setting.value(), 4000 * std::pow(2.0, 1.5), 1e-6);  // 1.5 doublings further
    EXPECT_NEAR(setting_for_score(rates, 86, true).setting.value(), 500, 1e-9);  // before the first: one halving

    const std::vector<SettingPoint> crf{{30, 90}, {26, 94}};
    EXPECT_NEAR(setting_for_score(crf, 92, false).setting.value(), 28, 1e-12);

    EXPECT_EQ(setting_for_score(std::vector<SettingPoint>{{1000, 90}}, 95, true).gap, BdRateGap::too_few_points);
    EXPECT_EQ(setting_for_score(std::vector<SettingPoint>{{1000, 90}, {2000, 90}}, 95, true).gap,
              BdRateGap::tied_scores);
    EXPECT_EQ(setting_for_score(std::vector<SettingPoint>{{0, 90}, {2000, 94}}, 92, true).gap, BdRateGap::bad_number);
    EXPECT_TRUE(setting_for_score(std::vector<SettingPoint>{{0, 90}, {2000, 94}}, 92, false).setting);  // CRF 0
}

// The BD-rate tab already marks missing columns. Only the CLI warns about metrics absent on both sides.
TEST(BdRate, WarnsOfAMetricOneSideLacks) {
    const RateTable anchor = read_rate_table(
        "sequence,kbps,psnr,vmaf\nclip,1000,35,80\nclip,2000,37,85\nclip,3000,38.5,88\nclip,4000,39.5,90\n",
        "anchor.csv");
    const RateTable test = read_rate_table(
        "sequence,kbps,psnr\nclip,900,35\nclip,1800,37\nclip,2700,38.5\nclip,3600,39.5\n", "test.csv");
    BdRateOptions options;
    options.metrics = std::vector<std::string>{"vmaf", "psnr", "ssim"};
    EXPECT_EQ(bd_rate_report(anchor, test, options).warnings,
              (std::vector<std::string>{"vmaf: the test has no scores of it, n/a",
                                        "ssim: the anchor has no scores of it, n/a",
                                        "ssim: the test has no scores of it, n/a"}));
    options.warn_of_metrics_neither_has = false;
    const BdRateReport tab = bd_rate_report(anchor, test, options);
    EXPECT_EQ(tab.warnings, std::vector<std::string>{"vmaf: the test has no scores of it, n/a"});
    ASSERT_EQ(tab.sequences.size(), 1U);
    EXPECT_NEAR(*tab.sequences[0].row.percent.at("psnr"), -10.0, 1e-6);
}

// numpy's nanmean and nanmedian.
TEST(BdRate, AveragesSequences) {
    EXPECT_EQ(mean_of({1.0, std::nullopt, 3.0}), 2.0);
    EXPECT_EQ(median_of({4.0, 1.0, std::nullopt, 3.0, 2.0}), 2.5);
    EXPECT_EQ(median_of({5.0, 1.0, 3.0}), 3.0);
    EXPECT_FALSE(mean_of({std::nullopt}));
}

// --scores-csv's table, read back by bdrate as it was written.
TEST(BdRate, AScoresTableReadsBackAsWritten) {
    RateTable table;
    table.metric_keys = {"vmaf", "psnr"};
    table.columns = {"sequence", "kbps", "vmaf", "psnr", "test", "class"};
    RateTable::Encode encode;
    encode.sequence = "clip, one";
    encode.kbps = 1311.154;
    encode.scores = {{"vmaf", 93.123456789}, {"psnr", std::nullopt}};
    encode.text = {{"test", "C:\\a \"b\".mkv"}, {"class", ""}};
    table.encodes = {encode, encode};
    table.encodes[1].kbps = 0.5;
    const RateTable read = read_rate_table(rate_table_csv(table), "scores.csv");
    EXPECT_EQ(read.metric_keys, table.metric_keys);
    EXPECT_EQ(read.columns, table.columns);
    EXPECT_EQ(read.encodes, table.encodes);
}

}  // namespace
}  // namespace vml
