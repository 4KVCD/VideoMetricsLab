// BD-rate as the VVenC test scripts calculate it (fasteval.py's bd_rate,
// scipy's PchipInterpolator): the expected values were printed by that
// function itself (scipy 1.17.1).
#include "vml/bd_rate.h"
#include "vml/bd_rate_report.h"
#include "vml/compared_range.h"
#include "vml/platform/system.h"
#include "vml/run_file.h"
#include "vml/run_record.h"

#include <gtest/gtest.h>

#include <cmath>
#include <map>
#include <optional>
#include <string>
#include <stdexcept>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

namespace vml {
namespace {

// A curve from its rates and scores.
std::vector<RatePoint> curve(const std::vector<double>& kbps, const std::vector<double>& scores) {
    std::vector<RatePoint> points;
    for (std::size_t index = 0; index < kbps.size(); ++index) {
        points.push_back({kbps[index], scores[index]});
    }
    return points;
}

double percent(const std::vector<RatePoint>& anchor, const std::vector<RatePoint>& test) {
    const BdRateResult result = bd_rate(anchor, test);
    EXPECT_EQ(result.gap, BdRateGap::none);
    return result.percent.value_or(1e9);
}

// fasteval's numbers to 1e-9: 4 QPs; 5 unsorted points with a slope that
// changes sign and a flat secant; 2 points (a straight line); 3 points where
// an end slope is held to three times its secant; half the rate at every
// score; identical curves exactly 0.
TEST(BdRate, GivesTheVvencScriptsNumbers) {
    EXPECT_NEAR(percent(curve({1000, 1800, 3200, 6000}, {80.0, 86.5, 91.0, 94.8}),
                        curve({950, 1700, 3100, 5900}, {80.4, 86.9, 91.3, 95.0})),
                -8.354292889192227, 1e-9);
    EXPECT_NEAR(percent(curve({4000, 900, 2000, 2000, 7000}, {90.0, 70.0, 82.0, 85.0, 95.0}),
                        curve({1200, 3000, 6500, 800, 2200}, {78.0, 89.0, 94.0, 69.0, 83.5})),
                -14.843652285311403, 1e-9);
    EXPECT_NEAR(percent(curve({1000, 4000}, {30.0, 36.0}), curve({1100, 4200}, {30.5, 36.5})), -4.06852237532116,
                1e-9);
    EXPECT_NEAR(percent(curve({1000, 1100, 5000}, {30.0, 35.0, 36.0}), curve({1000, 3000, 3100}, {31.0, 32.0, 37.0})),
                135.67590820297738, 1e-9);
    const std::vector<RatePoint> anchor = curve({1000, 2000, 4000}, {30, 33, 36});
    EXPECT_NEAR(percent(anchor, curve({500, 1000, 2000}, {30, 33, 36})), -50.0, 1e-9);
    EXPECT_EQ(percent(anchor, anchor), 0.0);
}

// Lower is better (Butteraugli): the scores negated, so a test with lower
// scores at the same rates needs less rate.
TEST(BdRate, NegatesScoresWhereLowerIsBetter) {
    const BdRateResult result =
        bd_rate(curve({1000, 2000, 4000}, {3.0, 2.0, 1.0}), curve({1000, 2000, 4000}, {2.5, 1.5, 0.5}), true);
    ASSERT_TRUE(result.percent);
    EXPECT_LT(*result.percent, 0);
}

// No BD-rate, and why: a tie, one point, no common scores, a rate of 0.
TEST(BdRate, SaysWhyThereIsNone) {
    const std::vector<RatePoint> anchor = curve({1000, 2000, 4000}, {30, 33, 36});
    EXPECT_EQ(bd_rate(anchor, curve({1000, 2000, 4000}, {30, 33, 33})).gap, BdRateGap::tied_scores);
    EXPECT_EQ(bd_rate(anchor, curve({1000}, {30})).gap, BdRateGap::too_few_points);
    EXPECT_EQ(bd_rate(anchor, curve({1000, 2000}, {40, 45})).gap, BdRateGap::no_overlap);
    EXPECT_EQ(bd_rate(anchor, curve({0, 2000}, {30, 36})).gap, BdRateGap::bad_number);
    EXPECT_FALSE(bd_rate(anchor, curve({1000, 2000, 4000}, {30, 33, 33})).percent);
}

// The same encode twice (one encode's run file added twice on the BD-rate
// tab): there, one point, not a tie, so the BD-rate is the one without the
// copy (copies_once). Two points alike only in score still tie. The command
// line's default ties a copy too, as fasteval does (#221's review).
TEST(BdRate, CountsTheSameEncodeOnceWhereAsked) {
    const std::vector<RatePoint> anchor = curve({1000, 2000, 4000}, {30, 33, 36});
    const std::vector<RatePoint> test = curve({900, 1800, 3600}, {30, 33, 36});
    const std::vector<RatePoint> copied = curve({900, 1800, 1800, 3600}, {30, 33, 33, 36});
    const BdRateResult once = bd_rate(anchor, test);
    const BdRateResult twice = bd_rate(anchor, copied, false, true);
    ASSERT_TRUE(once.percent);
    ASSERT_TRUE(twice.percent) << bd_rate_gap_text(twice.gap);
    EXPECT_DOUBLE_EQ(*twice.percent, *once.percent);
    EXPECT_EQ(bd_rate(anchor, copied).gap, BdRateGap::tied_scores);  // fasteval's answer
    EXPECT_FALSE(pchip_curve(copied, false, 8, true).empty());
    EXPECT_TRUE(pchip_curve(copied, false, 8).empty());
    EXPECT_EQ(bd_rate(anchor, curve({1000, 1000}, {30, 30}), false, true).gap, BdRateGap::too_few_points);
    EXPECT_EQ(bd_rate(anchor, curve({1000, 1800, 1900}, {30, 33, 33}), false, true).gap, BdRateGap::tied_scores);
}

// The drawn curve: through the points at its ends and scipy's value between
// them (printed by PchipInterpolator, as above); for lower is better, its
// scores the real ones, highest first; none where there is no curve.
TEST(BdRate, DrawsTheCurveItIntegrates) {
    const std::vector<RatePoint> line = pchip_curve(curve({1000, 1800, 3200, 6000}, {80.0, 86.5, 91.0, 94.8}), false, 3);
    ASSERT_EQ(line.size(), 3u);
    EXPECT_NEAR(line[0].kbps, 1000, 1e-9);
    EXPECT_NEAR(line[1].kbps, 1990.605200701846, 1e-9);
    EXPECT_NEAR(line[1].score, 87.4, 1e-12);
    EXPECT_NEAR(line[2].kbps, 6000, 1e-9);
    const std::vector<RatePoint> lower = pchip_curve(curve({1000, 2000, 4000}, {3.0, 2.0, 1.0}), true, 5);
    ASSERT_EQ(lower.size(), 5u);
    EXPECT_EQ(lower[0].score, 3.0);
    EXPECT_NEAR(lower[1].kbps, 1414.2135623730949, 1e-9);
    EXPECT_NEAR(lower[1].score, 2.5, 1e-12);
    EXPECT_TRUE(pchip_curve(curve({1000, 2000}, {30, 30}), false, 5).empty());
}

// A scored video as an encode: its reference's name, its own bitrate in
// kb/s, each metric's score as the app shows it; none without a bitrate.
TEST(BdRate, TakesAnEncodeFromAScoredVideo) {
    ComparisonResult result;
    result.source = "videos/baseball_1920x1080_60.y4m";
    result.distorted = "videos/baseball_q27.mkv";
    result.distorted_info.bit_rate = 6551340;
    result.metric_results.add(FrameMetricResult{"vmaf", {0, 1}, {0.0, 0.04}, {87.0F, 89.0F}, {}});
    result.metric_results.add(SequenceMetricResult{"cvvdp", 9.67, {}, {}, {}, {}});
    const std::optional<RateTable::Encode> encode = rate_encode(result);
    ASSERT_TRUE(encode);
    EXPECT_EQ(encode->sequence, "baseball_1920x1080_60");
    EXPECT_DOUBLE_EQ(encode->kbps, 6551.34);
    EXPECT_DOUBLE_EQ(*encode->scores.at("vmaf"), 88.0);
    EXPECT_DOUBLE_EQ(*encode->scores.at("cvvdp"), 9.67);
    EXPECT_FALSE(encode->scores.contains("psnr"));
    // The file's bitrate does not go with scores of a part of it, or of a
    // resolution test's picture.
    ComparisonResult ranged = result;
    FrameMetricResult part{"psnr", {0, 1}, {0.0, 0.04}, {40.0F, 41.0F}, {}};
    part.provenance.parameters["range_frames"] = "[0,2]";
    ranged.metric_results.add(part);
    EXPECT_FALSE(rate_encode(ranged));
    ComparisonResult resized = result;
    resized.resample_target = ResampleTarget{};
    EXPECT_FALSE(rate_encode(resized));
    result.distorted_info.bit_rate = 0;
    EXPECT_FALSE(rate_encode(result));
}

// Why a scored video gives no encode, one reason each, in the words both
// programs use; a run file of one says it, by its file and video.
TEST(BdRate, SaysWhyAScoredVideoGivesNoEncode) {
    ComparisonResult result;
    result.source = "Y:/clips/reference.mkv";
    result.distorted = "Y:/clips/crf20.mkv";
    result.distorted_info.bit_rate = 2000000;
    result.metric_results.add(FrameMetricResult{"psnr", {0, 1}, {0.0, 0.04}, {40.0F, 41.0F}, {}});
    EXPECT_EQ(rate_refusal(result), RateRefusal::none);
    EXPECT_EQ(rate_refusal_reason(RateRefusal::none), "");
    ComparisonResult ranged = result;
    FrameMetricResult part{"ssim", {0, 1}, {0.0, 0.04}, {0.9F, 0.9F}, {}};
    part.provenance.parameters["range_frames"] = "[0,2]";
    ranged.metric_results.add(part);
    EXPECT_EQ(rate_refusal(ranged), RateRefusal::range);  // the whole file's bitrate known, not the part's
    EXPECT_EQ(rate_of_scores(ranged), 0);
    EXPECT_EQ(rate_refusal_reason(RateRefusal::range),
              "it was scored over part of its length, and that part's bitrate has not been read");
    ComparisonResult resized = ranged;  // a resolution test first, of a range or not
    resized.resample_target = ResampleTarget{};
    EXPECT_EQ(rate_refusal(resized), RateRefusal::resolution_test);
    EXPECT_EQ(rate_refusal_reason(RateRefusal::resolution_test),
              "it is a resolution test, the reference resized, with no bitrate of its own");
    ComparisonResult unknown = result;
    unknown.distorted_info.bit_rate = 0;
    EXPECT_EQ(rate_refusal(unknown), RateRefusal::no_bitrate);
    EXPECT_EQ(rate_refusal_reason(RateRefusal::no_bitrate), "its bitrate is not known");

    try {
        read_rate_file(run_file_text(ranged, "crf20"), "crf20.metrics.json");
        ADD_FAILURE() << "a range's run file read";
    } catch (const std::runtime_error& error) {
        EXPECT_EQ(std::string(error.what()), "crf20.metrics.json: crf20.mkv not used: it was scored over part of its "
                                             "length, and that part's bitrate has not been read");
    }
}

// KI-31: scores of a range that is the whole (shorter) test video go with its bitrate; any other range not.
TEST(BdRate, TakesARangeOfTheWholeTestVideoAsTheWholeVideo) {
    ComparisonResult result;
    result.distorted_info.fps = 10;
    result.distorted_info.duration = 39;
    result.distorted_info.nb_frames = 390;
    result.distorted_info.bit_rate = 2000000;
    const auto scored = [&result](const std::string& range) {
        ComparisonResult ranged = result;
        FrameMetricResult part{"psnr", {0, 1}, {0.0, 0.1}, {40.0F, 41.0F}, {}};
        part.provenance.parameters["range_frames"] = range;
        ranged.metric_results.add(part);
        return ranged;
    };
    EXPECT_EQ(rate_refusal(scored("[0,390]")), RateRefusal::none);
    EXPECT_EQ(rate_of_scores(scored("[0,390]")), 2000000);
    EXPECT_EQ(rate_refusal(scored("[0,388]")), RateRefusal::none);  // within two frames of its length
    EXPECT_EQ(rate_refusal(scored("[0,null]")), RateRefusal::none);
    EXPECT_EQ(rate_refusal(scored("[0,300]")), RateRefusal::range);
    EXPECT_EQ(rate_refusal(scored("[10,390]")), RateRefusal::range);
    EXPECT_TRUE(scores_cover_whole_test(scored("[0,390]")));
    EXPECT_FALSE(scores_cover_whole_test(scored("[0,300]")));
}

// #365's review: a resolution test scored over a range is no whole file in the
// results JSON, though BD-rate, leaving resolution tests out, rates no part of it.
TEST(BdRate, AResolutionTestOfARangeIsNoWholeFileInTheResults) {
    ComparisonResult result;
    result.distorted_info.fps = 10;
    result.distorted_info.duration = 39;
    result.distorted_info.nb_frames = 390;
    FrameMetricResult part{"psnr", {100, 101}, {10.0, 10.1}, {40.0F, 41.0F}, {}};
    part.provenance.parameters["range_frames"] = "[100,200]";
    result.metric_results.add(part);
    result.resample_target = ResampleTarget{1280, "720p"};
    EXPECT_FALSE(scored_test_frames(result));
    nlohmann::ordered_json entry;
    add_video_record(entry, nullptr, &result, {});
    EXPECT_EQ(entry["whole_file"], false);
    EXPECT_FALSE(entry.contains("scored_bit_rate"));
}

// KI-31 part 2: scores of a part of the test video (a range, or its lead) are rated by that part's own
// bitrate, from its packets, once read; the part is the test video's own frames, moved by the leads.
TEST(BdRate, RatesAPartByItsOwnBitrate) {
    ComparisonResult result;
    result.distorted_info.fps = 10;
    result.distorted_info.duration = 39;
    result.distorted_info.nb_frames = 390;
    result.distorted_info.bit_rate = 2000000;
    result.metric_results.add(FrameMetricResult{"psnr", {0, 1}, {0.0, 0.1}, {40.0F, 41.0F}, {}});
    EXPECT_FALSE(scored_test_frames(result));  // the whole video
    ComparisonResult ranged = result;
    ranged.metric_results = MetricResultSet{};
    FrameMetricResult part{"psnr", {100, 101}, {10.0, 10.1}, {40.0F, 41.0F}, {}};
    part.provenance.parameters["range_frames"] = "[100,200]";
    ranged.metric_results.add(part);
    EXPECT_EQ(scored_test_frames(ranged), (std::pair(100LL, 200LL)));
    EXPECT_EQ(rate_refusal(ranged), RateRefusal::range);
    ranged.scored_bit_rate = 1500000;
    EXPECT_EQ(rate_refusal(ranged), RateRefusal::none);
    EXPECT_EQ(rate_of_scores(ranged), 1500000);
    ASSERT_TRUE(rate_encode(ranged));
    EXPECT_DOUBLE_EQ(rate_encode(ranged)->kbps, 1500.0);
    // The test video's lead: its frames from there, a part even with no range.
    ComparisonResult led = result;
    led.test_lead_frames = 36;
    EXPECT_EQ(scored_test_frames(led), (std::pair(36LL, 390LL)));
    ranged.test_lead_frames = 36;
    EXPECT_EQ(scored_test_frames(ranged), (std::pair(136LL, 236LL)));
    // The reference's lead alone leaves the test video whole: its file's bitrate.
    ComparisonResult reference_led = result;
    reference_led.source_lead_frames = 48;
    EXPECT_FALSE(scored_test_frames(reference_led));
    EXPECT_EQ(rate_of_scores(reference_led), 2000000);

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
    // Durations held to the millisecond (Matroska: 0.042 s for 1/24 s) don't time a part at a known rate: its
    // frames do (#365's review of step 3, nit 14: 0.8 % low).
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

    // A results document's entry of a part, rated by its scored_bit_rate.
    const nlohmann::json video = {{"path", "Y:/encodes/park_q27.mkv"}, {"reference", "Y:/clips/park_joy_1080p.y4m"},
                                  {"status", "ok"},  {"bit_rate", 4250500}, {"bit_rate_of", "file"},
                                  {"whole_file", false}, {"scored_bit_rate", 3000000},
                                  {"metrics", {{"psnr", {{"score", 41.5}}}}}};
    const RateTable table = read_rate_file(nlohmann::json{{"format", 2}, {"videos", {video}}}.dump(), "r.json");
    ASSERT_EQ(table.encodes.size(), 1U);
    EXPECT_DOUBLE_EQ(table.encodes[0].kbps, 3000.0);
    EXPECT_TRUE(table.encodes[0].whole_file_video.empty());  // the part's video packets alone
}

// #365's review: a variable frame rate. Scoring counts every frame decoded, whatever its time; a part of a
// test that ran at 24 fps, then dropped every fifth frame (19.2 fps), was taken by its times at 24 fps and
// timed as its frames over 24: 25 % high where frames were dropped. Its frames are now those of their place
// in the whole stream, timed by their times; a read of only some packets tells where its times don't hold.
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

// A JSON file's encodes: a results document's videos (the command line's
// --json, a --batch's, Export results'), or a run file's one video; a CSV
// file as read_rate_table reads it.
TEST(BdRate, ReadsEncodesFromJson) {
    const nlohmann::json video = {
        {"path", "Y:/encodes/park_q27.mkv"}, {"reference", "Y:/clips/park_joy_1080p.y4m"}, {"status", "ok"},
        {"bit_rate", 4250500}, {"metrics", {{"vmaf", {{"score", 91.5}}}, {"psnr", {{"score", "inf"}}}}}};
    nlohmann::json failed = video;
    failed["status"] = "failed";
    nlohmann::json ranged = video;
    ranged["settings"] = {{"range", {{"whole", false}, {"start", 0}, {"end", 10}, {"unit", "seconds"}}}};
    nlohmann::json whole = video;
    whole["settings"] = {{"range", {{"whole", true}, {"start", 0}, {"end", 0}, {"unit", "seconds"}}}};
    nlohmann::json no_rate = video;
    no_rate.erase("bit_rate");
    const nlohmann::json document = {{"format", 2}, {"videos", {video, failed, ranged, whole, no_rate}}};
    const RateTable table = read_rate_file(" \n" + document.dump(), "results.json");
    ASSERT_EQ(table.encodes.size(), 2U);  // the first, and the whole file's
    EXPECT_EQ(table.encodes[0].sequence, "park_joy_1080p");
    EXPECT_EQ(table.encodes[0].reference, "Y:/clips/park_joy_1080p.y4m");
    EXPECT_DOUBLE_EQ(table.encodes[0].kbps, 4250.5);
    EXPECT_DOUBLE_EQ(*table.encodes[0].scores.at("vmaf"), 91.5);
    EXPECT_TRUE(std::isinf(*table.encodes[0].scores.at("psnr")));
    EXPECT_EQ(table.metric_keys, (std::vector<std::string>{"vmaf", "psnr"}));
    EXPECT_EQ(table.columns, (std::vector<std::string>{"sequence", "kbps", "vmaf", "psnr"}));

    // --batch: each reference's document, one that could not be read too.
    const nlohmann::json batch = {
        {"batch", {document, {{"reference", "Y:/clips/gone.y4m"}, {"error", "not found"}}, document}}};
    EXPECT_EQ(read_rate_file("\xEF\xBB\xBF" + batch.dump(), "batch.json").encodes.size(), 4U);

    // A run file: its video, as rate_encode takes it.
    ComparisonResult result;
    result.source = "Y:/clips/baseball_1920x1080_60.y4m";
    result.distorted = "Y:/encodes/baseball_q27.mkv";
    result.distorted_info.bit_rate = 6551340;
    result.metric_results.add(FrameMetricResult{"vmaf", {0, 1}, {0.0, 0.04}, {87.0F, 89.0F}, {}});
    const RateTable run = read_rate_file(run_file_text(result, "baseball_q27"), "baseball_q27.metrics.json");
    ASSERT_EQ(run.encodes.size(), 1U);
    const RateTable::Encode expected = *rate_encode(result);
    EXPECT_EQ(run.encodes[0].sequence, expected.sequence);
    // The same path: a run file saves it with the system's separators.
    EXPECT_EQ(platform::path_from_text(run.encodes[0].reference).make_preferred(),
              platform::path_from_text(expected.reference).make_preferred());
    EXPECT_DOUBLE_EQ(run.encodes[0].kbps, expected.kbps);
    EXPECT_DOUBLE_EQ(*run.encodes[0].scores.at("vmaf"), *expected.scores.at("vmaf"));
    // target --stat: a statistic of the summary, of a run file's frames or a
    // results document's entry (none where it has not got it), not of a CSV.
    const RateTable lowest = read_rate_file(run_file_text(result, "baseball_q27"), "b.metrics.json", "min");
    EXPECT_DOUBLE_EQ(*lowest.encodes[0].scores.at("vmaf"), 87.0);
    EXPECT_FALSE(read_rate_file(document.dump(), "results.json", "min").encodes[0].scores.at("vmaf"));
    EXPECT_THROW(read_rate_file("sequence,kbps,vmaf\nclip,100,90\n", "a.csv", "min"), std::runtime_error);

    // A bitrate that is the whole file's, soundtrack included, is warned of
    // as for a scored video: a document's "bit_rate_of": "file", a run
    // file's video info.
    nlohmann::json whole_file = video;
    whole_file["bit_rate_of"] = "file";
    const RateTable files =
        read_rate_file(nlohmann::json{{"format", 2}, {"videos", {video, whole_file}}}.dump(), "results.json");
    ASSERT_EQ(files.encodes.size(), 2U);
    EXPECT_EQ(files.encodes[0].whole_file_video, "");
    EXPECT_EQ(files.encodes[1].whole_file_video, "park_q27.mkv");
    EXPECT_EQ(whole_file_rate_warnings(files),
              std::vector<std::string>{"park_q27.mkv: its bitrate is the whole file's, soundtrack included"});
    result.distorted_info.bit_rate_whole_file = true;
    EXPECT_EQ(read_rate_file(run_file_text(result, "baseball_q27"), "baseball_q27.metrics.json")
                  .encodes[0]
                  .whole_file_video,
              "baseball_q27.mkv");

    // CSV as ever; and a file with nothing to go by says so, by its name.
    EXPECT_EQ(read_rate_file("sequence,kbps,vmaf\nclip,100,90\n", "a.csv").encodes.size(), 1U);
    try {
        read_rate_file(nlohmann::json{{"videos", {failed}}}.dump(), "empty.json");
        ADD_FAILURE() << "no encodes, no error";
    } catch (const std::runtime_error& error) {
        EXPECT_TRUE(std::string(error.what()).starts_with("empty.json: ")) << error.what();
    }
    EXPECT_THROW(read_rate_file("{not json", "broken.json"), std::runtime_error);
}

// target reads the curve bdrate integrates (the log of the rate against the
// score, PCHIP) at a score: between the two encodes either side, at an
// encode's own score, or past the ends on the straight line through the two
// nearest; a setting such as CRF as it is, not its log.
TEST(BdRate, FindsTheSettingForAScore) {
    const std::vector<SettingPoint> rates{{2000, 94}, {1000, 90}, {8000, 98.5}, {4000, 97}};  // in any order
    const TargetResult between = setting_for_score(rates, 95, true);
    ASSERT_TRUE(between.setting);
    EXPECT_FALSE(between.extrapolated);
    EXPECT_EQ(between.bracket, (std::pair<std::size_t, std::size_t>{0, 3}));
    // The rate bdrate's curve has there: pchip_curve's at 95, its 11th of
    // 18 points from 90 to 98.5
    const std::vector<RatePoint> drawn =
        pchip_curve(curve({2000, 1000, 8000, 4000}, {94, 90, 98.5, 97}), false, 18);
    ASSERT_DOUBLE_EQ(drawn[10].score, 95);
    EXPECT_NEAR(*between.setting, drawn[10].kbps, 1e-9);

    const TargetResult exact = setting_for_score(rates, 94, true);
    EXPECT_NEAR(*exact.setting, 2000, 1e-9);
    EXPECT_EQ(exact.bracket, (std::pair<std::size_t, std::size_t>{0, 0}));

    const TargetResult past = setting_for_score(rates, 99.25, true);
    EXPECT_TRUE(past.extrapolated);
    EXPECT_EQ(past.bracket, (std::pair<std::size_t, std::size_t>{3, 2}));
    EXPECT_NEAR(*past.setting, 4000 * std::pow(2.0, 1.5), 1e-6);  // 1.5 doublings further
    EXPECT_NEAR(*setting_for_score(rates, 86, true).setting, 500, 1e-9);  // before the first: one halving

    const std::vector<SettingPoint> crf{{30, 90}, {26, 94}};
    EXPECT_NEAR(*setting_for_score(crf, 92, false).setting, 28, 1e-12);

    EXPECT_EQ(setting_for_score(std::vector<SettingPoint>{{1000, 90}}, 95, true).gap, BdRateGap::too_few_points);
    EXPECT_EQ(setting_for_score(std::vector<SettingPoint>{{1000, 90}, {2000, 90}}, 95, true).gap,
              BdRateGap::tied_scores);
    EXPECT_EQ(setting_for_score(std::vector<SettingPoint>{{0, 90}, {2000, 94}}, 92, true).gap, BdRateGap::bad_number);
    EXPECT_TRUE(setting_for_score(std::vector<SettingPoint>{{0, 90}, {2000, 94}}, 92, false).setting);  // CRF 0
}

// A metric a side has no scores of is warned of; one neither side has is
// warned of only where asked (the command line's -m), not on the BD-rate tab,
// whose n/a column says it.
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

// Found by an independent review (2026-12-01): CVVDP scores whole seconds, so
// its range of an aligned pair's common length ends at the nearest second:
// [0, 1920] of a 1,930-frame test video at 24 fps. That is all of it, as in a
// run with no range; a part of it is still refused.
TEST(BdRate, AnAlignedPairWithCvvdpIsStillTheWholeTestVideo) {
    ComparisonResult result;
    result.distorted_info.fps = 24;
    result.distorted_info.duration = 1930.0 / 24;
    result.distorted_info.nb_frames = 1930;
    result.distorted_info.bit_rate = 2000000;
    result.source_info = result.distorted_info;
    result.source_info.nb_frames = 2400;
    const ComparedRange common{0, 1930, RangeUnit::frames};  // the alignment's range
    FrameMetricResult psnr{"psnr", {0, 1}, {0.0, 0.1}, {40.0F, 41.0F}, {}};
    psnr.provenance.parameters["range_frames"] = "[0,1930]";
    result.metric_results.add(psnr);
    EXPECT_EQ(rate_refusal(result), RateRefusal::none);
    // CVVDP's part of that range, as a run marks it.
    const ComparedRange seconds = cvvdp_seconds(common, 24.0, 2400, 1930, 0, 0);
    const auto [first, end] = compared_frames(seconds, 24.0);
    SequenceMetricResult cvvdp;
    cvvdp.key = "cvvdp";
    cvvdp.score = 9.7;
    cvvdp.provenance.parameters["range_frames"] =
        nlohmann::json::array({first, end ? nlohmann::json(*end) : nlohmann::json(nullptr)}).dump();
    result.metric_results.add(cvvdp);
    EXPECT_EQ(rate_refusal(result), RateRefusal::none) << "cvvdp range_frames "
                                                       << cvvdp.provenance.parameters["range_frames"];
    EXPECT_TRUE(scores_cover_whole_test(result));
    EXPECT_TRUE(metric_covers_whole_test(result, "cvvdp"));
    // CVVDP's seconds of a part of it are a part: [0, 1800] of 1,930 frames.
    ComparisonResult part = result;
    SequenceMetricResult short_cvvdp = cvvdp;
    short_cvvdp.provenance.parameters["range_frames"] = "[0,1800]";
    part.metric_results = MetricResultSet{};
    part.metric_results.add(psnr);
    part.metric_results.add(short_cvvdp);
    EXPECT_FALSE(metric_covers_whole_test(part, "cvvdp"));
    EXPECT_EQ(rate_refusal(part), RateRefusal::range);
}

// A sample from further into the reference, scored by CVVDP from its first frame to its last, is all of it wherever
// the reference's seconds fall in it: counted on its own frames, a sample of whole seconds ended up to half a second
// "too early" and went with a part's bitrate.
TEST(BdRate, AWholeSampleWithCvvdpIsTheWholeTestVideo) {
    const auto covers = [](long long lead, long long test_lead, const std::string& range, long long source_frames = 1000,
                           long long test_frames = 240) {
        ComparisonResult result;
        result.source_info.fps = result.distorted_info.fps = 24;
        result.source_info.nb_frames = source_frames;
        result.distorted_info.nb_frames = test_frames;
        result.source_lead_frames = lead;
        result.test_lead_frames = test_lead;
        SequenceMetricResult cvvdp;
        cvvdp.key = "cvvdp";
        cvvdp.provenance.parameters["range_frames"] = range;
        result.metric_results.add(cvvdp);
        return metric_covers_whole_test(result, "cvvdp");
    };
    EXPECT_TRUE(covers(100, 0, "[100,336]"));  // the reference's frames 100 to 339: seconds 4 to 14
    EXPECT_TRUE(covers(110, 0, "[120,350]"));  // 110 to 349: seconds 5 to 15, the last cut short by its end
    EXPECT_FALSE(covers(100, 0, "[100,312]"));  // a second less
    EXPECT_FALSE(covers(100, 0, "[144,336]"));  // from a second on
    EXPECT_FALSE(covers(100, 12, "[100,328]"));  // its own first 12 frames are passed over
    // Up to the end of a reference that ends first is a part of the test video, with a lead and without.
    EXPECT_FALSE(covers(240, 0, "[240,1440]", 1440, 2000));
    EXPECT_FALSE(covers(0, 0, "[0,1008]", 1008, 2000));
}

}  // namespace
}  // namespace vml
