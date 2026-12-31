#include "vml/weak_frames.h"

#include "vml/segment_presets.h"
#include "vml/segment_profiles.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vml {
namespace {

constexpr double fps = 10.0;

// A frame metric scored on `frames`, `score` everywhere but where `at` says.
FrameMetricResult frame_metric(const std::string& key, const std::vector<int>& frames, float score,
                               const std::vector<std::pair<int, float>>& at = {}) {
    FrameMetricResult metric{key, frames, {}, {}, {}};
    for (const int frame : frames) {
        metric.time.push_back(frame / fps);
        const auto point = std::ranges::find(at, frame, &std::pair<int, float>::first);
        metric.values.push_back(point == at.end() ? score : point->second);
    }
    return metric;
}

std::vector<int> every(int step, int last) {
    std::vector<int> frames;
    for (int frame = 0; frame <= last; frame += step) {
        frames.push_back(frame);
    }
    return frames;
}

ScoreSamples samples_of(const FrameMetricResult& metric) { return {metric.frame, metric.time, metric.values, false}; }

// In this gapless 10 fps series, a dip is the first worst value in a window
// extending ten frames either way. Rank only those local extrema, ties in time order.
std::vector<std::size_t> local_dips(const std::vector<float>& scores, MetricDirection direction) {
    const auto worse = [direction](float a, float b) {
        return direction == MetricDirection::higher_is_better ? a < b : a > b;
    };
    constexpr int reach = static_cast<int>(fps);
    const int size = static_cast<int>(scores.size());
    std::vector<std::size_t> dips;
    for (int i = 0; i < size; ++i) {
        const auto first = scores.begin() + std::max(0, i - reach);
        const auto end = scores.begin() + std::min(size, i + reach + 1);
        if (std::min_element(first, end, worse) == scores.begin() + i) {
            dips.push_back(static_cast<std::size_t>(i));
        }
    }
    std::stable_sort(dips.begin(), dips.end(), [&](std::size_t a, std::size_t b) {
        return worse(scores[a], scores[b]);
    });
    return dips;
}

using Spans = std::vector<std::pair<int, int>>;

Spans spans(const std::vector<WeakSegment>& segments) {
    Spans found;
    for (const WeakSegment& segment : segments) {
        found.emplace_back(segment.first_frame, segment.last_frame);
    }
    return found;
}

// One entry per dip, the dip's worst frame, worst first: a run of bad
// frames and a bad frame within 1 s of a worse one are one dip each; NaN
// frames never count; ranges and the metric's direction are respected.
TEST(WeakFrames, WorstFramesGivesEachDipsWorstFrame) {
    const FrameMetricResult vmaf = frame_metric("vmaf", every(1, 59), 95.0F,
                                                {{10, 70.0F}, {11, 50.0F}, {12, 40.0F}, {13, 50.0F}, {14, 70.0F},
                                                 {30, NAN}, {40, 60.0F}, {45, 70.0F}, {58, 80.0F}});
    const auto frames_of = [](const std::vector<WorstFrame>& worst) {
        std::vector<int> frames;
        for (const WorstFrame& frame : worst) {
            frames.push_back(frame.frame);
        }
        return frames;
    };
    // Frame 45 is within 1 s of 40, 58 is not of 45; every frame scoring 95 is
    // within 1 s of a worse one.
    const std::vector<WorstFrame> worst = worst_frames(samples_of(vmaf), MetricDirection::higher_is_better, 10);
    ASSERT_EQ(frames_of(worst), (std::vector<int>{12, 40, 58}));
    EXPECT_DOUBLE_EQ(worst[0].score, 40.0);
    EXPECT_DOUBLE_EQ(worst[0].time, 1.2);
    EXPECT_EQ(frames_of(worst_frames(samples_of(vmaf), MetricDirection::higher_is_better, 2)),
              (std::vector<int>{12, 40}));
    const std::vector<FrameInterval> late{{30, 59}};
    EXPECT_EQ(frames_of(worst_frames(samples_of(vmaf), MetricDirection::higher_is_better, 10, late)),
              (std::vector<int>{40, 58}));
    const std::vector<FrameInterval> missing{{30, 30}};
    EXPECT_TRUE(worst_frames(samples_of(vmaf), MetricDirection::higher_is_better, 1, missing).empty());
    // Butteraugli's worst frames are its highest.
    const FrameMetricResult butteraugli = frame_metric("butteraugli", every(1, 59), 1.0F, {{20, 5.0F}, {50, 3.0F}});
    EXPECT_EQ(frames_of(worst_frames(samples_of(butteraugli), MetricDirection::lower_is_better, 2)),
              (std::vector<int>{20, 50}));
}

TEST(WeakFrames, WorstFramesRankLocalExtremaAndBreakTiesByTime) {
    std::mt19937 random(11);
    std::uniform_int_distribution<int> score(0, 7);
    for (const bool stretches : {false, true}) {
        FrameMetricResult metric = frame_metric("vmaf", every(1, 5999), 95.0F);
        for (float& value : metric.values) {
            value = 60.0F + 5.0F * static_cast<float>(score(random));
        }
        if (stretches) {
            for (int first = 100; first < 5500; first += 1100) {  // five stretches of 300 frames, 30 s each
                std::fill_n(metric.values.begin() + first, 300, 20.0F);
            }
        }
        for (const MetricDirection direction : {MetricDirection::higher_is_better, MetricDirection::lower_is_better}) {
            const auto expected = local_dips(metric.values, direction);
            for (const std::size_t count : {0U, 1U, 10U, 40U}) {
                const auto found = worst_frames(samples_of(metric), direction, count);
                ASSERT_EQ(found.size(), std::min(count, expected.size()));
                for (std::size_t i = 0; i < found.size(); ++i) {
                    EXPECT_EQ(found[i].frame, metric.frame[expected[i]]) << "dip " << i << " of " << count;
                    EXPECT_EQ(found[i].score, metric.values[expected[i]]);
                }
            }
        }
    }
}

// The score shown beside a segment's mean is the end its metric's conditions
// look for: vmaf>98's highest, vmaf<80's lowest; with none, or both, the
// metric's worst (Butteraugli's highest).
TEST(WeakFrames, ASegmentShowsTheEndItsConditionsLookFor) {
    const MetricDefinition& vmaf = metric_definition("vmaf");
    const MetricDefinition& butteraugli = metric_definition("butteraugli");
    const auto end = [](std::vector<WeakCondition> conditions, const MetricDefinition& metric) {
        return segment_end(SegmentRules{std::move(conditions)}, metric);
    };
    EXPECT_EQ(end({{"vmaf", '>', 98.0}}, vmaf), SegmentEnd::highest);
    EXPECT_EQ(end({{"vmaf", '<', 80.0}}, vmaf), SegmentEnd::lowest);
    EXPECT_EQ(end({{"vmaf", '>', 98.0}, {"vmaf", '<', 80.0}}, vmaf), SegmentEnd::lowest);
    EXPECT_EQ(end({}, vmaf), SegmentEnd::lowest);
    EXPECT_EQ(end({{"vmaf", '>', 98.0}}, butteraugli), SegmentEnd::highest);  // none on it: its worst
    EXPECT_EQ(end({{"butteraugli", '<', 1.0}}, butteraugli), SegmentEnd::lowest);
    EXPECT_TRUE(is_worst_end(SegmentEnd::lowest, vmaf));
    EXPECT_FALSE(is_worst_end(SegmentEnd::highest, vmaf));
    EXPECT_TRUE(is_worst_end(SegmentEnd::highest, butteraugli));
    const SegmentMetric scores{"vmaf", 98.1, 99.4, 98.7};
    EXPECT_EQ(segment_end_value(scores, SegmentEnd::highest), 99.4);
    EXPECT_EQ(segment_end_value(scores, SegmentEnd::lowest), 98.1);
}

TEST(WeakFrames, WeakSegmentsFollowTheRules) {
    MetricResultSet results;
    results.add(frame_metric(
        "vmaf", every(1, 59), 95.0F,
        {{10, 80.0F}, {11, 80.0F}, {12, 40.0F}, {13, 80.0F}, {14, 80.0F}, {17, 85.0F}, {18, 85.0F}}));
    results.add(frame_metric("psnr", every(5, 59), 45.0F, {{10, 25.0F}, {15, 20.0F}}));  // a subsample
    results.add(SequenceMetricResult{"cvvdp", 0.0, {}, every(10, 59), {0, 1, 2, 3, 4, 5},
                                     {9.8F, 8.0F, 9.8F, 9.8F, 9.8F, 8.0F}});
    const WeakCondition vmaf_below{"vmaf", '<', 90.0};
    const WeakCondition psnr_below{"psnr", '<', 30.0};
    const auto segments_for = [&results](SegmentRules rules) { return weak_segments(results, rules, fps, 59); };

    EXPECT_EQ(spans(segments_for({{vmaf_below}})), (Spans{{10, 14}, {17, 18}}));
    EXPECT_EQ(spans(segments_for({{vmaf_below}, false, 1, 2})), (Spans{{10, 18}}));  // merge gaps of two
    EXPECT_EQ(spans(segments_for({{vmaf_below}, false, 3})), (Spans{{10, 14}}));     // at least three frames
    // PSNR's samples at 10 and 15 are weak, so 11-14 are too.
    EXPECT_EQ(spans(segments_for({{vmaf_below, psnr_below}})), (Spans{{10, 15}, {17, 18}}));
    const auto all = segments_for({{vmaf_below, psnr_below}, true});
    ASSERT_EQ(spans(all), (Spans{{10, 14}}));
    EXPECT_DOUBLE_EQ(all[0].start_time, 1.0);
    EXPECT_DOUBLE_EQ(all[0].end_time, 1.5);
    ASSERT_EQ(all[0].metrics.size(), 2U);
    EXPECT_EQ(all[0].metrics[0].key, "vmaf");
    EXPECT_EQ(all[0].metrics[0].min, 40.0);
    EXPECT_EQ(all[0].metrics[0].max, 80.0);
    EXPECT_EQ(all[0].metrics[0].mean, 72.0);
    EXPECT_EQ(all[0].metrics[1].min, 25.0);  // PSNR's one sample inside
    // CVVDP's weak seconds cover their frames, the last one to the run's end.
    EXPECT_EQ(spans(segments_for({{{"cvvdp", '<', 9.0}}})), (Spans{{10, 19}, {50, 59}}));
    SegmentRules ranged{{{"cvvdp", '<', 9.0}}};
    ranged.ranges = {{15, 52}};
    EXPECT_EQ(spans(segments_for(ranged)), (Spans{{15, 19}, {50, 52}}));
}

// Frame 15 meets both conditions. Frame 40 meets just one and falls outside every qualifying segment.
TEST(WeakFrames, EachConditionsFramesAreCounted) {
    ComparisonResult result;
    result.fps = fps;
    result.compared_frame_count = 60;
    auto& results = result.metric_results;
    auto vmaf = frame_metric("vmaf", every(1, 59), 95.0F);
    std::fill_n(vmaf.values.begin() + 10, 10, 80.0F);
    results.add(vmaf);
    results.add(frame_metric("ssimulacra2", every(1, 59), 80.0F, {{40, 55.0F}, {15, 50.0F}}));
    SegmentRules rules{{{"vmaf", '<', 85.0}, {"ssimulacra2", '<', 60.0}}, false, 6};
    const auto segments = weak_segments(results, rules, fps, 59);
    ASSERT_EQ(spans(segments), (Spans{{10, 19}}));
    EXPECT_EQ(segments[0].condition_frames, (std::vector<long long>{10, 1}));
    using Json = nlohmann::ordered_json;
    const auto json = Json::parse(video_segments_file(result, rules, true, false).json);
    const auto& first = json.at("segments").at(0);
    EXPECT_EQ(first.at("weak_by"), Json::array({"vmaf<85", "ssimulacra2<60"}));
    EXPECT_EQ(first.at("condition_frames"), Json({{"vmaf<85", 10}, {"ssimulacra2<60", 1}}));
    EXPECT_EQ(json.at("segment_count"), 1);
    EXPECT_EQ(json.at("weak_frames"), 10);
    EXPECT_DOUBLE_EQ(json.at("weak_seconds").get<double>(), 10 / fps);
    EXPECT_DOUBLE_EQ(json.at("weak_percent").get<double>(), 100.0 * 10 / 60);
    EXPECT_EQ(json.at("condition_counts"),
              Json::array({{{"condition", "vmaf<85"}, {"holds", 10}, {"in_segments", 10}},
                           {{"condition", "ssimulacra2<60"}, {"holds", 2}, {"in_segments", 1}}}));
    // Every condition required: no frame holds both but 15, a run of one.
    rules.all = true;
    const std::vector<WeakSegment> none = weak_segments(results, rules, fps, 59);
    EXPECT_TRUE(none.empty());
    EXPECT_EQ(condition_counts(results, rules, 59, none).at(0).in_segments, 0);
    // A condition on a metric without scores holds nowhere.
    rules = SegmentRules{{{"vmaf", '<', 85.0}, {"cvvdp", '<', 9.0}}};
    const std::vector<WeakSegment> some = weak_segments(results, rules, fps, 59);
    ASSERT_EQ(some.size(), 1u);
    EXPECT_EQ(some[0].condition_frames, (std::vector<long long>{10, 0}));
    EXPECT_EQ(condition_counts(results, rules, 59, some).at(1).holds, 0);
}

// The two exports, and the conditions they are read from.
TEST(WeakFrames, ExportsAndConditionsRead) {
    SegmentRules rules{{*parse_weak_condition("vmaf<90")}};
    rules.min_frames = 2;
    const std::vector<WeakSegment> segments{{10, 14, 1.0, 1.5, {{"vmaf", 40.0, 80.0, 72.0}}, {5}},
                                            {30, 31, 3.0, 3.2, {{"vmaf", 85.5, 86.0, std::nullopt}}, {2}}};
    EXPECT_EQ(segments_csv(segments, rules),
              "first_frame,last_frame,start_time,end_time,frames,vmaf_min,vmaf_max,vmaf_mean\r\n"
              "10,14,1.0,1.5,5,40.0,80.0,72.0\r\n"
              "30,31,3.0,3.2,2,85.5,86.0,\r\n");
    EXPECT_EQ(segments_json(segments, rules).dump(),
              R"({"conditions":["vmaf<90"],"combine":"any","min_frames":2,"merge_frames":0,"ranges":[],)"
              R"("segments":[{"first_frame":10,"last_frame":14,"start_time":1.0,"end_time":1.5,"frames":5,)"
              R"("metrics":{"vmaf":{"min":40.0,"max":80.0,"mean":72.0}},)"
              R"("weak_by":["vmaf<90"],"condition_frames":{"vmaf<90":5}},)"
              R"({"first_frame":30,"last_frame":31,"start_time":3.0,"end_time":3.2,"frames":2,)"
              R"("metrics":{"vmaf":{"min":85.5,"max":86.0,"mean":null}},)"
              R"("weak_by":["vmaf<90"],"condition_frames":{"vmaf<90":2}}]})");

    // Their names: the conditions' metrics, each once, in their order.
    EXPECT_EQ(segments_file_suffix(rules), "vmaf.segments");
    const SegmentRules several{{*parse_weak_condition("ssimulacra2<70"), *parse_weak_condition("vmaf<90"),
                                *parse_weak_condition("ssimulacra2<50"), *parse_weak_condition("vmaf_neg<88")}};
    EXPECT_EQ(segments_file_suffix(several), "ssimulacra2+vmaf+vmaf_neg.segments");

    // The rules Settings keeps: an unreadable condition, or one on a metric
    // the app does not have, left out; a shortest segment below 1 and a gap
    // below 0 taken as 1 and 0.
    const SegmentRules saved =
        saved_segment_rules({"vmaf<90", "vmaf<", "nometric<5", "butteraugli>2.5"}, true, 0, -4);
    EXPECT_EQ(condition_texts(saved.conditions), (std::vector<std::string>{"vmaf<90", "butteraugli>2.5"}));
    EXPECT_TRUE(saved.all);
    EXPECT_EQ(saved.min_frames, 1);
    EXPECT_EQ(saved.merge_frames, 0);

    const std::optional<WeakCondition> above = parse_weak_condition("butteraugli>2.5");
    ASSERT_TRUE(above);
    EXPECT_EQ(above->key, "butteraugli");
    EXPECT_TRUE(above->is_weak(3.0));
    EXPECT_FALSE(above->is_weak(2.5));
    EXPECT_FALSE(above->is_weak(NAN));
    EXPECT_EQ(above->text(), "butteraugli>2.5");
    for (const char* wrong : {"vmaf", "vmaf<", "<90", "vmaf<90x", "vmaf=90", "vmaf<inf"}) {
        EXPECT_FALSE(parse_weak_condition(wrong)) << wrong;
    }
}

// Worst frames exported: rank, frame, time and every scored metric's score
// at the frame, in the registry's order (empty, or null, where it has none).
TEST(WeakFrames, WorstFramesExportEveryMetricsScore) {
    MetricResultSet results;
    // Butteraugli peaks at 9, so reusing VMAF's top frame in the report would be wrong.
    results.add(frame_metric("butteraugli", every(1, 19), 1.0F, {{9, 5.0F}, {15, 4.5F}}));
    const auto vmaf = frame_metric("vmaf", every(1, 19), 95.0F, {{3, 60.0F}, {15, 40.0F}});
    results.add(vmaf);
    const auto worst = worst_frames(samples_of(vmaf), MetricDirection::higher_is_better, 10);
    ASSERT_EQ(worst.size(), 2U);
    EXPECT_EQ(worst_frames_csv(results, worst),
              "rank,frame,time,vmaf,butteraugli\r\n"
              "1,15,1.5,40.0,4.5\r\n"
              "2,3,0.3,60.0,1.0\r\n");
    const auto check_header = [](nlohmann::ordered_json& document, const char* format) {
        SCOPED_TRACE(format);
        ASSERT_FALSE(document.empty());
        EXPECT_EQ(document.begin().key(), "app");
        EXPECT_EQ(document.at("format"), format);
        for (const char* key : {"app", "version", "commit", "format"}) EXPECT_EQ(document.erase(key), 1U);
    };
    auto json = worst_frames_json(results, "vmaf", worst, 10, {{0, 19}});
    check_header(json, "worst-frames-1");
    EXPECT_EQ(json.dump(),
              R"({"metric":"vmaf","dips":10,"ranges":[{"first_frame":0,"last_frame":19}],"worst_frames":[)"
              R"({"rank":1,"frame":15,"time":1.5,"scores":{"vmaf":40.0,"butteraugli":4.5}},)"
              R"({"rank":2,"frame":3,"time":0.3,"scores":{"vmaf":60.0,"butteraugli":1.0}}]})");
    EXPECT_EQ(worst_frames_file_suffix("vmaf"), "vmaf.worst");

    // Every metric's, for the archive: Butteraugli's worst is its highest.
    auto [report, report_csv] = worst_frames_reports(results, 1, true, true);
    EXPECT_EQ(report_csv,
              "metric,rank,frame,time,vmaf,butteraugli\r\n"
              "vmaf,1,15,1.5,40.0,4.5\r\n"
              "butteraugli,1,9,0.9,95.0,5.0\r\n");
    check_header(report, "worst-frames-report-1");
    EXPECT_EQ(report.dump(),
              R"({"dips":1,"metrics":[{"metric":"vmaf","worst_frames":[)"
              R"({"rank":1,"frame":15,"time":1.5,"scores":{"vmaf":40.0,"butteraugli":4.5}}]},)"
              R"({"metric":"butteraugli","worst_frames":[)"
              R"({"rank":1,"frame":9,"time":0.9,"scores":{"vmaf":95.0,"butteraugli":5.0}}]}]})");
}

TEST(WeakFrames, MergingAndPercentagesRespectTheSelectedFrames) {
    ComparisonResult result;
    result.fps = fps;
    result.compared_frame_count = 3;
    result.metric_results.add(frame_metric("vmaf", {0, 1, 2}, 70));
    SegmentRules rules{{{"vmaf", '<', 85}}, false, 1, 1, {{0, 0}, {2, 2}}};
    const auto check = [&](const Spans& expected, int frames) {
        const auto measured = evaluate_segments(result, rules);
        const auto legacy = weak_segments(result, rules);
        EXPECT_EQ(spans(measured.segments), expected);
        EXPECT_EQ(spans(legacy), expected);
        EXPECT_EQ(measured.coverage.frames_evaluated, frames);
        ASSERT_EQ(measured.counts.size(), 1U);
        EXPECT_EQ(measured.counts.front().in_segments, frames);
        const auto json = evaluated_segments_json(result, measured, true);
        EXPECT_EQ(json.at("weak_frames"), frames);
        EXPECT_EQ(json.at("weak_percent"), 100);
        const auto report = nlohmann::ordered_json::parse(video_segments_file(result, rules, true, false).json);
        EXPECT_EQ(report.at("weak_percent"), 100);
        EXPECT_EQ(report.at("condition_counts"), json.at("condition_counts"));
        const auto counts = condition_counts(result, rules, legacy);
        ASSERT_EQ(counts.size(), measured.counts.size());
        EXPECT_EQ(counts.front().holds, measured.counts.front().holds);
        EXPECT_EQ(counts.front().in_segments, measured.counts.front().in_segments);
    };
    check({{0, 0}, {2, 2}}, 2);
    rules.min_frames = 2;
    EXPECT_TRUE(evaluate_segments(result, rules).segments.empty());
    rules.ranges = {{1, 2}, {0, 1}, {1, 1}};
    check({{0, 2}}, 3);
    rules.ranges = {{2, 2}, {0, 1}};
    check({{0, 2}}, 3);
}

TEST(WeakFrames, AllNeedsJointSamplesEvenWhenWeakBridgesOverlap) {
    ComparisonResult result;
    result.fps = fps;
    result.compared_frame_count = 4;
    result.metric_results.add(frame_metric("vmaf", {0, 2}, 70));
    result.metric_results.add(frame_metric("psnr", {1, 3}, 25));
    SegmentRules rules{{{"vmaf", '<', 60}, {"psnr", '<', 20}}, true};
    const auto healthy = evaluate_segments(result, rules);
    EXPECT_TRUE(healthy.segments.empty());
    EXPECT_EQ(healthy.coverage.frames_evaluated, 0);

    rules.conditions = {{"vmaf", '<', 85}, {"psnr", '<', 30}};
    const auto all = evaluate_segments(result, rules);
    EXPECT_EQ(all.coverage.conditions_evaluated, 2U);
    EXPECT_EQ(all.coverage.frames_evaluated, 0);
    EXPECT_TRUE(all.coverage.left_out.empty());
    EXPECT_TRUE(all.segments.empty());
    EXPECT_TRUE(weak_segments(result, rules).empty());
    rules.all = false;
    const auto any = evaluate_segments(result, rules);
    EXPECT_EQ(any.coverage.frames_evaluated, 4);
    EXPECT_EQ(spans(any.segments), (Spans{{0, 3}}));

    // Frame 0 has no usable PSNR. The only common frame is 2.
    result.metric_results.add(frame_metric("psnr", {0, 1, 2}, 25, {{0, NAN}}));
    rules.all = true;
    const auto joint = evaluate_segments(result, rules);
    EXPECT_EQ(joint.coverage.frames_evaluated, 1);
    EXPECT_EQ(spans(joint.segments), (Spans{{1, 2}}));
    EXPECT_EQ(spans(weak_segments(result, rules)), spans(joint.segments));
}

TEST(WeakFrames, EvaluatedFramesExcludeBridgedGapsAndMissingSamples) {
    ComparisonResult result;
    result.fps = fps;
    result.compared_frame_count = 7;
    result.metric_results.add(frame_metric("vmaf", {0, 3, 6}, 70, {{3, 85.0F}, {6, NAN}}));
    SegmentRules rules{{{"vmaf", '<', 80}, {"vmaf", '<', 90}}};
    const auto all = evaluate_segments(result, rules);
    EXPECT_EQ(all.coverage.conditions_evaluated, 2U);
    EXPECT_EQ(all.coverage.frames_evaluated, 2);
    EXPECT_EQ(spans(all.segments), (Spans{{0, 3}}));
    // Only the less restrictive threshold bridges the gap between the two scores.
    ASSERT_EQ(all.counts.size(), 2U);
    EXPECT_EQ(all.counts[0].holds, 1);
    EXPECT_EQ(all.counts[0].in_segments, 1);
    EXPECT_EQ(all.counts[1].holds, 4);
    EXPECT_EQ(all.counts[1].in_segments, 4);

    rules.ranges = {{1, 2}, {6, 6}};
    const auto none = evaluate_segments(result, rules);
    EXPECT_EQ(none.coverage.frames_evaluated, 0);
    EXPECT_EQ(none.coverage.left_out.size(), 2U);
    EXPECT_TRUE(none.segments.empty());
    EXPECT_TRUE(weak_segments(result, rules).empty());
    const auto excluded = condition_counts(result, rules, {});
    ASSERT_EQ(excluded.size(), 2U);
    for (const auto& count : excluded) {
        EXPECT_EQ(count.holds, 0);
        EXPECT_EQ(count.in_segments, 0);
    }

    result.metric_results.add(SequenceMetricResult{"cvvdp", 7.5, {}, {0, 5}, {0.0, 0.5}, {7.0F, 8.0F}});
    rules.conditions.push_back({"cvvdp", '<', 8});
    const auto seconds = evaluate_segments(result, rules);
    EXPECT_EQ(seconds.coverage.conditions_evaluated, 1U);
    EXPECT_EQ(seconds.coverage.frames_evaluated, 3);
    ASSERT_EQ(seconds.segments.size(), 1U);
    EXPECT_EQ(seconds.segments.front().frames(), 2);
    EXPECT_EQ(spans(weak_segments(result, rules)), spans(seconds.segments));
    rules.ranges.clear();
    rules.all = true;
    EXPECT_EQ(evaluate_segments(result, rules).coverage.frames_evaluated, 2);
}

// The report of several videos: the rules once, then each video's segments
// with its name, files and counts; as CSV, segments_csv's rows led by the
// video and its reference (a name with a comma quoted).
TEST(WeakFrames, ReportHoldsEveryVideosSegments) {
    ComparisonResult first;
    first.fps = fps;
    first.metric_results.add(frame_metric("vmaf", every(1, 19), 95.0F, {{3, 80.0F}, {4, 70.0F}, {12, 85.0F}}));
    ComparisonResult second;
    second.fps = fps;
    second.metric_results.add(frame_metric("vmaf", every(1, 19), 95.0F));
    SegmentRules rules{{*parse_weak_condition("vmaf<90")}};
    rules.ranges = {{0, 5}};  // a dialog's range is not the report's
    const std::vector<SegmentsReportVideo> videos{{"a, b", "D:/a, b.mkv", "D:/ref.mkv", &first},
                                                  {"c", "D:/c.mkv", "D:/ref.mkv", &second}};
    const auto [report, csv] = weak_segment_reports(videos, rules, true, true);
    EXPECT_EQ(report["conditions"], nlohmann::ordered_json::array({"vmaf<90"}));
    EXPECT_EQ(report["combine"], "any");
    EXPECT_FALSE(report.contains("ranges"));
    ASSERT_EQ(report["videos"].size(), 2U);
    const nlohmann::ordered_json& a = report["videos"][0];
    EXPECT_EQ(a["name"], "a, b");
    EXPECT_EQ(a["path"], "D:/a, b.mkv");
    EXPECT_EQ(a["reference"], "D:/ref.mkv");
    EXPECT_EQ(a["segment_count"], 2);
    EXPECT_EQ(a["weak_frames"], 3);
    EXPECT_EQ(a["segments"][1]["first_frame"], 12);
    EXPECT_EQ(report["videos"][1]["segment_count"], 0);
    EXPECT_TRUE(report["videos"][1]["segments"].empty());

    EXPECT_EQ(csv,
              "\xEF\xBB\xBF"
              "video,reference,first_frame,last_frame,start_time,end_time,frames,vmaf_min,vmaf_max,vmaf_mean\r\n"
              "\"a, b\",D:/ref.mkv,3,4,0.3,0.5,2,70.0,80.0,75.0\r\n"
              "\"a, b\",D:/ref.mkv,12,12,1.2,1.3,1,85.0,85.0,85.0\r\n");

    // Each threshold has its own mask, but a metric contributes only one set of CSV columns.
    rules.conditions.push_back(*parse_weak_condition("vmaf<75"));
    const auto two = weak_segment_reports(videos, rules, true, false);
    EXPECT_TRUE(two.csv.empty());
    EXPECT_EQ(two.json["videos"][0]["segments"][0]["condition_frames"],
              nlohmann::ordered_json({{"vmaf<90", 2}, {"vmaf<75", 1}}));
    const auto table = weak_segment_reports(videos, rules, false, true);
    EXPECT_TRUE(table.json.is_null());
    EXPECT_EQ(table.csv, csv);

    // Issue #132: every condition must hold, one on a metric no video has:
    // it is left out (and said), not taken as weak nowhere.
    SegmentRules every{{*parse_weak_condition("vmaf<90"), *parse_weak_condition("cvvdp<9")}};
    every.all = true;
    const auto strict = weak_segment_reports(videos, every, true, false).json;
    EXPECT_EQ(strict["videos"][0]["segment_count"], 2);
    EXPECT_EQ(strict["videos"][0]["left_out"], nlohmann::ordered_json::array({"cvvdp<9"}));
}

// Weak segment profiles: Default from the weak_segment_* settings, then the
// others in their saved order (one without a name, or with Default's or
// another's in any case, left out); looked up in any case; the one in use
// Default where its name is none's; kept back in the same places.
TEST(WeakFrames, ProfilesAreKeptInSettings) {
    Settings settings;
    settings.weak_segment_conditions = {"vmaf<90"};
    settings.weak_segment_profiles_json =
        R"([{"name": " Animation ", "conditions": ["vmaf<93", "ssimulacra2<75"], "min_frames": 2},)"
        R"( {"name": "default", "conditions": ["psnr<30"]}, {"conditions": ["psnr<30"]},)"
        R"( {"name": "ANIMATION", "conditions": ["psnr<30"]}, {"name": "Film", "all": true, "merge_frames": -3}])";
    std::vector<std::string> names;
    for (const SegmentProfile& profile : segment_profiles(settings)) {
        names.push_back(profile.name);
    }
    EXPECT_EQ(names, (std::vector<std::string>{"", "Animation", "Film"}));
    const std::optional<SegmentProfile> animation = segment_profile_named(settings, "animation");
    ASSERT_TRUE(animation);
    EXPECT_EQ(condition_texts(animation->rules.conditions), (std::vector<std::string>{"vmaf<93", "ssimulacra2<75"}));
    EXPECT_EQ(animation->rules.min_frames, 2);
    EXPECT_EQ(segment_profile_named(settings, "Film")->rules.merge_frames, 0);
    EXPECT_FALSE(segment_profile_named(settings, "Anime"));
    EXPECT_EQ(segment_profile_named(settings, "Default")->name, "");

    EXPECT_EQ(segment_profile_in_use(settings).name, "");
    settings.weak_segment_profile = "film";
    EXPECT_EQ(segment_profile_in_use(settings).name, "Film");
    settings.weak_segment_profile = "gone";
    EXPECT_EQ(segment_profile_in_use(settings).name, "");

    store_segment_profile(settings, "Film", SegmentRules{{*parse_weak_condition("ssimulacra2<60")}});
    store_segment_profile(settings, "HDR", SegmentRules{{*parse_weak_condition("cvvdp<9")}});
    store_segment_profile(settings, "", SegmentRules{{*parse_weak_condition("vmaf<88")}});
    EXPECT_EQ(settings.weak_segment_conditions, std::vector<std::string>{"vmaf<88"});
    EXPECT_EQ(condition_texts(segment_profile_named(settings, "Film")->rules.conditions),
              std::vector<std::string>{"ssimulacra2<60"});
    EXPECT_EQ(segment_profiles(settings).size(), 4U);  // Default, Animation, Film, HDR

    EXPECT_TRUE(segment_profile_name_free(segment_profiles(settings), "Grain"));
    for (const char* taken : {"", "  ", "Default", "hdr", " Animation", "Film, 35mm"}) {
        EXPECT_FALSE(segment_profile_name_free(segment_profiles(settings), taken)) << taken;
    }
}

// The presets: each with a key of its own, conditions on metrics the app
// has, each the way its metric's direction reads them (as the window's
// editor would save them), within the metric's scale, and options a profile
// can hold; found by key or name in any case.
TEST(WeakFrames, PresetsAreProfilesTheAppCanUse) {
    std::vector<std::string_view> keys;
    for (const SegmentPreset& preset : segment_presets()) {
        SCOPED_TRACE(std::string(preset.key));
        EXPECT_EQ(std::count(keys.begin(), keys.end(), preset.key), 0);
        keys.push_back(preset.key);
        ASSERT_FALSE(preset.rules.conditions.empty());
        for (const WeakCondition& condition : preset.rules.conditions) {
            const MetricDefinition* metric = find_metric(condition.key);
            ASSERT_NE(metric, nullptr) << condition.key;
            EXPECT_EQ(condition.comparison, metric->direction == MetricDirection::lower_is_better ? '>' : '<');
            EXPECT_GT(condition.threshold, 0.0);
            EXPECT_LE(condition.threshold, 100.0);
        }
        EXPECT_GE(preset.rules.min_frames, 1);
        EXPECT_GE(preset.rules.merge_frames, 0);
        // Kept as a profile and read back unchanged.
        Settings settings;
        store_segment_profile(settings, "P", preset.rules);
        const SegmentRules back = segment_profile_named(settings, "P")->rules;
        EXPECT_EQ(condition_texts(back.conditions), condition_texts(preset.rules.conditions));
        EXPECT_EQ(back.min_frames, preset.rules.min_frames);
        EXPECT_EQ(back.merge_frames, preset.rules.merge_frames);
    }
    EXPECT_EQ(keys.size(), 6U);
    ASSERT_NE(segment_preset(" Grainy Film "), nullptr);
    EXPECT_EQ(segment_preset(" Grainy Film ")->key, "grainy-film");
    EXPECT_EQ(segment_preset("HDR")->key, "hdr");
    EXPECT_EQ(segment_preset("anime"), nullptr);
}

// The window's helpers: a frame's score (a per-frame metric only at its
// own frames, a per-second one over its second), the run's last frame
// (the count compared, though the last sample is earlier), and the
// condition the Worst Frames tab starts from.
TEST(WeakFrames, ScoreAtLastFrameAndDefaultCondition) {
    const FrameMetricResult vmaf = frame_metric("vmaf", every(2, 8), 90.0F, {{4, NAN}});
    const ScoreSamples frames = samples_of(vmaf);
    EXPECT_EQ(score_at(frames, 2), 90.0);
    EXPECT_FALSE(score_at(frames, 3));  // not sampled
    EXPECT_FALSE(score_at(frames, 4));  // NaN
    EXPECT_FALSE(score_at(frames, -1));
    ScoreSamples seconds = frames;
    seconds.per_second = true;
    EXPECT_EQ(score_at(seconds, 3), 90.0);

    ComparisonResult result;
    result.metric_results.add(vmaf);
    result.compared_frame_count = 10;
    EXPECT_EQ(last_compared_frame(result), 9);
    result.compared_frame_count = 0;
    EXPECT_EQ(last_compared_frame(result), 8);

    EXPECT_EQ(default_weak_condition(metric_definition("vmaf")).text(), "vmaf<85");
    EXPECT_EQ(default_weak_condition(metric_definition("butteraugli")).text(), "butteraugli>2");
    EXPECT_EQ(default_weak_condition(metric_definition("cvvdp")).text(), "cvvdp<9");
    // A metric without score bands starts from its kin's, on its scale: "<9"
    // made every frame of MS-SSIM (0 to 1) weak, and none of PSNR-HVS-M's.
    EXPECT_EQ(default_weak_condition(metric_definition("ms_ssim")).text(), "ms_ssim<0.97");
    EXPECT_EQ(default_weak_condition(metric_definition("ms_ssim_yuv_u")).text(), "ms_ssim_yuv_u<0.97");
    EXPECT_EQ(default_weak_condition(metric_definition("psnr_hvs")).text(), "psnr_hvs<35");
    EXPECT_EQ(default_weak_condition(metric_definition("cambi")).text(), "cambi>5");
    // Bands of a metric whose low scores are the good ones: '<' says good there, and weak starts at the first '>'.
    static constexpr std::array<Threshold, 4> low_is_good{{{'<', 1.0}, {'<', 2.0}, {'>', 3.0}, {'>', 6.0}}};
    MetricDefinition lower_is_better = metric_definition("cambi");
    lower_is_better.thresholds = low_is_good;
    lower_is_better.weak_limit.reset();
    EXPECT_EQ(default_weak_condition(lower_is_better).text(), "cambi>3");
    for (const MetricDefinition& metric : metrics()) {
        if (metric.key != "cvvdp") {
            EXPECT_NE(default_weak_condition(metric).threshold, 9.0) << metric.key;  // CVVDP's JOD alone
        }
    }
}

// KI-34: the one choice of the window's exports and the command line's
// --segments saved where a profile has no condition on the metrics scored,
// none at all included: the metric shown's starting condition where it is
// scored, else the first scored's; nothing where one of the profile's is.
TEST(WeakFrames, StartingConditionIsTakenWhereNoConditionIsOnAMetricScored) {
    const auto taken = [](const std::vector<WeakCondition>& conditions, const std::vector<std::string>& keys) {
        const std::optional<WeakCondition> start = starting_condition_for(conditions, keys, "vmaf");
        return start ? start->text() : std::string("none");
    };
    EXPECT_EQ(taken({}, {"psnr", "ssim"}), "psnr<35");
    EXPECT_EQ(taken({}, {"psnr", "vmaf"}), "vmaf<85");
    EXPECT_EQ(taken({{"cvvdp", '<', 9.0}}, {"psnr"}), "psnr<35");
    EXPECT_EQ(taken({{"cvvdp", '<', 9.0}, {"psnr", '<', 30.0}}, {"psnr"}), "none");
    EXPECT_EQ(taken({}, {}), "none");
    EXPECT_EQ(taken({}, {"no_such_metric"}), "none");
}

// The profile in use is followed through a rename and a delete; another one's rename or delete leaves it in use.
TEST(SegmentProfiles, RenameAndDeleteKeepTrackOfTheProfileInUse) {
    Settings settings;
    store_segment_profile(settings, "Film", SegmentRules{{*parse_weak_condition("vmaf<70")}});
    store_segment_profile(settings, "Anime", SegmentRules{{*parse_weak_condition("vmaf<80")}});
    settings.weak_segment_profile = "Film";
    rename_segment_profile(settings, "Film", "Cinema");
    EXPECT_EQ(segment_profile_in_use(settings).name, "Cinema");
    EXPECT_EQ(condition_texts(segment_profile_in_use(settings).rules.conditions), std::vector<std::string>{"vmaf<70"});
    rename_segment_profile(settings, "Anime", "Cartoon");
    EXPECT_EQ(segment_profile_in_use(settings).name, "Cinema");
    delete_segment_profile(settings, "Cartoon");
    EXPECT_EQ(segment_profile_in_use(settings).name, "Cinema");
    delete_segment_profile(settings, "");  // Default stays
    delete_segment_profile(settings, "Cinema");
    EXPECT_EQ(segment_profile_in_use(settings).name, "");
    EXPECT_EQ(segment_profiles(settings).size(), 1U);
}

}  // namespace
}  // namespace vml
