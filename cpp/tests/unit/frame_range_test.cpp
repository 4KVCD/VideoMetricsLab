// Boundaries use reference frame numbers. Decode windows include the context required by temporal metrics.
#include "vml/frame_range.h"

#include <gtest/gtest.h>

#include <optional>
#include <utility>

#include <nlohmann/json.hpp>

#include "vml/analysis_request.h"
#include "vml/geometry.h"
#include "vml/options.h"
#include "vml/run_json.h"

namespace vml {
namespace {

constexpr double film = 24000.0 / 1001.0;
constexpr double ntsc = 30000.0 / 1001.0;
using enum RangeUnit;

// Near exact boundaries (e.g. frame 24000 at second 1001), use CVVDP's convention on both sides.
TEST(FrameRange, SecondsIncludeTheirFirstFrameAndExcludeTheNextSecond) {
    for (const double fps : {film, 24.0, 25.0, ntsc, 60.0, 0.5, 3.0}) {
        SCOPED_TRACE(fps);
        for (const long long second : {1, 2, 59, 1001, 6000}) {
            const auto first = first_frame_of_second(second, fps);
            EXPECT_GE(second_of_frame(first, fps), second) << second;
            EXPECT_LT(second_of_frame(first - 1, fps), second) << second;
        }
    }
    EXPECT_EQ(first_frame_of_second(0, film), 0);
    EXPECT_EQ(first_frame_of_second(10, 24), 240);
    EXPECT_EQ(first_frame_of_second(3, 0.5), 2);
    EXPECT_EQ(end_second_of(288, film), 12);  // lasts 12.012 s, but no frame in second 12
    EXPECT_EQ(end_second_of(300, film), 13);
    EXPECT_EQ(end_second_of(288, 24), 12);
    EXPECT_EQ(end_second_of(289, 24), 13);
    EXPECT_EQ(end_second_of(0, 24), 0);
    for (const double fps : {film, 24.0, 0.5}) {
        for (const long long count : {1, 287, 288, 300, 1441}) {
            const auto end = end_second_of(count, fps);
            EXPECT_LT(first_frame_of_second(end - 1, fps), count) << fps << " fps, " << count;
            EXPECT_GE(first_frame_of_second(end, fps), count) << fps << " fps, " << count;
        }
    }
}

TEST(FrameRange, ScoreProvenancePreservesBoundariesAndPartialSeconds) {
    MetricProvenance saved;
    EXPECT_FALSE(scored_frames(saved, film));
    const ComparedRange ranges[] = {{0, 13}, {20, 30}, {3599, 3600}, {40, 0}, {100, 220, frames}, {101, 0, frames}};
    for (const auto& range : ranges) {
        mark_range(saved, frame_range(range, film, 1, true));
        EXPECT_EQ(scored_frames(saved, film), range);
    }
    mark_range(saved, frame_range(0, 13, film, 1, false), 300);
    EXPECT_EQ(scored_seconds(saved, film), std::pair(0LL, 13LL));
    EXPECT_EQ(scored_frames(saved, film), (ComparedRange{0, 300, frames}));
    EXPECT_FALSE(scored_frames(saved, 0));
    for (const char* invalid : {"[", "[24]", "[null,30]"}) {
        saved.parameters["range_frames"] = invalid;
        EXPECT_FALSE(scored_frames(saved, film)) << invalid;
    }
}

TEST(FrameRange, DecodesTheFramesItsMetricsLookAt) {
    const auto entire = frame_range(0, 0, 24.0, 1, true);
    const auto first = frame_range(0, 30, 24.0, 1, true);
    const auto tail = frame_range(10, 0, 24.0, 1, true);
    EXPECT_EQ(entire, (FrameRange{0, std::nullopt, 0, std::nullopt}));
    EXPECT_EQ(first, (FrameRange{0, 720, 0, 721}));
    EXPECT_EQ(tail, (FrameRange{240, std::nullopt, 216, std::nullopt}));
    EXPECT_TRUE(entire.whole());
    EXPECT_FALSE(first.whole());
    EXPECT_FALSE(tail.whole());
    EXPECT_EQ(frame_range(10, 30, 24.0, 1, true), (FrameRange{240, 720, 216, 721}));
    EXPECT_EQ(frame_range(10, 30, 24.0, 1, false), (FrameRange{240, 720, 240, 720}));
    EXPECT_EQ(frame_range(10, 30, 3.0, 1, true), (FrameRange{30, 90, 26, 91}));
    EXPECT_EQ(frame_range(1, 2, 1.0, 1, true), (FrameRange{1, 2, 0, 3}));
    EXPECT_EQ(frame_range(10, 30, 24.0, 5, true), (FrameRange{240, 720, 215, 721}));
    EXPECT_EQ(frame_range(10, 30, 24.0, 7, false), (FrameRange{240, 720, 238, 720}));
    const ComparedRange span{100, 220, frames};
    EXPECT_EQ(compared_frames({100, 0, frames}, 50), std::pair(100LL, std::optional<long long>()));
    EXPECT_EQ(frame_range(span, 50, 1, true), (FrameRange{100, 220, 50, 221}));
    EXPECT_EQ(frame_range(span, 50, 1, false), (FrameRange{100, 220, 100, 220}));
    EXPECT_EQ(frame_range({2500, 4250, milliseconds}, 24, 1, true), (FrameRange{60, 102, 36, 103}));
    // Decoding the entire file must not turn either partial score into a whole-file result.
    const auto score_first = union_of(first, tail);
    const auto score_tail = union_of(tail, first);
    EXPECT_EQ(score_first, (FrameRange{0, 720, 0, std::nullopt}));
    EXPECT_EQ(score_tail, (FrameRange{240, std::nullopt, 0, std::nullopt}));
    EXPECT_FALSE(score_first.whole());
    EXPECT_FALSE(score_tail.whole());
    const FrameRange scored{100, 220, 50, 221};
    EXPECT_EQ(union_of(scored, {90, 240, 40, 241}), (FrameRange{100, 220, 40, 241}));
    EXPECT_EQ(union_of(scored, {120, {}, 70, {}}), (FrameRange{100, 220, 50, {}}));
}

TEST(FrameRange, CvvdpRoundsToWholeSecondsInsideThePairedSpan) {
    struct Case {
        ComparedRange range;
        double fps;
        long long source, test;
        Leads leads;
        ComparedRange expected;
    };
    const Case cases[] = {
        {{100, 220, frames}, 50, 500, 500, {}, {2, 4}},
        {{100, 110, frames}, 50, 500, 500, {}, {2, 3}},
        {{0, 10, frames}, 50, 500, 500, {}, {0, 1}},
        {{12, 24, frames}, 24, 480, 480, {}, {0, 1}},  // rounded to empty, take the midpoint's second
        {{400, 0, frames}, 50, 500, 500, {}, {8, 0}},
        {{400, 500, frames}, 50, 500, 450, {}, {8, 9}},
        {{490, 500, frames}, 50, 450, 500, {}, {8, 9}},
        {{0, 0, frames}, 50, 500, 500, {}, {}},
        {{3, 7}, 50, 500, 500, {}, {3, 7}},
        {{44, 300, frames}, ntsc, 900, 900, {}, {1, 10}},
        {{45, 300, frames}, ntsc, 900, 900, {}, {2, 10}},
        {{2500, 4250, milliseconds}, 24, 480, 480, {}, {3, 4}},
        {{100, 220, frames}, 0, 500, 500, {}, {}},
        // The test contains the last 720 frames of the reference. Keep the reference's time base.
        {{1000, 1400, frames}, 24, 1440, 720, {720, 0}, {42, 58}},
        {{1000, 1500, frames}, 24, 1440, 720, {720, 0}, {42, 60}},
        {{1000, 0, frames}, 24, 1440, 720, {720, 0}, {42, 0}},
        {{500, 1000, frames}, 24, 1440, 730, {710, 0}, {29, 42}},
        {{500, 704, frames}, 24, 1440, 740, {700, 0}, {29, 30}},
        {{800, 1000, frames}, 24, 1000, 1000, {0, 100}, {33, 38}},
    };
    for (const auto& row : cases) {
        EXPECT_EQ(cvvdp_seconds(row.range, row.fps, row.source, row.test, row.leads), row.expected)
            << row.range.start << " to " << row.range.end << " at " << row.fps << " fps";
    }
}

// At NTSC rates 1001*k milliseconds falls exactly on a frame. Floating point once advanced it by one.
TEST(FrameRange, AFrameAtAWholeMillisecondIsTheFrameAtThatTime) {
    for (const long long count : {24, 30, 60}) {
        const double fps = static_cast<double>(count) * 1000 / 1001;
        for (long long k = 1; k < (count == 24 ? 200000 / 24 : 20000); ++k) {
            ASSERT_EQ(in_frames_at({1001 * k, 0, milliseconds}, fps).start, count * k) << fps << " " << k;
        }
    }
}

TEST(FrameRange, MillisecondsSelectFramesByTheirDisplayedTime) {
    struct Case {
        long long start_ms, end_ms;
        double fps;
        long long first;
        std::optional<long long> end;
    };
    const Case cases[] = {
        {2500, 4250, 24, 60, 102}, {2510, 0, 24, 61, {}}, {4167, 0, 24, 100, {}},
        {0, 1, 24, 0, 1},  // sub-frame end is distinct from EOF
        // Frames 1438 and 1439 appear as 59.977 s and 60.018 s.
        {60000, 60020, film, 1439, 1440}, {59976, 60019, film, 1438, 1440},
        {59977, 60018, film, 1438, 1439}, {59978, 60018, film, 1439, 1439},
    };
    for (const auto& row : cases) {
        EXPECT_EQ(compared_frames({row.start_ms, row.end_ms, milliseconds}, row.fps), std::pair(row.first, row.end))
            << row.start_ms;
    }
    for (const double fps : {24.0, film, 25.0, ntsc, 50.0, 60000.0 / 1001.0}) {
        EXPECT_EQ(compared_frames({7000, 93000, milliseconds}, fps), compared_frames({7, 93}, fps)) << fps;
    }
    EXPECT_EQ(range_time_text(62500), "0:01:02.500");
    EXPECT_EQ(range_time_text(3723004), "1:02:03.004");
    EXPECT_EQ(range_time_text(5576279), "1:32:56.279");
}

TEST(FrameRange, EachUnitKeepsItsSavedIdentity) {
    // When reading an older request that sets both flags, frames take precedence.
    VmafOptions in_ms;
    in_ms.set_compared_range(ComparedRange{2500, 4000, RangeUnit::milliseconds});
    nlohmann::json request = options_json(in_ms);
    EXPECT_EQ(request["range_in_frames"], false);
    EXPECT_EQ(request["range_in_milliseconds"], true);
    EXPECT_EQ(options_from(request).compared_range(), in_ms.compared_range());
    request["range_in_frames"] = true;
    EXPECT_EQ(options_from(request).range_unit, frames);

    VmafOptions options;
    options.set_time_range(10500, 20000);
    EXPECT_EQ(options.range_time_ms(options.range_end), 20000);
    EXPECT_EQ(options.compared_range(), (ComparedRange{10500, 20000, milliseconds}));
    options.set_time_range(10000, 20000);
    EXPECT_EQ(options.compared_range(), (ComparedRange{10, 20}));
    options.set_time_range(0, 0);
    EXPECT_EQ(options.compared_range(), ComparedRange{});

    VideoInfo video;
    video.fps = 24.0;
    video.duration = 60.0;
    video.width = 1920;
    video.height = 1080;
    const auto identity = [&video](const ComparedRange& range) {
        VmafOptions request_options;
        request_options.set_compared_range(range);
        return analysis_request(request_options, {"psnr"}, {}, CvvdpSettings{}, video, video).recipe.identity().dump();
    };
    // The keys in their saved (sorted) order: the range's end, then its start and unit after the crops.
    const auto saved = [](const std::string& end, const std::string& start_and_unit) {
        return R"({"crop_mode":"auto","duration_limit":)" + end +
               R"(,"manual_distorted_crop":null,"manual_source_crop":null,)" + start_and_unit +
               R"("resample_test":null,"scale_direction":"source_to_distorted"})";
    };
    EXPECT_EQ(identity(ComparedRange{}), saved("0.0", ""));
    EXPECT_EQ(identity(ComparedRange{10, 20, seconds}), saved("20.0", R"("range_start":10.0,)"));
    EXPECT_EQ(identity(ComparedRange{240, 480, frames}),
              saved("480.0", R"("range_start":240.0,"range_unit":"frames",)"));
    EXPECT_EQ(identity(ComparedRange{10500, 20000, milliseconds}),
              saved("20000.0", R"("range_start":10500.0,"range_unit":"milliseconds",)"));
    EXPECT_EQ(identity(ComparedRange{0, 0, frames}), saved("0.0", ""));
}

TEST(FrameRange, SwitchingUnitsRoundTripsDisplayedTimes) {
    const ComparedRange typed{30, 60};
    const ComparedRange film_frames{720, 1439, frames};
    const ComparedRange displayed{30030, 60018, milliseconds};
    EXPECT_EQ(range_in_unit({10, 20}, true, 24), (ComparedRange{240, 480, frames}));
    EXPECT_EQ(range_in_unit({240, 480, frames}, false, 24), (ComparedRange{10, 20}));
    EXPECT_EQ(range_in_unit(typed, true, film), film_frames);
    EXPECT_EQ(range_in_unit(film_frames, false, film), displayed);
    EXPECT_EQ(range_in_unit(displayed, true, film), film_frames);
    for (const double fps : {film, 24.0, 25.0, ntsc, 50.0, 60000.0 / 1001.0, 120.0}) {
        for (long long frame = 1; frame < 20000; frame += 7) {
            const std::optional<ComparedRange> time =
                range_in_unit(ComparedRange{frame, frame + 5, frames}, false, fps);
            ASSERT_TRUE(time) << fps;
            EXPECT_EQ(range_in_unit(*time, true, fps), (ComparedRange{frame, frame + 5, frames}))
                << fps << " " << frame;
        }
    }
    // 708.99996 s displays as 709.000 but second 709 starts one frame later.
    EXPECT_EQ(range_in_unit({16999, 0, frames}, false, film), (ComparedRange{709000, 0, milliseconds}));
    EXPECT_EQ(range_in_unit({709000, 0, milliseconds}, true, film), (ComparedRange{16999, 0, frames}));
    EXPECT_EQ(time_range_at(709000, 720000, film), (ComparedRange{709000, 720000, milliseconds}));
    EXPECT_EQ(time_range_at(709000, 720000, 0), (ComparedRange{709, 720}));
    EXPECT_EQ(range_in_unit({100, 0, frames}, false, 24), (ComparedRange{4167, 0, milliseconds}));
    EXPECT_EQ(range_in_unit({0, 0, frames}, false, film), ComparedRange{});
    EXPECT_EQ(range_in_unit(displayed, false, 0), displayed);
    EXPECT_FALSE(range_in_unit(typed, true, 0));

    // Restore the exact text on a round trip unless the user edited the converted range.
    EXPECT_EQ(switch_range_unit(typed, {}, true, film), film_frames);
    EXPECT_EQ(switch_range_unit(film_frames, typed, false, film), typed);
    EXPECT_EQ(switch_range_unit(displayed, film_frames, true, film), film_frames);
    EXPECT_EQ(switch_range_unit({720, 1500, frames}, typed, false, film),
              (ComparedRange{30030, 62563, milliseconds}));
    EXPECT_EQ(switch_range_unit(typed, {}, true, 0), (ComparedRange{0, 0, frames}));
    EXPECT_EQ(switch_range_unit({0, 0, frames}, typed, false, 0), typed);
    EXPECT_EQ(switch_range_unit({5, 9, frames}, typed, false, 0), ComparedRange{});
}

TEST(FrameRange, NeitherLeadIsDecodedEvenForTemporalMetrics) {
    const auto check = [](Leads leads, long long source, long long test) {
        const auto aligned = with_leads(frame_range({}, 24, 1, true), leads, 1);
        EXPECT_EQ(source_frames(aligned), (FrameRange{source, {}, source, {}}));
        EXPECT_EQ(test_frames(aligned), (FrameRange{test, {}, test, {}}));
    };
    check({0, 36}, 0, 36);
    check({48, 0}, 48, 0);
    check({48, 12}, 48, 12);

    // Look back as far as the lead allows on a five-frame grid.
    const auto ranged = with_leads(frame_range({60, 100, frames}, 24, 5, true), {48, 0}, 5);
    EXPECT_EQ(source_frames(ranged), (FrameRange{60, 100, 50, 101}));
    EXPECT_EQ(test_frames(ranged), (FrameRange{12, 52, 2, 53}));
    const auto skipped = with_leads(frame_range({0, 140, frames}, 24, 50, false), {101, 0}, 50);
    EXPECT_TRUE(subsampled_range_problem(skipped, 50));
    EXPECT_FALSE(subsampled_range_problem({101, {}, 100, {}}, 50));  // open end may still contain a sample
}

// A lead below 0, as a damaged file can say, is none, and a resolution test, which has one video, has none.
TEST(FrameRange, LeadsAreFramesFromZeroOfTwoVideos) {
    EXPECT_EQ((Leads{-5, 3}), (Leads{0, 3}));
    EXPECT_EQ((Leads{48, 12}).pairs_end(1000, 500), 536);   // the test video ends first: its frame 500 is past it
    EXPECT_EQ((Leads{48, 12}).pairs_end(1000, 2000), 1000);  // the reference does
    VmafOptions options;
    options.leads = Leads{48, 12};
    EXPECT_EQ(options.pair_leads(), (Leads{48, 12}));
    options.resample_test = ResampleTarget{1280, "720p"};
    EXPECT_FALSE(options.pair_leads().any());
}

TEST(FrameRange, RangesEndingAtOrBeforeTheSourceLeadAreEmpty) {
    VideoInfo reference;
    reference.fps = 24;
    reference.duration = 78;
    VideoInfo test = reference;
    test.duration = 76;
    const ComparedRange ranges[] = {{0, 40, frames}, {0, 48, frames}, {0, 1}, {0, 2}};
    for (const auto& range : ranges) {
        const auto problem = pair_problem(reference, test, range, {48, 0});
        ASSERT_TRUE(problem);
        EXPECT_EQ(problem->text, "The range contains no frame of the videos.");
    }
    EXPECT_FALSE(pair_problem(reference, test, {10, 60, frames}, {48, 0}));
}

}  // namespace
}  // namespace vml
