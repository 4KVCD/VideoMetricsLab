#include <gtest/gtest.h>

#include <limits>

#include "vml/decode_facts.h"
#include "vml/direct_builtin.h"
#include "vml/structural.h"
#include "vml/ffprobe.h"
#include "vml/geometry.h"
#include "vml/grain_feed.h"
#include "vml/run_checks.h"
#include "vml/seek_timing.h"
#include "vship_pass_parts.h"

namespace vml {
namespace {

TEST(FrameClock, HalfFpsKeepsOriginalSecondsForEveryScorer) {
    using namespace vship_parts;
    DirectMetricRequest request{};
    request.source.fps = request.distorted.fps = 0.5;
    PassFrames frames{};
    frames.range = frames.cvvdp_range = FrameRange{3, 5, 2, 6};
    PassScores scores{};
    scores.pairs = 4;
    scores.by_metric = {{"ssimulacra2", {50, 51, 52, 53}}};
    scores.cvvdp.emplace();
    scores.cvvdp->windows = {{2, 1, 7}, {3, 1, 8}, {4, 1, 9}, {5, 1, 10}};
    const auto shared = pass_results(request, PassPlan{}, frames, "synthetic", scores);
    DirectScores direct({"3ssim"});
    direct.keep(0, StructuralScores{.three = 1});
    direct.keep(1, StructuralScores{.three = .9});
    const auto cpu = std::move(direct).take_results(1, 0.5, false, {3, 5, 3, 5}, {});
    const std::vector<double> seconds{6, 8};
    ASSERT_TRUE(shared.frame("ssimulacra2") && shared.sequence("cvvdp") && cpu.frame("3ssim"));
    EXPECT_EQ(shared.frame("ssimulacra2")->time, seconds);
    EXPECT_EQ(shared.sequence("cvvdp")->time, seconds);
    EXPECT_EQ(cpu.frame("3ssim")->time, seconds);
}

TEST(FrameClock, TwoFramesOfToleranceCanBeLongerThanTwoSeconds) {
    VideoInfo longer{}, shorter{};
    longer.fps = shorter.fps = 0.5;
    longer.duration = 20;
    shorter.duration = 16;
    EXPECT_TRUE(durations_match(longer, shorter));
    EXPECT_TRUE(runs_to_its_length(16., 20., 0.5));
    EXPECT_FALSE(runs_to_its_length(15.99, 20., 0.5));
    const auto warning = short_comparison(20, 6, 3, 0.5, 1);
    ASSERT_TRUE(warning);
    EXPECT_NE(warning->find("0:00:18.0"), std::string::npos);
}

TEST(GrainFeed, ThreeHoursAtNanosecondResolutionStillHasAnExactCut) {
    // The timestamps fit in 64 bits, but microseconds times ticks per second does not.
    constexpr Rational ns{1, 1'000'000'000};
    constexpr long long start = 10'800'000'000'000LL;
    EXPECT_EQ(ticks_between_starts(ns, 0., 10800.), start);
    EXPECT_EQ(ticks_between_starts(ns, 10800., 0.), -start);
    EXPECT_FALSE(ticks_between_starts({1001, 1'000'000'000}, 0., 10800.));
    const WindowCut cut(ns, 10801., 10800.);
    using Take = WindowCut::Take;
    EXPECT_EQ(cut.take(start - 1), Take::skip);
    EXPECT_EQ(cut.take(start), Take::feed);
    EXPECT_EQ(cut.take(start + 999'999'999), Take::feed);
    EXPECT_EQ(cut.take(start + 1'000'000'000), Take::feed_and_end);
    EXPECT_EQ(cut.take((std::numeric_limits<long long>::max)()), Take::feed_and_end);
}

TEST(FrameClock, PacketDistancesCrossZeroWithoutWrapping) {
    constexpr long long far = 1LL << 62;
    EXPECT_TRUE(times_repeat_beside_a_gap({-far - 2, -far - 1, -far, far, far}));
    EXPECT_FALSE(times_repeat_beside_a_gap({-far, 0, 0, far}));
    // A gap of 2^63 ticks at 1/8 s per tick, ending at a key or a trailing non-key.
    const std::string first = "#tb 0: 1/8\n0,-4611686018427387904,0,1,1,0\n";
    const std::string last = "0,4611686018427387904,1,1,1,0";
    EXPECT_EQ(keyframe_interval_from_listing(first + last + "\n"), 0x1p60);
    EXPECT_EQ(keyframe_interval_from_listing(first + "0,-4611686018427387904,0,1,1,0\n" +
                                             last + ",F=0x0\n"), 0x1p60);
}

TEST(Ffprobe, AnUnknownRawClockCannotSupplyAFps) {
    EXPECT_FALSE(stored_frame_rate("hevc", std::numeric_limits<double>::quiet_NaN()));
    EXPECT_EQ(stored_frame_rate("h264", 1.), .5);
}

}  // namespace
}  // namespace vml
