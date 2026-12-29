// A pass's times (pass_clock.h), from plain numbers: the run's clock, paused
// time and the task's progress count at its start, first report and end.
#include "vml/pass_clock.h"
#include "vml/decode_timing.h"

#include <gtest/gtest.h>

namespace vml {
namespace {

// A pass that reported: its setup is the time to its first report, and its
// fps counts only the frames after that report over the unpaused time since
// (the first report's frames were scored in time not measured).
TEST(PassClock, AReportedPassIsTimedFromItsFirstReport) {
    PassClock clock;
    clock.open({"psnr", "xpsnr"}, 10.0, 1.0, 0);
    EXPECT_TRUE(clock.is_open());
    EXPECT_TRUE(clock.awaits_first_report());
    clock.report(12.0, 1.0, 24);
    EXPECT_FALSE(clock.awaits_first_report());
    clock.report(13.0, 1.0, 36);
    const std::optional<PassTiming> pass = clock.close(16.0, 2.0, 48);
    ASSERT_TRUE(pass);
    EXPECT_FALSE(clock.is_open());
    EXPECT_EQ(pass->metric_keys, (std::vector<std::string>{"psnr", "xpsnr"}));
    EXPECT_DOUBLE_EQ(pass->seconds, 6.0);
    EXPECT_DOUBLE_EQ(pass->paused_seconds, 1.0);
    EXPECT_EQ(pass->setup_seconds, 2.0);
    EXPECT_EQ(pass->frames, 48);
    EXPECT_FALSE(pass->whole_pass_fps);
    EXPECT_FALSE(pass->decoder_fps);  // No progress report can establish decoder speed.
    EXPECT_DOUBLE_EQ(pass->fps, 24.0 / 3.0);  // 24 frames after the report, over 4 s less 1 s paused
    EXPECT_FALSE(clock.close(17.0, 2.0, 48));  // closed: nothing more
}

TEST(PassClock, DecoderRateUsesCompletePairsBeforeDrain) {
    using namespace std::chrono_literals;
    const decode_timing::Stream::Clock::time_point start{};
    decode_timing::Pair timing;
    auto* a = timing.attach();
    auto* b = timing.attach();
    a->picture(start);
    b->picture(start + 1s);
    a->picture(start + 1010ms);
    b->picture(start + 1020ms);
    a->picture(start + 1040ms);
    b->picture(start + 1030ms);
    EXPECT_FALSE(timing.measured());  // Only 40 ms after both sides started.
    a->picture(start + 1500ms);
    b->picture(start + 1300ms);
    b->picture(start + 2s);  // No matching reference picture.
    const auto result = timing.measured();
    ASSERT_TRUE(result);
    EXPECT_EQ(result->pairs, 4);
    EXPECT_DOUBLE_EQ(result->fps, 6.0);  // Three new pairs in 0.5 s.
    b->picture(start + 3s);
    EXPECT_FALSE(timing.measured());  // More than one extra picture from a buffered pipe.
    a->picture(start + 4s);
    ASSERT_TRUE(timing.measured());
    timing.attach();  // A fallback opened another decoder.
    EXPECT_FALSE(timing.measured());
}

// A pass that never reported: all setup where it scored nothing, unknown where
// its scorer counted frames, and no fps either way. A pass too short to time
// from its first report is timed over its whole unpaused length.
TEST(PassClock, UnreportedAndShortPassesAreTimedWhole) {
    PassClock clock;
    clock.open({"vmaf"}, 5.0, 0.0, 100);
    std::optional<PassTiming> pass = clock.close(7.5, 0.5, 100);
    ASSERT_TRUE(pass);
    EXPECT_EQ(pass->frames, 0);
    EXPECT_EQ(pass->setup_seconds, 2.5);
    EXPECT_DOUBLE_EQ(pass->fps, 0.0);

    clock.open({"vmaf"}, 5.0, 0.0, 100);
    clock.rename({"vmaf", "vmaf_neg"});
    pass = clock.close(9.0, 0.0, 100, 50);  // the scorer's own count
    EXPECT_EQ(pass->metric_keys, (std::vector<std::string>{"vmaf", "vmaf_neg"}));
    EXPECT_EQ(pass->frames, 50);
    EXPECT_EQ(pass->setup_seconds, std::nullopt);
    EXPECT_DOUBLE_EQ(pass->fps, 0.0);

    clock.open({"vmaf"}, 5.0, 0.0, 100);
    clock.report(8.0, 0.0, 120);
    pass = clock.close(8.05, 0.0, 130);  // 0.05 s after its first report
    EXPECT_EQ(pass->frames, 30);
    EXPECT_TRUE(pass->whole_pass_fps);
    EXPECT_DOUBLE_EQ(pass->fps, 30.0 / (8.05 - 5.0));
    clock.report(9.0, 0.0, 140);  // no pass open: nothing
    EXPECT_FALSE(clock.close(10.0, 0.0, 140));
}

}  // namespace
}  // namespace vml
