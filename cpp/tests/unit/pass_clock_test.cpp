// A pass's times (pass_clock.h), from plain numbers: the run's clock, paused
// time and the task's progress count at its start, first report and end.
#include "vml/pass_clock.h"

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
    clock.report(13.0, 1.0, 36);  // the second measures delivery before the drain
    const std::optional<PassTiming> pass = clock.close(16.0, 2.0, 48);
    ASSERT_TRUE(pass);
    EXPECT_FALSE(clock.is_open());
    EXPECT_EQ(pass->metric_keys, (std::vector<std::string>{"psnr", "xpsnr"}));
    EXPECT_DOUBLE_EQ(pass->seconds, 6.0);
    EXPECT_DOUBLE_EQ(pass->paused_seconds, 1.0);
    EXPECT_EQ(pass->setup_seconds, 2.0);
    EXPECT_EQ(pass->frames, 48);
    EXPECT_FALSE(pass->whole_pass_fps);
    EXPECT_EQ(pass->delivery_fps, 12.0);
    EXPECT_DOUBLE_EQ(pass->fps, 24.0 / 3.0);  // 24 frames after the report, over 4 s less 1 s paused
    EXPECT_FALSE(clock.close(17.0, 2.0, 48));  // closed: nothing more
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
