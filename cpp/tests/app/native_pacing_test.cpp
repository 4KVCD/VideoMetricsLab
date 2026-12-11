// How long a frame stays on a Mac's display while playing (native_pacing_mac.h).
#include <gtest/gtest.h>

#include <cmath>

#include "native_pacing_mac.h"

namespace vml::app {
namespace {

// Never longer than the frame itself, also with Matroska's times in whole
// milliseconds: the refreshes waited for are the whole ones it is due for.
TEST(NativePacing, AFrameWaitsForTheWholeRefreshesOfTheOneBefore) {
    const struct {
        double fps, display;
        int refreshes;  // 0: no wait
    } rates[] = {
        {24000 / 1001., 60, 2}, {25, 60, 2}, {30, 60, 2}, {50, 60, 0}, {60, 60, 0},
        {24, 100, 4},           {25, 100, 4}, {50, 100, 2},
        {24000 / 1001., 120, 5}, {24, 120, 5}, {25, 120, 4}, {30000 / 1001., 120, 4}, {30, 120, 4},
        {48, 120, 2},           {50, 120, 2}, {60000 / 1001., 120, 2}, {60, 120, 2}, {120, 120, 0},
        {24, 144, 6},           {25, 144, 5}, {30, 144, 4}, {50, 144, 2}, {60, 144, 2},
    };
    for (const auto& rate : rates) {
        const double refresh = 1 / rate.display;
        const double frame = 1 / rate.fps;
        const double least = rate.refreshes == 0 ? 0 : (rate.refreshes - 0.75) * refresh;
        for (const double step : {frame, std::floor(frame * 1000) / 1000, std::ceil(frame * 1000) / 1000}) {
            NativePacing pacing;
            EXPECT_NEAR(pacing.least_time(step, refresh), least, 1e-9)
                << rate.fps << " fps at " << rate.display << " Hz, step " << step;
        }
    }
}

TEST(NativePacing, SeeksAndFramesDrawnAgainAreShownAtOnce) {
    const double refresh = 1 / 120.0;
    const double step = 1 / 24.0;
    const double wait = 4.25 * refresh;
    NativePacing pacing;
    EXPECT_NEAR(pacing.least_time(step, refresh), wait, 1e-9);
    EXPECT_EQ(pacing.least_time(2.0, refresh), 0);
    EXPECT_EQ(pacing.least_time(-2.0, refresh), 0);
    EXPECT_NEAR(pacing.least_time(step, refresh), wait, 1e-9);
    // Zoom, and S between two files whose times differ a little.
    for (const double again : {0.0, 0.0005, -0.0005}) {
        EXPECT_EQ(pacing.least_time(again, refresh), 0) << again;
        EXPECT_EQ(pacing.least_time(step, refresh), 0) << again;
        EXPECT_NEAR(pacing.least_time(step, refresh), wait, 1e-9) << again;
    }
}

TEST(NativePacing, LateFramesCatchUpARefreshAtATime) {
    const double refresh = 1 / 120.0;
    const double step = 1 / 24.0;
    const double wait = 4.25 * refresh;
    NativePacing pacing;
    const auto show = [&pacing](double lag, int frames = NativePacing::counted_frames) {
        for (int i = 0; i < frames; i++) {
            pacing.shown(lag);
        }
    };
    show(0.020);
    EXPECT_NEAR(pacing.least_time(step, refresh), wait, 1e-9);
    show(0.045);
    EXPECT_NEAR(pacing.least_time(step, refresh), wait - refresh, 1e-9);
    EXPECT_NEAR(pacing.least_time(step, refresh), wait, 1e-9);  // counted anew
    // One of them could not have been shown sooner.
    show(0.045, NativePacing::counted_frames - 1);
    show(0.025, 1);
    EXPECT_NEAR(pacing.least_time(step, refresh), wait, 1e-9);
    // S is no seek: what the fastest was is still known.
    EXPECT_EQ(pacing.least_time(-0.0005, refresh), 0);
    EXPECT_EQ(pacing.least_time(step, refresh), 0);
    show(0.045);
    EXPECT_NEAR(pacing.least_time(step, refresh), wait - refresh, 1e-9);
    // Known anew after a seek.
    EXPECT_EQ(pacing.least_time(-2.0, refresh), 0);
    show(0.045);
    EXPECT_NEAR(pacing.least_time(step, refresh), wait, 1e-9);
}

}  // namespace
}  // namespace vml::app
