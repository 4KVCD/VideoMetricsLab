// The progress button's state (run_badge.h, #226): Ready before a run, its
// progress during it, Done or Cancelled after it until the ticks change.

#include <gtest/gtest.h>

#include "run_badge.h"

namespace vml::app {
namespace {

using Phase = RunBadge::Phase;
using Tone = BadgeDisplay::Tone;

const RunTicks two_videos{{"a", {"vmaf", "psnr"}}, {"b", {"vmaf", "psnr"}}};

// Done stays while the ticks are those the run ended with, and is Ready
// again when a video's tick or a metric's changes, or a video is added; a
// new run is its progress, whatever came before.
TEST(RunBadge, DoneStaysUntilTheTicksChange) {
    RunBadge badge;
    EXPECT_EQ(badge.phase(), Phase::ready);
    EXPECT_FALSE(badge.ticks_now(two_videos));  // Ready stays Ready

    badge.start();
    EXPECT_EQ(badge.phase(), Phase::running);
    EXPECT_FALSE(badge.ticks_now({}));  // a run is not interrupted by ticks

    badge.end(false, {2, 2, 0, 1.0}, "Done in 0:00:39.", two_videos);
    EXPECT_EQ(badge.phase(), Phase::done);
    EXPECT_FALSE(badge.ticks_now(two_videos));
    EXPECT_EQ(badge.phase(), Phase::done);
    EXPECT_EQ(badge.ended_tooltip(), "Done in 0:00:39.");

    RunTicks fewer_metrics = two_videos;
    fewer_metrics[1].second.pop_back();
    EXPECT_TRUE(badge.ticks_now(fewer_metrics));
    EXPECT_EQ(badge.phase(), Phase::ready);

    for (const RunTicks& changed : {RunTicks{two_videos[0]}, RunTicks{two_videos[0], two_videos[1], {"c", {"vmaf"}}},
                                    RunTicks{two_videos[1], two_videos[0]}}) {
        badge.start();
        badge.end(true, {2, 1, 0, 0.5}, {}, two_videos);
        EXPECT_EQ(badge.phase(), Phase::cancelled);
        EXPECT_TRUE(badge.ticks_now(changed));
        EXPECT_EQ(badge.phase(), Phase::ready);
    }
}

// Each phase's text, accessible state, bar and tone, as the proposal's
// table has them.
TEST(RunBadge, LookOfEachPhase) {
    const BadgeDisplay ready = format_badge(Phase::ready, false, {});
    EXPECT_EQ(ready.text, "Ready");
    EXPECT_EQ(ready.tone, Tone::normal);

    const RunCounts half{2, 1, 0, 0.5};
    const BadgeDisplay running = format_badge(Phase::running, false, half);
    // The video being worked on: the second, one being over.
    EXPECT_EQ(running.text, "Video 2 of 2 · 50%");
    EXPECT_EQ(running.state, "Video 2 of 2, 50%");
    EXPECT_DOUBLE_EQ(running.fraction, 0.5);
    EXPECT_EQ(format_badge(Phase::running, true, half).text, "Paused · Video 2 of 2 · 50%");
    EXPECT_EQ(format_badge(Phase::running, false, {1, 0, 0, 0.17, 1}).text, "Video 1 of 1 · 17%");
    EXPECT_EQ(format_badge(Phase::running, false, {10, 3, 0, 0.3, 2}).text, "Videos 4\xE2\x80\x93" "5 of 10 · 30%");
    // Cancel clicked: as the status line says, paused or not, never a video's
    // count or a full bar of the videos it cut short; the bar as given.
    for (const bool paused : {false, true}) {
        const BadgeDisplay cancelling = format_badge(Phase::running, paused, {1, 1, 0, 0.7, 0}, true, true);
        EXPECT_EQ(cancelling.text, QStringLiteral("Canceling\u2026"));
        EXPECT_EQ(cancelling.state, QStringLiteral("Canceling\u2026"));
        EXPECT_DOUBLE_EQ(cancelling.fraction, 0.7);
        EXPECT_EQ(cancelling.tone, Tone::muted);
    }

    const BadgeDisplay counting = format_badge(Phase::running, false, {1, 1, 0, 1.0, 0}, false, true);
    EXPECT_EQ(counting.text, QStringLiteral("Counting frames\u2026"));
    EXPECT_DOUBLE_EQ(counting.fraction, 1.0);
    EXPECT_EQ(format_badge(Phase::running, true, {1, 1, 0, 1.0, 0}, false, true).text,
              QStringLiteral("Paused \u00B7 Counting frames\u2026"));

    const BadgeDisplay done = format_badge(Phase::done, false, {2, 2, 0, 0.98});
    EXPECT_EQ(done.text, "Finished · 2 of 2");
    EXPECT_DOUBLE_EQ(done.fraction, 1.0);  // full, whatever the last tick said
    EXPECT_EQ(done.tone, Tone::normal);

    const BadgeDisplay failed = format_badge(Phase::done, false, {3, 3, 1, 1.0});
    EXPECT_EQ(failed.text, "Finished · 1 failed");
    EXPECT_EQ(failed.state, "Finished, 1 failed");
    EXPECT_EQ(failed.tone, Tone::error);

    const BadgeDisplay cancelled = format_badge(Phase::cancelled, false, {2, 1, 0, 0.62});
    EXPECT_EQ(cancelled.text, "Canceled · 1 of 2 finished");
    EXPECT_DOUBLE_EQ(cancelled.fraction, 0.62);  // where it stopped
    EXPECT_EQ(cancelled.tone, Tone::muted);
}

TEST(RunBadge, ReadyTooltipCountsTheTicks) {
    EXPECT_EQ(ready_tooltip({}), "Ready: no test videos checked.");
    EXPECT_EQ(ready_tooltip({two_videos[0]}), "Ready: 1 test video checked, 2 metrics.");
    EXPECT_EQ(ready_tooltip(two_videos), "Ready: 2 test videos checked, 2 metrics each.");
    EXPECT_EQ(ready_tooltip({two_videos[0], {"c", {"vmaf"}}}), "Ready: 2 test videos checked, 1 to 2 metrics.");
}

}  // namespace
}  // namespace vml::app
