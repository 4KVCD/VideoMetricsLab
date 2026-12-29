// What Video Compare keeps track of, without its window: the loop, the still frames kept, the black bars known.
#include <gtest/gtest.h>

#include <QImage>

#include <optional>
#include <string>

#include "frame_loop.h"
#include "kept_stills.h"
#include "known_black_bars.h"

namespace vml::app {
namespace {

// Half a second either side of frame 48 at 24 frames a second: frames 36 to 60.
constexpr LoopSpan half_seconds{0.5, 0.5, 24.0, 119};

FrameLoop around_48() {
    FrameLoop loop;
    loop.go_to(48);
    return loop;
}

// Positions from before a jump back still arrive after it: they must not make playback jump again.
TEST(FrameLoop, JumpsBackOnceUntilTheJumpHasLanded) {
    FrameLoop loop = around_48();
    EXPECT_EQ(loop.played(60, half_seconds), std::nullopt);
    EXPECT_EQ(loop.played(61, half_seconds), 36);
    EXPECT_EQ(loop.played(62, half_seconds), std::nullopt);  // still from before the jump
    EXPECT_EQ(loop.played(36, half_seconds), std::nullopt);  // landed
    EXPECT_EQ(loop.played(61, half_seconds), 36);
    loop.go_to(80);  // the user goes elsewhere while a jump is under way
    EXPECT_EQ(loop.played(93, half_seconds), 68);
}

TEST(FrameLoop, PlaysAgainOnlyWherePlaybackStoppedByItself) {
    FrameLoop loop = around_48();
    EXPECT_TRUE(loop.restarts(119, half_seconds, false));
    EXPECT_FALSE(loop.restarts(100, half_seconds, false));  // stopped before the end
    EXPECT_TRUE(loop.restarts(50, half_seconds, true));     // the video is shorter than it says
    EXPECT_FALSE(loop.restarts(36, half_seconds, true));    // so short that the loop would only end again
    loop.set_paused_by_user(true);
    EXPECT_FALSE(loop.restarts(119, half_seconds, false));
}

TEST(FrameLoop, ZeroPrerollAtTheLastFrameStaysInsideTheVideo) {
    FrameLoop loop;
    loop.go_to(119);
    const LoopSpan span{0, 1, 24, 119};
    EXPECT_EQ(loop.frames(span), std::make_pair(118LL, 119LL));
    EXPECT_EQ(loop.jump_to_start(span), 118);
    EXPECT_FALSE(loop.restarts(0, LoopSpan{0, 1, 24, 0}, true));
}

TEST(FrameLoop, DoesNotJumpWithoutAFrameRate) {
    FrameLoop loop = around_48();
    const LoopSpan no_rate{0.5, 0.5, 0.0, 119};
    EXPECT_EQ(loop.jump_to_start(no_rate), std::nullopt);
    EXPECT_EQ(loop.played(119, no_rate), std::nullopt);
    EXPECT_EQ(loop.played(61, half_seconds), 36);  // no jump was left under way
}

StillKey still(long long frame) {
    StillKey key;
    key.identity = "pair";
    key.frame = frame;
    return key;
}

TEST(KeptStills, LetsGoOfTheOneUsedLongestAgo) {
    KeptStills stills;
    const QImage small(2, 2, QImage::Format_RGB32);
    for (int frame = 0; frame < 12; ++frame) {
        stills.keep(still(frame), small);
    }
    EXPECT_NE(stills.use(still(0)), nullptr);
    EXPECT_NE(stills.find(still(1)), nullptr);  // looked up only: still the oldest
    stills.keep(still(12), small);
    EXPECT_NE(stills.find(still(0)), nullptr);
    EXPECT_EQ(stills.find(still(1)), nullptr);
}

const PairKey pair{"pair", "source", "test", false};

// A detection cancelled and started again: the end of the first is not the second's.
TEST(KnownBlackBars, TheEndOfACancelledDetectionLeavesTheNextOneAlone) {
    KnownBlackBars bars;
    const CancelToken cancelled;
    const std::uint64_t first = bars.new_detection();
    bars.started(pair, first, cancelled);
    bars.cancel_detections();
    EXPECT_TRUE(cancelled.cancelled());
    EXPECT_FALSE(bars.detecting(pair));
    const CancelToken kept;
    const std::uint64_t second = bars.new_detection();
    bars.started(pair, second, kept);
    bars.ended(pair, first);
    EXPECT_TRUE(bars.detecting(pair));
    bars.cancel_detections(pair);
    EXPECT_FALSE(kept.cancelled());
    bars.ended(pair, second);
    EXPECT_FALSE(bars.detecting(pair));
}

TEST(KnownBlackBars, AFileWithoutBarsIsNotAFileNotLookedAt) {
    KnownBlackBars bars;
    EXPECT_FALSE(bars.of_file("source").has_value());
    bars.set_files(pair, {std::nullopt, CropBox{}});
    ASSERT_TRUE(bars.of_file("source").has_value());
    EXPECT_FALSE(bars.of_file("source")->has_value());
    EXPECT_TRUE(bars.of_file("test")->has_value());
    EXPECT_EQ(bars.compared(pair), nullptr);  // the boxes compared follow from both
}

}  // namespace
}  // namespace vml::app
