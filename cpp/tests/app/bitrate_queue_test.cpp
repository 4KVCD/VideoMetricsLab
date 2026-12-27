// The Bitrate Viewer's queue of files to read, without its tab.
#include <gtest/gtest.h>

#include <QString>

#include <vector>

#include "bitrate_queue.h"

namespace vml::app {
namespace {

using Keys = std::vector<QString>;

TEST(BitrateQueue, AFileIsReadOnceAndAgainOnlyWhenAskedForAfterItsReading) {
    BitrateQueue queue;
    EXPECT_TRUE(queue.add("a"));
    EXPECT_TRUE(queue.add("a"));  // waits already
    EXPECT_TRUE(queue.add("b"));
    EXPECT_TRUE(queue.add("c"));
    EXPECT_TRUE(queue.add("d"));
    queue.drop({"b", "d"});
    EXPECT_TRUE(queue.add("b"));
    EXPECT_EQ(queue.take_waiting(), (Keys{"a", "c", "b"}));
    queue.started({"a"}, {}, {});
    EXPECT_FALSE(queue.add("a"));  // still to be read
    queue.read("a");
    EXPECT_TRUE(queue.add("a"));
    queue.failed("c");
    const BitrateQueue::Ended ended = queue.finish();
    EXPECT_FALSE(ended.stopped);
    EXPECT_EQ(ended.failed, "c");
    EXPECT_FALSE(queue.reading());
    EXPECT_TRUE(queue.waiting());  // for the next scan
}

TEST(BitrateQueue, StopLetsGoOfEverythingNotReadYet) {
    BitrateQueue queue;
    const CancelToken cancel;
    queue.started({"read", "unread", "without a rate"}, cancel, {});
    queue.read("read");
    queue.wants_frame_rate("without a rate");
    EXPECT_TRUE(queue.add("next"));
    EXPECT_EQ(queue.stop(), Keys{"next"});
    EXPECT_TRUE(cancel.cancelled());
    EXPECT_FALSE(queue.add("later"));  // not while it stops
    const BitrateQueue::Ended ended = queue.finish();
    EXPECT_TRUE(ended.stopped);
    EXPECT_EQ(ended.unread, (Keys{"unread", "without a rate"}));
    EXPECT_FALSE(queue.frame_rates_wanted());  // the user is not asked after a stop
    EXPECT_TRUE(queue.add("later"));
}

}  // namespace
}  // namespace vml::app
