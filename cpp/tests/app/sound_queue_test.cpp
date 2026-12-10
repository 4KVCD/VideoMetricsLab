// Video Compare's soundtrack: the queue of sound decoded and not yet played
// (sound_queue.h), with no sound device.
#include "sound_queue.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

namespace vml::app {
namespace {

using Bytes = std::vector<std::uint8_t>;

// Sound that starts late: the silence before it comes first, frame for
// frame, and then the samples, over a buffer that holds some of both; muted,
// the same frames are given, silent. The silence is counted, not held: that
// of 100 hours was 500 GB, and its allocation ended the app.
TEST(SoundQueue, SilenceComesBeforeLateSoundFrameForFrame) {
    SoundQueue queue;
    queue.reset(2);
    const std::size_t hours = std::size_t{100} * 3600 * 48000;
    queue.add_silence(hours);
    const Bytes samples{1, 2, 3, 4, 5, 6};  // three frames
    queue.add(samples.data(), 3);
    EXPECT_EQ(queue.frames(), hours + 3);
    queue.drop(hours - 1);
    ASSERT_EQ(queue.frames(), 4U);

    Bytes buffer(6, 9);
    EXPECT_EQ(queue.copy(buffer.data(), 3, true), 3U);
    EXPECT_EQ(buffer, (Bytes{0, 0, 1, 2, 3, 4}));
    EXPECT_EQ(queue.copy(buffer.data(), 3, false), 3U);
    EXPECT_EQ(buffer, Bytes(6, 0));
    queue.drop(3);
    EXPECT_EQ(queue.copy(buffer.data(), 3, true), 1U);  // past the last sample: silence, not from the queue
    EXPECT_EQ(buffer, (Bytes{5, 6, 0, 0, 0, 0}));

    // Another device's frames, of another size: nothing of the old is left.
    queue.add_silence(5);
    queue.reset(4);
    EXPECT_EQ(queue.frames(), 0U);
    queue.add(samples.data(), 1);
    EXPECT_EQ(queue.frames(), 1U);
}

}  // namespace
}  // namespace vml::app
