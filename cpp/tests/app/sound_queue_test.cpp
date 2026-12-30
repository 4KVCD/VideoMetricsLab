// Video Compare's soundtrack: the queue of sound decoded and not yet played
// (sound_queue.h), with no sound device.
#include "sound_queue.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

#include "ffmpeg_runtime.h"
#include "sound_converter.h"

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

TEST(SoundQueue, EndOfStreamKeepsTheFilterTailAndSeekingDropsIt) {
    if (auto problem = load_ffmpeg_libraries()) GTEST_SKIP() << *problem;
    SoundQueue queue;
    SoundConverter converter(queue, AV_CHANNEL_LAYOUT_MONO, AV_SAMPLE_FMT_FLT, 48000);
    std::array<float, 441> samples{};
    samples.back() = 0.75f;
    AVFrame frame{};
    frame.ch_layout = AV_CHANNEL_LAYOUT_MONO;
    frame.format = AV_SAMPLE_FMT_FLT;
    frame.sample_rate = 44100;
    frame.nb_samples = static_cast<int>(samples.size());
    frame.data[0] = reinterpret_cast<std::uint8_t*>(samples.data());
    frame.extended_data = frame.data;

    // Ten milliseconds in either format. The final impulse lives in the filter's tail.
    ASSERT_GE(converter.append(frame), 0);
    ASSERT_EQ(converter.finish(), 0);
    ASSERT_EQ(queue.frames(), 480u);
    std::array<float, 480> played{};
    ASSERT_EQ(queue.copy(reinterpret_cast<std::uint8_t*>(played.data()), played.size(), true), played.size());
    EXPECT_GT(played.back(), 0.5f);

    converter.reset();
    ASSERT_GE(converter.append(frame), 0);
    converter.reset();
    samples.fill(0);
    converter.start_at(-1);  // Discard one millisecond after the seek.
    ASSERT_GE(converter.append(frame), 0);
    ASSERT_EQ(converter.finish(), 0);
    ASSERT_EQ(queue.frames(), 432u);
    ASSERT_EQ(queue.copy(reinterpret_cast<std::uint8_t*>(played.data()), played.size(), true), 432u);
    EXPECT_TRUE(std::ranges::all_of(played, [](float sample) { return sample == 0; }));

    // A change of rate drains the first segment before starting the next.
    converter.reset();
    ASSERT_GE(converter.append(frame), 0);
    frame.sample_rate = 48000;
    ASSERT_GE(converter.append(frame), 0);
    ASSERT_EQ(converter.finish(), 0);
    EXPECT_EQ(queue.frames(), 480u + 441u);
}

}  // namespace
}  // namespace vml::app
