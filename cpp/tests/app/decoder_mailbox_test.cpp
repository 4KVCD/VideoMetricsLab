// What passes between the window and a native decoder's thread
// (decoder_mailbox.h), with no video and no device.
#include "decoder_mailbox.h"

#include <gtest/gtest.h>

#include <memory>
#include <optional>
#include <thread>

namespace vml::app {
namespace {

NativeFramePtr a_frame() { return std::make_shared<NativeFrame>(); }

// Of the seeks asked for, only the last is made, and none before the first
// frame says where the video starts; the frames ready are from before it.
TEST(DecoderMailbox, OnlyTheLastSeekIsMadeAndNoFrameFromBeforeItIsGiven) {
    DecoderMailbox box;
    box.seek(100);
    EXPECT_FALSE(box.take_seek());
    EXPECT_TRUE(box.wait_for_room());  // the first frames are decoded as usual
    box.set_first_frame(40);
    box.deliver(a_frame());
    box.seek(-5);
    box.seek(200);
    EXPECT_FALSE(box.wait_for_room());  // a seek to make first
    const std::optional<DecoderMailbox::Seek> seek = box.take_seek();
    ASSERT_TRUE(seek);
    EXPECT_EQ(seek->position_ms, 200);
    EXPECT_EQ(box.try_pull(), nullptr);
    EXPECT_FALSE(box.overtaken());
    EXPECT_TRUE(box.seeking());

    box.seek(-5);  // asked for while the other is made
    EXPECT_TRUE(box.overtaken());
    box.seek_made(*seek);
    EXPECT_TRUE(box.seeking());
    const std::optional<DecoderMailbox::Seek> next = box.take_seek();
    ASSERT_TRUE(next);
    EXPECT_EQ(next->position_ms, 0);
    box.seek_made(*next);
    EXPECT_FALSE(box.seeking());
    EXPECT_FALSE(box.take_seek());
}

TEST(DecoderMailbox, ASeekDropsTheLaterTimestampButThePresenterStillOwnsThePicture) {
    int releases = 0;
    DecoderMailbox box;
    box.set_first_frame(0);
    auto picture = std::make_shared<NativeFrame>();
    picture->time_ns = 40'000'000;
    picture->surface = std::shared_ptr<NativeSurface>(nullptr, [&](NativeSurface*) { ++releases; });
    box.deliver(std::move(picture), 0);

    auto presenting = box.try_pull();
    ASSERT_TRUE(presenting);
    EXPECT_EQ(presenting->time_ns, 0);
    auto later = box.try_pull();
    ASSERT_TRUE(later);
    EXPECT_EQ(later->time_ns, 40'000'000);
    box.deliver(std::move(later));
    box.seek(200);
    ASSERT_TRUE(box.take_seek());
    EXPECT_FALSE(box.try_pull());
    EXPECT_EQ(releases, 0);
    presenting.reset();
    EXPECT_EQ(releases, 1);
}

// Issue #220: an end reached before a seek, polled or not, is not the end of
// what the seek starts.
TEST(DecoderMailbox, AnEndFromBeforeASeekIsNotSaid) {
    DecoderMailbox box;
    box.set_first_frame(0);
    box.say_ended();
    box.seek(100);
    EXPECT_FALSE(box.poll().ended);
    box.say_ended();  // of what was decoded before the seek, still to be made
    EXPECT_FALSE(box.poll().ended);
    box.seek_made(*box.take_seek());
    box.say_ended();
    EXPECT_TRUE(box.poll().ended);
    EXPECT_FALSE(box.poll().ended);  // said once
}

// The decoder's thread waits for room and at the video's end: Cancel and a
// seek wake it.
TEST(DecoderMailbox, CancelAndASeekWakeTheDecodersThread) {
    DecoderMailbox box;
    box.set_first_frame(0);
    box.deliver(a_frame());  // as many as are kept ready
    bool room = true;
    std::thread sought([&box, &room] {
        room = box.wait_for_room();
        box.wait_for_seek();
    });
    box.seek(100);
    sought.join();
    EXPECT_FALSE(room);
    box.seek_made(*box.take_seek());

    box.deliver(a_frame());
    std::thread cancelled([&box, &room] {
        room = box.wait_for_room();
        box.wait_for_seek();
    });
    box.cancel();
    cancelled.join();
    EXPECT_FALSE(room);
    EXPECT_TRUE(box.cancelled());
    EXPECT_TRUE(box.overtaken());

    DecoderMailbox taken;  // and a frame taken makes room
    taken.deliver(a_frame());
    std::thread decoding([&taken, &room] { room = taken.wait_for_room(); });
    EXPECT_NE(taken.try_pull(), nullptr);
    decoding.join();
    EXPECT_TRUE(room);
}

}  // namespace
}  // namespace vml::app
