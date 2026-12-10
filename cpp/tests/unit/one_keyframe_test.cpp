// Which black-bar previews share one decode from a keyframe
// (native/software/one_keyframe.h), on packets made here.
#include <gtest/gtest.h>

#include <cstddef>
#include <vector>

#include "software/one_keyframe.h"

namespace {

constexpr long long none = OneKeyframe::no_time;

struct Packet {
    bool key;
    long long dts;
    long long pts;
};

// How many of the previews at `times` one run over `packets` answers, read as
// decode_frames reads them: until no later packet can change it.
std::size_t shared(const std::vector<long long>& times, const std::vector<Packet>& packets, bool to_keyframes = true) {
    OneKeyframe keyframe(times, to_keyframes);
    for (const Packet& packet : packets) {
        keyframe.read(packet.key, packet.dts, packet.pts);
        if (keyframe.settled() == keyframe.previews()) {
            break;
        }
    }
    return keyframe.previews();
}

// Pictures 10 apart in decoding order, a keyframe every `group` of them.
std::vector<Packet> stream(int pictures, int group) {
    std::vector<Packet> packets;
    for (int at = 0; at < pictures; ++at) {
        packets.push_back({at % group == 0, at * 10, at * 10});
    }
    return packets;
}

}  // namespace

TEST(OneKeyframeTest, PreviewsUpToTheNextKeyframeShareADecode) {
    EXPECT_EQ(shared({35, 60, 95}, stream(30, 100)), 3u);      // the stream's only keyframe
    EXPECT_EQ(shared({35, 60, 95, 120}, stream(30, 10)), 3u);  // the next at 100
    EXPECT_EQ(shared({35, 120, 130}, stream(30, 10)), 1u);
    EXPECT_EQ(shared({35, 99, 100}, stream(30, 10)), 2u);      // a seek to 100 lands on the keyframe at 100
    EXPECT_EQ(shared({35, 35, 35}, stream(30, 10)), 3u);       // one time asked for more than once
    EXPECT_EQ(shared({35}, stream(30, 10)), 1u);
}

TEST(OneKeyframeTest, AKeyframesEarlierTimeCounts) {
    // Shown after pictures decoded later (an open group), or decoded before
    // its time: a seek may go by either time
    EXPECT_EQ(shared({10, 85, 95}, {{true, 0, 0}, {false, 10, 10}, {true, 80, 100}, {false, 90, 90}, {false, 200, 200}}),
              1u);
    EXPECT_EQ(shared({10, 85, 95}, {{true, 0, 0}, {false, 10, 10}, {true, 100, 90}, {false, 200, 200}}), 2u);
}

TEST(OneKeyframeTest, WithoutTimesAPreviewIsDecodedAlone) {
    EXPECT_EQ(shared({10, 85, 95}, {{true, 0, 0}, {true, none, 100}, {false, 200, 200}}), 1u);
    EXPECT_EQ(shared({10, 85, 95}, {{true, 0, 0}, {true, 100, none}, {false, 200, 200}}), 1u);
    // Pictures without a decode time do not settle it: a keyframe may follow
    EXPECT_EQ(shared({10, 85, 95}, {{true, 0, 0}, {false, none, 200}, {true, 90, 90}}), 2u);
}

TEST(OneKeyframeTest, ASeekThatLandsBetweenKeyframesAnswersOnePreview) {
    EXPECT_EQ(shared({35, 60}, {{false, 20, 20}, {false, 30, 30}, {false, 200, 200}}), 1u);
    EXPECT_EQ(shared({35, 60}, stream(30, 100), false), 1u);  // MPEG-TS: any packet
}

TEST(OneKeyframeTest, EachPreviewIsSettledOnceThePacketsArePastIt) {
    const std::vector<long long> times = {35, 60, 95};
    OneKeyframe keyframe(times, true);
    EXPECT_EQ(keyframe.settled(), 1u);  // the first is always this run's
    keyframe.read(true, 0, 0);
    keyframe.read(false, 60, 60);
    EXPECT_EQ(keyframe.settled(), 1u);  // the next keyframe may be at 60 too
    keyframe.read(false, 61, 61);
    EXPECT_EQ(keyframe.settled(), 2u);
    EXPECT_EQ(keyframe.previews(), 3u);
    keyframe.read(true, 80, 80);  // another keyframe: the third is its
    EXPECT_EQ(keyframe.settled(), 2u);
    EXPECT_EQ(keyframe.previews(), 2u);
}
