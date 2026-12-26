// Which pictures a seek of Video Compare may leave out (seek_skipping.h), on packets made here.
#include "seek_skipping.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

namespace vml::app {

namespace {

AVPacket packet_of(std::vector<std::uint8_t>& bytes, std::int64_t pts, int flags = 0) {
    AVPacket packet{};
    packet.data = bytes.data();
    packet.size = static_cast<int>(bytes.size());
    packet.pts = pts;
    packet.flags = flags;
    return packet;
}

AVCodecParameters video_of(AVCodecID codec, std::vector<std::uint8_t>* extradata = nullptr) {
    AVCodecParameters video{};
    video.codec_id = codec;
    if (extradata != nullptr) {
        video.extradata = extradata->data();
        video.extradata_size = static_cast<int>(extradata->size());
    }
    return video;
}

}  // namespace

TEST(SeekSkipping, LeavesOutH264PicturesWellBeforeTheTarget) {
    SeekSkipping skipping(video_of(AV_CODEC_ID_H264));
    std::vector<std::uint8_t> slice{0, 0, 0, 1, 0x01, 0x80};
    EXPECT_EQ(skipping.discard_for(packet_of(slice, 100), 40), AVDISCARD_NONREF);
    EXPECT_EQ(skipping.discard_for(packet_of(slice, 90), 42), AVDISCARD_NONREF);
    EXPECT_EQ(skipping.skipped_to(), 100);
    // A keyframe, the pictures close to the target and those from it on are decoded.
    EXPECT_EQ(skipping.discard_for(packet_of(slice, 110, AV_PKT_FLAG_KEY), 38), AVDISCARD_DEFAULT);
    EXPECT_EQ(skipping.discard_for(packet_of(slice, 120), 16), AVDISCARD_DEFAULT);
    EXPECT_EQ(skipping.discard_for(packet_of(slice, 300), -5), AVDISCARD_DEFAULT);
    EXPECT_EQ(skipping.skipped_to(), 100);
    skipping.flushed();
    EXPECT_FALSE(skipping.skipped_to());
}

TEST(SeekSkipping, DecodesInFullWhereTimesOrFieldsLeaveADoubt) {
    std::vector<std::uint8_t> slice{0, 0, 0, 1, 0x01, 0x80};
    SeekSkipping skipping(video_of(AV_CODEC_ID_H264));
    AVFrame picture{};
    picture.pts = picture.best_effort_timestamp = 50;
    ASSERT_EQ(skipping.discard_for(packet_of(slice, 100), 40), AVDISCARD_NONREF);
    EXPECT_FALSE(skipping.doubtful(picture));
    picture.best_effort_timestamp = 51;
    EXPECT_TRUE(skipping.doubtful(picture));
    picture.best_effort_timestamp = 50;
    EXPECT_EQ(skipping.discard_for(packet_of(slice, AV_NOPTS_VALUE), 0), AVDISCARD_DEFAULT);
    EXPECT_TRUE(skipping.doubtful(picture));
    EXPECT_EQ(skipping.discard_for(packet_of(slice, 110), 40), AVDISCARD_DEFAULT);

    AVCodecParameters fields = video_of(AV_CODEC_ID_H264);
    fields.field_order = AV_FIELD_TT;
    EXPECT_EQ(SeekSkipping(fields).discard_for(packet_of(slice, 100), 40), AVDISCARD_DEFAULT);
    EXPECT_EQ(SeekSkipping(video_of(AV_CODEC_ID_VVC)).discard_for(packet_of(slice, 100), 40), AVDISCARD_DEFAULT);
}

// In HEVC a picture nothing refers to in its own sub-layer can still be referred to from a higher one.
TEST(SeekSkipping, LeavesOutHevcPicturesOfOneTemporalSubLayerOnly) {
    std::vector<std::uint8_t> one_layer{0, 0, 1, 0x42, 0x01, 0x01, 0x60};   // An SPS with one sub-layer,
    std::vector<std::uint8_t> two_layers{0, 0, 1, 0x42, 0x01, 0x03, 0x60};  // and one with two.
    std::vector<std::uint8_t> trailing{0, 0, 1, 0x00, 0x01, 0x80};
    SeekSkipping one(video_of(AV_CODEC_ID_HEVC, &one_layer));
    EXPECT_EQ(one.discard_for(packet_of(trailing, 100), 10), AVDISCARD_NONREF);
    EXPECT_EQ(one.discard_for(packet_of(trailing, 100), 2), AVDISCARD_DEFAULT);
    SeekSkipping two(video_of(AV_CODEC_ID_HEVC, &two_layers));
    EXPECT_EQ(two.discard_for(packet_of(trailing, 100), 10), AVDISCARD_DEFAULT);
    EXPECT_EQ(SeekSkipping(video_of(AV_CODEC_ID_HEVC)).discard_for(packet_of(trailing, 100), 10), AVDISCARD_DEFAULT);
}

}  // namespace vml::app
