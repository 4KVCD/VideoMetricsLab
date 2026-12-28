#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <initializer_list>
#include <stdexcept>
#include <vector>

#include "vml/raw_keyframes.h"
#include "vml/temp_files.h"

using namespace vml;
using Bytes = std::vector<std::uint8_t>;

namespace {

// A NAL unit: a start code, its header, and a payload whose first bit says
// whether a picture starts with it (VVC's sh_picture_header_in_slice_header,
// HEVC's first_slice_segment_in_pic); the payload's 00 00 is no start code.
void add_nal(Bytes& stream, RawCodec codec, int type, bool starts_picture = true, int layer = 0) {
    stream.insert(stream.end(), {0, 0, 1});
    if (codec == RawCodec::vvc) {
        stream.insert(stream.end(), {static_cast<std::uint8_t>(layer), static_cast<std::uint8_t>(type << 3 | 1)});
    } else {
        stream.insert(stream.end(), {static_cast<std::uint8_t>(type << 1), static_cast<std::uint8_t>(layer << 3 | 1)});
    }
    stream.insert(stream.end(), {static_cast<std::uint8_t>(starts_picture ? 0x80 : 0x00), 0, 0, 2, 0x55});
}

using Positions = std::vector<std::pair<std::int64_t, std::int64_t>>;

Positions positions(const auto& map) {
    Positions found;
    for (const RawKeyframe& key : map.keyframes()) {
        found.emplace_back(key.offset, key.first_output);
    }
    return found;
}

void check_fragments(const Bytes& stream, RawCodec codec, const Positions& expected,
                     std::initializer_list<std::size_t> pieces) {
    for (const auto piece : pieces) {
        SCOPED_TRACE(::testing::Message() << (codec == RawCodec::vvc ? "VVC" : "HEVC") << " chunk " << piece);
        RawKeyframes map("", codec);
        for (std::size_t at = 0; at < stream.size(); at += piece) {
            map.scan(stream.data() + at, std::min(piece, stream.size() - at));
        }
        EXPECT_TRUE(map.usable());
        EXPECT_EQ(positions(map), expected);
    }
}

TEST(RawKeyframesTest, VvcSeeksIncludeParameterSetsAndSkipOnlyRasl) {
    constexpr auto codec = RawCodec::vvc;
    Bytes stream;
    // SPS, PPS, IDR, two shown RADL, three trailing pictures.
    for (int type : {15, 16, 7, 2, 2, 0, 0, 0}) {
        add_nal(stream, codec, type);
    }
    const auto second = static_cast<std::int64_t>(stream.size());
    for (int type : {15, 16, 17, 9}) {  // SPS, PPS, APS, CRA
        add_nal(stream, codec, type);
    }
    add_nal(stream, codec, 9, false);  // second slice
    for (int type : {3, 3, 1, 24}) {  // two RASL, trailing, suffix SEI
        add_nal(stream, codec, type);
    }
    const auto third = static_cast<std::int64_t>(stream.size());
    add_nal(stream, codec, 19);  // explicit picture header
    const auto slice = stream.size();
    add_nal(stream, codec, 9, false);
    add_nal(stream, codec, 3);
    add_nal(stream, codec, 0);

    const Positions expected{{0, 0}, {second, 8}, {third, 11}};
    check_fragments(stream, codec, expected, {stream.size(), stream.size() - 1, 1, 4, 7});
    // Empty and truncated NALs between the picture header and its slice.
    stream.insert(stream.begin() + static_cast<std::ptrdiff_t>(slice),
                  {0, 0, 1, 0, 0, 1, 0x40, 0, 0, 1, 0x40, 0, 0, 0, 1, 0, 0, 0});
    check_fragments(stream, codec, expected, {stream.size(), 5});
}

TEST(RawKeyframesTest, HevcDropsRaslAtStreamStartAfterEosAndAtBla) {
    Bytes stream;
    Positions expected;
    const auto group = [&](int first, std::initializer_list<int> types) {
        expected.emplace_back(static_cast<std::int64_t>(stream.size()), first);
        for (const int type : types) {
            add_nal(stream, RawCodec::hevc, type);
        }
    };
    group(0, {32, 21, 8, 1});  // VPS, CRA, dropped RASL, trailing picture
    group(3, {21, 9, 1, 36});  // CRA with one shown RASL, then EOS
    group(5, {21, 9, 1});
    group(7, {16, 8, 1});      // BLA_W_LP
    check_fragments(stream, RawCodec::hevc, expected, {3, stream.size()});

    // A cancelled disk lookup must leave the index usable. The RASL
    // immediately before picture 3 still needs the preceding access point.
    auto file = TempFile::make<std::runtime_error>(std::filesystem::temp_directory_path(),
                                                   "vml-index-", ".bin", "index input");
    ASSERT_TRUE(std::ofstream(file.path(), std::ios::binary).write(
        reinterpret_cast<const char*>(stream.data()), static_cast<std::streamsize>(stream.size())));
    RawKeyframes disk(file.path(), RawCodec::hevc);
    EXPECT_FALSE(disk.start_for(3, [] { return true; }));
    const auto seek = [&](int frame) { return disk.start_for(frame, [] { return false; }); };
    const auto at = seek(3);
    ASSERT_TRUE(at);
    EXPECT_EQ(at->first_output, 3);
    EXPECT_EQ(at->offset, expected[1].first);
    const auto before = seek(2);
    ASSERT_TRUE(before);
    EXPECT_EQ(before->offset, 0);
    EXPECT_FALSE(seek(-1));
}

TEST(RawKeyframesTest, NeedsACompleteHeaderAndTheFirstSliceFlag) {
    for (const auto codec : {RawCodec::hevc, RawCodec::vvc}) {
        Bytes idr;
        add_nal(idr, codec, codec == RawCodec::hevc ? 19 : 7);
        for (std::size_t size = 0; size <= 6; ++size) {
            RawKeyframes map("", codec);
            map.scan(idr.data(), size);
            map.finish();
            EXPECT_EQ(map.keyframes().size(), size == 6 ? 1u : 0u) << size;
        }
    }
}

TEST(RawKeyframesTest, EnhancementPicturesAndTheirEosDoNotAffectBaseLayerNumbers) {
    for (const auto codec : {RawCodec::hevc, RawCodec::vvc}) {
        const bool hevc = codec == RawCodec::hevc;
        const int cra = hevc ? 21 : 9;
        const int rasl = hevc ? 8 : 3;
        Bytes stream;
        const auto stereo = [&](int type) {
            add_nal(stream, codec, type);
            add_nal(stream, codec, type, true, 1);
        };
        stereo(cra);
        stereo(1);
        add_nal(stream, codec, hevc ? 36 : 21, false, 1);
        const auto second = static_cast<std::int64_t>(stream.size());
        stereo(cra);
        stereo(rasl);
        stereo(1);
        check_fragments(stream, codec, {{0, 0}, {second, 3}}, {stream.size(), 13});
    }
}

TEST(RawKeyframesTest, ContainerPacketsUseTheirFilePositionsAndCountPicturesOnce) {
    RawKeyframes map("", RawCodec::hevc);
    // Each NAL unit its type and first payload byte, after a length of two
    // bytes; an end of sequence (36) its header alone.
    const auto unit = [&map](std::int64_t place, const std::vector<std::pair<int, std::uint8_t>>& nals) {
        Bytes packet;
        for (const auto& [type, first_payload_byte] : nals) {
            const auto header = static_cast<std::uint8_t>(type << 1);
            if (type == 36) {
                packet.insert(packet.end(), {0, 2, header, 1});
            } else {
                packet.insert(packet.end(), {0, 4, header, 1, first_payload_byte, 0x55});
            }
        }
        map.add_packet(place, packet.data(), packet.size(), 2);
    };
    unit(100, {{32, 0x01}, {33, 0x01}, {21, 0x80}});  // VPS, SPS, CRA: the first keyframe
    unit(200, {{8, 0x80}});                          // its RASL picture, which no decoder shows
    unit(300, {{1, 0x80}, {1, 0x00}});               // a trailing picture in two slices
    unit(400, {{35, 0x01}, {21, 0x80}});             // a delimiter, a CRA after 2 shown pictures
    unit(500, {{9, 0x80}});                          // its RASL picture, shown before it: frame 3
    unit(600, {{1, 0x80}, {36, 0}});                 // the sequence ends
    unit(700, {{21, 0x80}});                         // so this CRA, after 5 shown pictures,
    unit(800, {{8, 0x80}});                          // has its RASL picture dropped
    unit(900, {{1, 0x80}});
    map.finish();
    EXPECT_TRUE(map.usable());
    EXPECT_EQ(positions(map), (Positions{{100, 0}, {400, 3}, {700, 5}}));
}

// Exact recovery counts leading pictures. Duplicate timestamps leave the landing ambiguous.
TEST(RawKeyframesTest, AnH264StreamsKeyframesAreCountedWithTheirLeadingPictures) {
    const Bytes idr{0, 0, 0, 1, 0x65, 0x88, 0x80};
    const Bytes other{0, 0, 0, 1, 0x41, 0x98, 0x80};  // a P or B slice
    const Bytes recovery{0, 0, 0, 1, 0x06, 0x06, 0x01, 0xC0, 0x80, 0, 0, 0, 1, 0x41, 0x88, 0x80};
    const Bytes sps{0, 0, 0, 1, 0x67, 0x64, 0x00};    // no picture: not counted
    H264Keyframes map;
    map.add_packet(100, 0, idr);
    map.add_packet(150, 0, sps);
    map.add_packet(200, 30, other);
    map.add_packet(300, 10, other);
    map.add_packet(400, 20, other);
    map.add_packet(500, 70, recovery);  // after 4 pictures, 3 leading ones shown before it: frame 7
    map.add_packet(600, 40, other);
    map.add_packet(700, 50, other);
    map.add_packet(800, 60, other);
    map.add_packet(900, 80, other);
    map.add_packet(1000, 110, recovery);
    map.add_packet(1100, 110, other);  // the keyframe's own time: not kept
    map.add_packet(1200, 120, other);
    map.finish();
    EXPECT_TRUE(map.usable());
    EXPECT_EQ(positions(map), (Positions{{100, 0}, {500, 7}}));

    // A stream that starts at an I picture with a recovery point: its leading
    // pictures are never shown, so its frames can't be numbered.
    H264Keyframes open_start;
    open_start.add_packet(100, 30, recovery);
    open_start.add_packet(200, 10, other);
    EXPECT_FALSE(open_start.usable());
}

}  // namespace
