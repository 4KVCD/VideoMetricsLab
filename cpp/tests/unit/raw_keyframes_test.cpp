// Where a raw VVC or HEVC stream can be started to reach a frame
// (raw_keyframes.h), on streams of NAL headers made here.
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "vml/raw_keyframes.h"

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

std::vector<std::pair<std::int64_t, std::int64_t>> keyframes_of(const Bytes& stream, RawCodec codec, std::size_t piece) {
    RawKeyframes map("", codec);
    for (std::size_t at = 0; at < stream.size(); at += piece) {
        map.scan(stream.data() + at, std::min(piece, stream.size() - at));
    }
    std::vector<std::pair<std::int64_t, std::int64_t>> found;
    for (const RawKeyframe& key : map.keyframes()) {
        found.emplace_back(key.offset, key.first_output);
    }
    return found;
}

}  // namespace

TEST(RawKeyframesTest, KeyframesAreNumberedAsADecoderStartingAtThemGivesFrames) {
    // VVC as VVenC writes it: an IDR whose RADL pictures follow it, then CRAs
    // with their parameter sets, each with RASL pictures, which a decoder
    // starting at the CRA drops.
    Bytes vvc;
    add_nal(vvc, RawCodec::vvc, 15);  // SPS
    add_nal(vvc, RawCodec::vvc, 16);  // PPS
    add_nal(vvc, RawCodec::vvc, 7);   // IDR_W_RADL: shown third
    add_nal(vvc, RawCodec::vvc, 2);   // RADL, shown first
    add_nal(vvc, RawCodec::vvc, 2);
    for (int trailing = 0; trailing < 3; ++trailing) {
        add_nal(vvc, RawCodec::vvc, 0);
    }
    const auto second_unit = static_cast<std::int64_t>(vvc.size());
    add_nal(vvc, RawCodec::vvc, 15);
    add_nal(vvc, RawCodec::vvc, 16);
    add_nal(vvc, RawCodec::vvc, 17);  // APS
    add_nal(vvc, RawCodec::vvc, 9);   // CRA after 6 pictures, its 2 RASL shown before it: frame 8
    add_nal(vvc, RawCodec::vvc, 9, false);  // a second slice of it: no new picture
    add_nal(vvc, RawCodec::vvc, 3);
    add_nal(vvc, RawCodec::vvc, 3);
    add_nal(vvc, RawCodec::vvc, 1);
    add_nal(vvc, RawCodec::vvc, 24);  // suffix SEI: not the next unit's
    const auto third_unit = static_cast<std::int64_t>(vvc.size());
    add_nal(vvc, RawCodec::vvc, 19);  // a picture header, then the CRA's slice: after 10, 1 RASL: frame 11
    add_nal(vvc, RawCodec::vvc, 9, false);
    add_nal(vvc, RawCodec::vvc, 3);
    add_nal(vvc, RawCodec::vvc, 0);
    const std::vector<std::pair<std::int64_t, std::int64_t>> expected{{0, 0}, {second_unit, 8}, {third_unit, 11}};
    // Whole, and in pieces that split start codes and headers.
    for (const std::size_t piece : {vvc.size(), vvc.size() - 1, std::size_t{1}, std::size_t{4}, std::size_t{7}}) {
        EXPECT_EQ(keyframes_of(vvc, RawCodec::vvc, piece), expected) << "pieces of " << piece;
    }
    // Damaged: start codes with nothing or one byte before the next, after a picture header. No slice is there.
    const std::vector<std::uint8_t> empty_units{0, 0, 1, 0, 0, 1, 0x40, 0, 0, 1, 0x40, 0, 0, 0, 1, 0, 0, 0};
    const auto picture_header = static_cast<std::size_t>(third_unit) + 10;
    Bytes damaged = vvc;
    damaged.insert(damaged.begin() + static_cast<std::ptrdiff_t>(picture_header), empty_units.begin(),
                   empty_units.end());
    for (const std::size_t piece : {damaged.size(), std::size_t{5}}) {
        EXPECT_EQ(keyframes_of(damaged, RawCodec::vvc, piece), expected) << "damaged, pieces of " << piece;
    }
    // A file too short for a start code and a header has none.
    const Bytes idr{0, 0, 1, 0, 7 << 3 | 1, 0x80};
    for (std::size_t size = 0; size <= idr.size(); ++size) {
        const Bytes cut(idr.begin(), idr.begin() + static_cast<std::ptrdiff_t>(size));
        RawKeyframes map("", RawCodec::vvc);
        map.scan(cut.data(), cut.size());
        map.finish();
        EXPECT_EQ(map.keyframes().size(), size == idr.size() ? 1u : 0u) << size;
    }

    // HEVC: a stream starting at a CRA, whose RASL pictures no decoder shows,
    // so the frames are counted without them.
    Bytes hevc;
    add_nal(hevc, RawCodec::hevc, 32);  // VPS
    add_nal(hevc, RawCodec::hevc, 21);  // CRA
    add_nal(hevc, RawCodec::hevc, 8);   // RASL, dropped
    add_nal(hevc, RawCodec::hevc, 1);
    const auto cra = static_cast<std::int64_t>(hevc.size());
    add_nal(hevc, RawCodec::hevc, 21);  // after 2 shown pictures, its RASL shown first: frame 3
    add_nal(hevc, RawCodec::hevc, 9);
    add_nal(hevc, RawCodec::hevc, 1);
    // A CRA right after an end of sequence, and a BLA: their RASL pictures
    // are dropped, from the start too, so they come after 5 and 7 pictures.
    add_nal(hevc, RawCodec::hevc, 36);  // end of sequence
    const auto after_end = static_cast<std::int64_t>(hevc.size());
    add_nal(hevc, RawCodec::hevc, 21);
    add_nal(hevc, RawCodec::hevc, 9);
    add_nal(hevc, RawCodec::hevc, 1);
    const auto bla = static_cast<std::int64_t>(hevc.size());
    add_nal(hevc, RawCodec::hevc, 16);  // BLA_W_LP
    add_nal(hevc, RawCodec::hevc, 8);
    add_nal(hevc, RawCodec::hevc, 1);
    EXPECT_EQ(keyframes_of(hevc, RawCodec::hevc, 3),
              (std::vector<std::pair<std::int64_t, std::int64_t>>{{0, 0}, {cra, 3}, {after_end, 5}, {bla, 7}}));
}

// A 3D stream (MV-HEVC), as NVENC writes it: each access unit the left eye's
// picture, then the right eye's in layer 1, which no decoder here shows nor is
// counted; nor is an end of that layer's sequence the stream's.
TEST(RawKeyframesTest, OnlyTheBaseLayersPicturesAreCounted) {
    for (const RawCodec codec : {RawCodec::hevc, RawCodec::vvc}) {
        const bool hevc = codec == RawCodec::hevc;
        const int keyframe = hevc ? 21 : 9;  // a CRA
        const int rasl = hevc ? 8 : 3;
        const int end_of_sequence = hevc ? 36 : 21;
        Bytes stream;
        const auto add_both_eyes = [&](int type) {
            add_nal(stream, codec, type);
            add_nal(stream, codec, type, true, 1);
        };
        add_both_eyes(keyframe);
        add_both_eyes(1);
        add_nal(stream, codec, end_of_sequence, false, 1);
        const auto second = static_cast<std::int64_t>(stream.size());
        add_both_eyes(keyframe);  // after 2 pictures, its RASL shown before it: frame 3
        add_both_eyes(rasl);
        add_both_eyes(1);
        EXPECT_EQ(keyframes_of(stream, codec, stream.size()),
                  (std::vector<std::pair<std::int64_t, std::int64_t>>{{0, 0}, {second, 3}}));
    }
}

// The same counting, fed a container's packets (each an access unit, known by
// its place in the file), as the native player does for a file whose packets
// repeat timestamps.
TEST(RawKeyframesTest, AContainersPacketsAreCountedAsARawStreamIs) {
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
    std::vector<std::pair<std::int64_t, std::int64_t>> found;
    for (const RawKeyframe& key : map.keyframes()) {
        found.emplace_back(key.offset, key.first_output);
    }
    EXPECT_TRUE(map.usable());
    EXPECT_EQ(found, (std::vector<std::pair<std::int64_t, std::int64_t>>{{100, 0}, {400, 3}, {700, 5}}));
}

// H.264 in a container: an IDR picture first, then a Blu-ray's kind of
// keyframe (an I picture with an exact recovery point) whose leading
// pictures are told by their times; one whose next picture has its own
// time (a repeated time: leading or not, it can't be told) is not kept.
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
    std::vector<std::pair<std::int64_t, std::int64_t>> found;
    for (const RawKeyframe& key : map.keyframes()) {
        found.emplace_back(key.offset, key.first_output);
    }
    EXPECT_TRUE(map.usable());
    EXPECT_EQ(found, (std::vector<std::pair<std::int64_t, std::int64_t>>{{100, 0}, {500, 7}}));

    // A stream that starts at an I picture with a recovery point: its leading
    // pictures are never shown, so its frames can't be numbered.
    H264Keyframes open_start;
    open_start.add_packet(100, 30, recovery);
    open_start.add_packet(200, 10, other);
    EXPECT_FALSE(open_start.usable());
}
